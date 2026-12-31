"""Shared GigaAM streaming and in-memory PTT inference over a single ordered pipe."""

import base64
import json
import subprocess
import sys
from pathlib import Path
from queue import Empty, Queue
from threading import RLock, Thread
from time import monotonic, perf_counter

import numpy as np

from . import memory
from .models import check_cancelled, prepare_models
from .stream_stt import Line
from .stt import DecodeMetrics, is_junk, script_counts


def language_for(text, show_all=False):
    cyr, lat = script_counts(text)
    if is_junk(text):
        return ""
    if not cyr or (lat >= 3 and cyr / (cyr + lat) < 0.35):
        return "en" if show_all else ""
    return "ru"


class GigaSpeech:
    def __init__(self, root, cfg, progress, stop):
        from ryantranslator.voice_mic import runtime

        self.lock = RLock()
        self.last_metrics = DecodeMetrics()
        self.allocated = self.reserved = 0
        self.responses = Queue()
        folder = root / "hf_cache" / cfg.preset
        prepare_models(folder.parent, cfg.preset, True, progress, stop)
        python = runtime.prepare(progress, stop) if getattr(sys, "frozen", False) else sys.executable
        progress("Loading GigaAM", 96)
        env = runtime.environment()
        env["HF_MODULES_CACHE"] = str(folder.parent / "modules")
        with memory.allocation:
            self.process = subprocess.Popen(
                [
                    python,
                    "-u",
                    str(Path(__file__).with_name("gigaam_worker.py")),
                    str(folder),
                    str(cfg.future_context_ms),
                ],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                creationflags=runtime.HIDDEN,
                env=env,
            )
            Thread(target=self._read, daemon=True, name="GigaAM replies").start()
            try:
                self.device = self._receive(stop, 300)["device"]
                progress("Warming GigaAM", 98)
                self.request("step", stop, np.zeros(12800, np.float32))
                self.request("flush", stop)
            except BaseException:
                self.close()
                raise

    def _read(self):
        try:
            with self.process.stdout as pipe:
                for line in pipe:
                    self.responses.put(line)
        finally:
            self.responses.put(None)

    def _receive(self, stop, timeout):
        deadline = monotonic() + timeout
        while monotonic() < deadline:
            if stop is not None:
                check_cancelled(stop)
            try:
                line = self.responses.get(timeout=0.1)
            except Empty:
                continue
            if not line:
                raise RuntimeError(
                    "GigaAM stopped. Check the speech runtime or select a Whisper fallback."
                )
            result = json.loads(line)
            if "error" in result:
                raise RuntimeError("GigaAM: " + result["error"])
            return result
        raise TimeoutError("GigaAM did not respond.")

    def request(self, action, stop, audio=None):
        with self.lock:
            check_cancelled(stop)
            payload = {"action": action}
            if audio is not None:
                payload["pcm"] = base64.b64encode(np.asarray(audio, dtype="<f4").ravel()).decode("ascii")
            self.process.stdin.write(json.dumps(payload).encode() + b"\n")
            self.process.stdin.flush()
            # Always drain a submitted operation, even when a mic release was cancelled.
            try:
                result = self._receive(None, 60)
            except (TimeoutError, RuntimeError, ValueError):
                self.close()
                raise
            self.allocated, self.reserved = result["allocated"], result["reserved"]
            check_cancelled(stop)
            return result["text"]

    def warm(self, stop):
        with self.lock:
            self.request("reset", stop)

    def decode(self, audio, stop, *, mic=False, all_russian=False, final=True, reference=False):
        text = self.request("mic" if mic else "clip", stop, audio).strip()
        language = "en" if mic else language_for(text, all_russian)
        return (text if language else ""), language

    def close(self):
        with self.lock:
            if self.process.stdin.closed:
                return
            try:
                self.process.stdin.write(b'{"action":"close"}\n')
                self.process.stdin.close()
                self.process.wait(timeout=5)
            except (OSError, ValueError, subprocess.TimeoutExpired):
                self.process.kill()
                self.process.wait()


class GigaStream:
    """Append native deltas verbatim, including leading spaces and sub-word pieces."""

    def __init__(self, speech):
        self.speech = speech
        self.serial = 1
        self.raw = self.visible = ""
        self.samples = 0

    def feed(self, item, stop, show_all, drafts):
        start = perf_counter()
        with self.speech.lock:
            self.raw += self.speech.request("step", stop, item.audio)
            self.samples += len(item.audio)
            final = (
                item.final
                or self.samples >= 104000
                or (item.quiet_ms >= 160 and self.raw.rstrip().endswith((".", "?", "!")))
            )
            if final:
                self.raw += self.speech.request("flush", stop)
        text = self.raw.strip()
        lang = language_for(text, show_all)
        metrics = DecodeMetrics(
            stt_ms=round(1000 * (perf_counter() - start)),
            detected_lang=lang,
            rejected_reason="script / noise" if text and not lang else "",
        )
        line = None
        if not lang:
            text = ""
        if final or drafts:
            if (text or self.visible) and (final or text != self.visible):
                line = Line(self.serial, text, final, text)
                self.visible = text
        if final:
            self.serial += 1
            self.raw = self.visible = ""
            self.samples = 0
        return line, lang, metrics
