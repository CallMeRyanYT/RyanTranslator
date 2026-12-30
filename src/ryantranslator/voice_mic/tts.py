"""No audio leaves this machine unless the user explicitly chooses an Edge voice."""

import asyncio
import hashlib
import json
import logging
import queue
import subprocess
import tempfile
import time
import wave
from pathlib import Path
from threading import Lock, Thread

import numpy as np
import soxr

from ryantranslator.ai.models import check_cancelled, prepare_models
from ryantranslator.config import data_dir

from . import runtime

SILERO = "https://models.silero.ai/models/tts/ru/v4_ru.pt"
SILERO_HASH = "896ab96347d5bd781ab97959d4fd6885620e5aab52405d3445626eb7c1414b00"
VOICES = {"dmitry": "ru-RU-DmitryNeural", "svetlana": "ru-RU-SvetlanaNeural"}


def read_audio(path, rate=48000):
    from faster_whisper.audio import decode_audio

    return decode_audio(str(path), sampling_rate=rate)


def save_sample(path, samples, rate):
    if not 5 <= len(samples) / rate <= 15:
        raise ValueError("Choose 5–15 seconds of clear speech.")
    if not np.isfinite(samples).all() or np.sqrt(np.mean(samples**2)) < 0.001:
        raise ValueError("The recording is silent. Check the mic and try again.")
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    with wave.open(str(temp), "wb") as f:
        f.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        f.writeframes((samples.clip(-1, 1) * 32767).astype("<i2").tobytes())
    temp.replace(path)


def shape(audio, rate, target=None):
    audio = np.asarray(audio, dtype=np.float32)
    if not len(audio) or not np.isfinite(audio).all():
        raise ValueError("No speech audio returned")
    if rate != 48000:
        audio = soxr.resample(audio, rate, 48000)
    if target is not None:
        rms = float(np.sqrt(np.mean(audio**2)))
        gain = float(np.clip(target, 0.012, 0.24)) / max(rms, 0.0001)
        audio = audio * np.float32(min(gain, 0.98 / max(float(np.max(np.abs(audio))), 0.0001)))
    result = np.clip(audio, np.float32(-1), np.float32(1)).astype(np.float32, copy=False)
    fade = np.linspace(0, 1, min(len(result) // 2, 480), dtype=np.float32)
    if len(fade):
        result[: len(fade)] *= fade
        result[-len(fade) :] *= fade[::-1]
    return np.ascontiguousarray(result, dtype=np.float32)


class Voices:
    def __init__(self):
        self.models = data_dir() / "models"
        self.sample = data_dir() / "voice_profiles" / "reference.wav"
        self.profile = self.sample.with_name("qwen3-0.6b.pt")
        self.lock = Lock()
        self.process = None
        self.backend = ""

    def _shutdown(self):
        p = self.process
        self.process = None
        if p:
            if p.poll() is None:
                p.terminate()
                p.wait(timeout=5)
            p.stdin.close()
            p.stdout.close()

    def close(self):
        with self.lock:
            self._shutdown()

    def _request(self, python, payload, stop):
        if self.process is None or self.process.poll() is not None:
            self._shutdown()
            self.process = subprocess.Popen(
                [str(python), "-u", str(Path(__file__).with_name("worker.py"))],
                env=runtime.environment(),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                encoding="utf8",
                creationflags=runtime.HIDDEN,
            )
        p = self.process
        response = queue.Queue()

        def read():
            for line in p.stdout:
                try:
                    message = json.loads(line)
                    if isinstance(message, dict):
                        response.put(message)
                        return
                except ValueError:
                    continue
            response.put({"error": "Voice process exited", "cuda": True})

        p.stdin.write(json.dumps(payload) + "\n")
        p.stdin.flush()
        Thread(target=read, daemon=True, name="synth-reply").start()
        deadline = time.monotonic() + 600
        try:
            while time.monotonic() < deadline:
                check_cancelled(stop)
                try:
                    return response.get(timeout=0.05)
                except queue.Empty:
                    pass
            raise TimeoutError("Voice synthesis timed out")
        except Exception:
            self._shutdown()
            raise

    def _local(self, action, text, path, offload, progress, stop):
        python = runtime.prepare(progress, stop)
        self.models.mkdir(parents=True, exist_ok=True)
        if action in ("silero", "warm-silero"):
            weights = self.models / "silero-v4-ru.pt"
            if not weights.exists() or hashlib.sha256(weights.read_bytes()).hexdigest() != SILERO_HASH:
                progress("Downloading the offline Russian voice", 5)
                temp = weights.with_suffix(".part")
                temp.write_bytes(runtime.verified_download(SILERO, SILERO_HASH, stop))
                temp.replace(weights)
        else:
            prepare_models(self.models, "qwen3-tts", True, progress, stop)
        check_cancelled(stop)
        if not action.startswith("warm-"):
            progress(
                "Extracting your voice prompt" if action == "build" else "Synthesizing Russian speech",
                97,
            )
        payload = dict(
            models=str(self.models),
            action=action,
            text=text,
            output=str(path),
            profile=str(self.profile),
            sample=str(self.sample),
            offload=offload,
        )
        result = self._request(python, payload, stop)
        if result.get("cuda"):
            self._shutdown()
            progress("Retrying voice synthesis on CPU", 97)
            result = self._request(python, dict(payload, cpu=True), stop)
        if "error" in result:
            self._shutdown()
            raise RuntimeError(f"Voice engine failed ({result['error']})")
        self.backend = result["ok"]

    def warm(self, cfg, stop):
        """Warm only previously installed voices, without a background download."""
        if cfg.voice in VOICES or not (data_dir() / "voice-runtime" / ".qwen-0.1.1-ready").exists():
            return
        name = "clone" if cfg.voice == "clone" and self.profile.exists() else "silero"
        if name == "silero" and not (self.models / "silero-v4-ru.pt").exists():
            return
        if name == "clone":
            from ryantranslator.ai.models import SNAPSHOTS

            if not all((self.models / "qwen3-tts" / f).exists() for f in SNAPSHOTS["qwen3-tts"].files):
                return
        with self.lock:
            self._local("warm-" + name, "", None, cfg.offload_tts, lambda *_: None, stop)

    def build(self, text, offload, progress, stop):
        if not text.strip() or not self.sample.is_file():
            raise ValueError("Record or import a sample and enter its exact words.")
        with self.lock:
            self._local("build", text, None, offload, progress, stop)

    def synthesize(self, text, cfg, progress, stop, target=0.08):
        with self.lock, tempfile.TemporaryDirectory() as temp:
            check_cancelled(stop)
            voice = cfg.voice
            if voice == "clone" and not self.profile.is_file():
                progress("No profile yet • using offline Silero", 0)
                voice = "silero"
            if voice in VOICES:
                try:
                    import edge_tts

                    path = Path(temp) / "voice.mp3"

                    async def edge():
                        await asyncio.wait_for(
                            edge_tts.Communicate(text, VOICES[voice]).save(str(path)), timeout=15
                        )

                    asyncio.run(edge())
                    check_cancelled(stop)
                    self.backend = VOICES[voice]
                    return shape(read_audio(path), 48000, target if cfg.normalize_voice else None)
                except InterruptedError:
                    raise
                except Exception as exc:
                    logging.warning("Edge voice unavailable: %s", type(exc).__name__)
                    voice = "silero"
            path = Path(temp) / "voice.wav"
            try:
                self._local(voice, text, path, cfg.offload_tts, progress, stop)
            except InterruptedError:
                raise
            except (RuntimeError, OSError) as exc:
                if voice != "clone":
                    raise
                logging.warning("Clone unavailable: %s", type(exc).__name__)
                progress("Cloning unavailable • switching to Silero", 0)
                self._local("silero", text, path, True, progress, stop)
            check_cancelled(stop)
            return shape(read_audio(path), 48000, target if cfg.normalize_voice else None)
