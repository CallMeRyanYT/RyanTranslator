"""Windows hold-key dispatch and speech jobs. Audio never waits for inference."""

import ctypes
import logging
import time
from copy import deepcopy
from threading import Event, Thread

import numpy as np
import soxr
from PySide6.QtCore import QObject, Signal

from ryantranslator.ai.models import check_cancelled
from ryantranslator.audio.processor import SpeechProcessor
from ryantranslator.core.hotkeys import HOLD

from . import router
from .tts import Voices


def key_down(vk):
    return bool(ctypes.windll.user32.GetAsyncKeyState(vk) & 0x8000)


def background(target, *args):
    job = Thread(target=target, args=args, daemon=True, name=target.__name__)
    job.start()
    return job


def _monitor(audio, token, volume):
    try:
        router.monitor(audio, token, volume)
    except Exception as exc:
        logging.warning("Local monitor unavailable: %s", type(exc).__name__)


class VoiceService(QObject):
    status = Signal(str)
    live = Signal(bool)
    hud = Signal(str)
    level = Signal(float)
    ended = Signal()

    def __init__(self, pool):
        super().__init__()
        self.pool = pool
        self.voices = Voices()
        self.gate = router.Gate()
        self.stop = Event()
        self.enabled = False
        self.was_live = False
        self.thread = None
        self.sidetone = 0
        self.cfg = None

    def start(self, cfg):
        if self.thread and self.thread.is_alive():
            return
        self.cfg = deepcopy(cfg)
        self.was_live = False
        self.sidetone = cfg.sidetone
        self.gate = router.Gate(cfg.mute_processing)
        self.stop = Event()
        self.thread = background(self._run)

    def disable(self):
        self.stop.set()
        self.gate.cancel()

    def close(self):
        self.disable()
        background(self.voices.close)

    def progress(self, text, percent):
        self.status.emit(f"{text}  ·  {percent}%" if percent else text)

    def _warm(self, cfg, stop):
        try:
            self.pool.acquire(cfg, self.progress, stop)
            self.pool.release(cfg.unload_on_pause and stop.is_set())
            self.voices.warm(cfg, stop)
        except InterruptedError:
            pass
        except Exception as exc:
            self.status.emit(str(exc))

    def _run(self):
        gate, cfg = self.gate, self.cfg
        try:
            key = HOLD.get(cfg.ptt_key, HOLD["Right Alt"])
            with router.stream(gate, cfg) as stream:
                self.enabled = True
                self.was_live = True
                self.live.emit(True)
                self.status.emit(f"Mic live • Hold {cfg.ptt_key} to translate. Esc cancels.")
                background(self._warm, cfg, self.stop)
                pressed = False
                old = "idle"
                next_level = 0.0
                while not self.stop.wait(0.008):
                    if not stream.active:
                        raise RuntimeError("Microphone stream closed. Refresh Voice Studio.")
                    now = time.monotonic()
                    if now >= next_level:
                        self.level.emit(min(1.0, gate.level * 3.5))
                        next_level = now + 0.04
                    down = key_down(key)
                    if key_down(27) and gate.state != "idle":
                        gate.cancel()
                        self.status.emit("Cancelled • mic passthrough restored")
                        self.hud.emit("")
                    elif down and not pressed:
                        if gate.state == "speaking":
                            gate.cancel()
                            self.hud.emit("")
                        elif token := gate.hold():
                            self.hud.emit("🎙  Recording EN → RU…")
                            t = np.arange(3360, dtype=np.float32) / 48000
                            cue = (np.sin(2 * np.pi * 720 * t) * np.hanning(len(t))).astype(np.float32)
                            background(_monitor, cue, token, 0.06)
                    elif not down and pressed and (item := gate.release()):
                        self.hud.emit("Translating EN → RU…")
                        background(self._send, gate, cfg, *item, "")
                    pressed = down
                    if old == "speaking" and gate.state == "idle":
                        self.hud.emit("")
                        self.status.emit(f"Mic live • Hold {cfg.ptt_key} to translate")
                    old = gate.state
        except Exception as exc:
            self.status.emit(str(exc) or type(exc).__name__)
        finally:
            self.enabled = False
            self.stop.set()
            gate.cancel()
            self.hud.emit("")
            self.live.emit(False)
            if cfg.unload_on_pause:
                self.pool.unload_idle()
            self.ended.emit()

    def send_test(self, text):
        if not self.enabled:
            raise ValueError("Turn on Virtual Mic to route the test to VC.")
        token = self.gate.begin_test()
        self.hud.emit("Translating test → RU…")
        background(self._send, self.gate, self.cfg, token, None, text)

    def _send(self, gate, cfg, token, audio, text):
        try:
            samples, ru, en = self.translate(cfg, token, audio, text)
            if gate.speak(token, samples):
                self.hud.emit(f"[YOU → RU] {ru} ({en})")
                self.status.emit(f"{self.voices.backend}  ·  {ru}")
                if self.sidetone:
                    background(_monitor, samples, token, self.sidetone / 100)
        except Exception as exc:
            if not token.is_set():
                gate.cancel(token)
                self.status.emit(str(exc) or type(exc).__name__)
                self.hud.emit("")

    def translate(self, cfg, token, audio, text):
        if audio is not None and (len(audio) < 9600 or np.max(np.abs(audio)) < 0.003):
            raise ValueError("No speech heard. Hold the key for a full phrase.")
        target = 0.08
        engine = self.pool.acquire(cfg, self.progress, token)
        try:
            if audio is not None:
                target = float(np.sqrt(np.mean(audio**2)))
                speech = soxr.resample(audio, 48000, 16000)
                processor = SpeechProcessor()
                speech = np.concatenate(
                    [processor.process(speech[i : i + 512]) for i in range(0, len(speech), 512)]
                )
                text, _ = engine.speech.decode(speech, token, mic=True)
            if not text.strip():
                raise ValueError("No English speech detected.")
            self.progress("Translating English to Russian", 0)
            ru, _ = engine.translator.translate(text, "en", True, token, reverse=True)
            check_cancelled(token)
        finally:
            self.pool.release(cfg.unload_on_pause and not self.enabled)
        self.status.emit(ru)
        samples = self.voices.synthesize(ru, cfg, self.progress, token, target)
        return samples, ru, text
