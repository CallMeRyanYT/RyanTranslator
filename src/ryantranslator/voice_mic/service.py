"""Windows hold-key dispatch and speech jobs. Audio never waits for inference."""

import ctypes
import logging
import time
from copy import deepcopy
from threading import Event, Lock, Thread

import numpy as np
import soxr
from PySide6.QtCore import QObject, Signal

from ryantranslator.ai.models import check_cancelled
from ryantranslator.audio.devices import friendly_device_label
from ryantranslator.audio.manager import (
    AudioDeviceManager,
    StreamController,
    close_stream_safely,
    get_device_manager,
)
from ryantranslator.audio.processor import SpeechProcessor
from ryantranslator.core.hotkeys import HOLD

from . import router
from .language import Names, phonetic
from .soundboard import Board
from .tts import Voices

_DEFAULT_STREAM = router.stream
VK_ESCAPE = 27
VK_DELETE = 46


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
    percent = Signal(int)
    alert = Signal(str)
    live = Signal(bool)
    hud = Signal(str)
    level = Signal(float)
    timing = Signal(str)
    ended = Signal()

    def __init__(self, pool, manager: AudioDeviceManager | None = None, *, poll_interval: float = 1.5):
        super().__init__()
        self.pool = pool
        self.manager = manager or get_device_manager()
        self.poll_interval = poll_interval
        self.voices = Voices()
        self.names = getattr(getattr(pool, "glossary", None), "names", None) or Names()
        self.board = Board()
        self.typing = Event()
        self.direct = Event()
        self.direct_lock = Lock()
        self.gate = router.Gate()
        self.stop = Event()
        self.enabled = False
        self.was_live = False
        self.reconnecting = False
        self.active_mic_name = ""
        self.active_cable_name = ""
        self.last_timings: dict[str, int] = {}
        self.thread = None
        self.sidetone = 0
        self.cfg = None

    def start(self, cfg):
        if self.thread and self.thread.is_alive():
            return
        self.cfg = deepcopy(cfg)
        self.was_live = False
        self.reconnecting = False
        self.active_mic_name = ""
        self.active_cable_name = ""
        self.sidetone = cfg.sidetone
        self.direct.set()
        self.gate = router.Gate(cfg.mute_processing, cfg.noise_gate)
        self.stop = Event()
        self.thread = background(self._run)

    def disable(self):
        self.direct.set()
        self.stop.set()
        self.gate.mute_disconnect()
        self.manager.notify_device_change()

    def close(self):
        self.disable()
        background(self.voices.close)

    def progress(self, text, percent):
        self.percent.emit(percent)
        self.status.emit(f"{text}  ·  {percent}%" if percent else text)

    def _warm(self, cfg, stop):
        try:
            self.pool.acquire(cfg, self.progress, stop)
            self.pool.release(cfg.unload_on_pause and stop.is_set())
            self.voices.warm(cfg, stop, self.progress)
        except InterruptedError:
            pass
        except Exception as exc:
            self.status.emit(str(exc))

    def _run(self):
        gate, cfg = self.gate, self.cfg
        target_cfg = deepcopy(cfg)
        key = HOLD.get(cfg.ptt_key, HOLD["Right Alt"])
        warmed = False
        preferred_mic = cfg.mic_name
        preferred_cable = cfg.cable_name
        waiting_label = ""

        pause_lock = Lock()
        pause_seq = 0
        pause_requested = Event()
        paused_ack = Event()
        paused_ack.set()
        resume_event = Event()
        resume_event.set()
        closed = Event()
        active_stream_ref: list = [None, None]  # [context_manager, stream]

        def _pause(timeout: float) -> bool:
            nonlocal pause_seq
            if closed.is_set() or self.stop.is_set():
                return False
            with pause_lock:
                pause_seq += 1
                resume_event.clear()
                pause_requested.set()
            if not paused_ack.wait(timeout):
                gate.mute_disconnect()
                close_stream_safely(
                    active_stream_ref[1],
                    abort=True,
                    timeout=0.5,
                    context_manager=active_stream_ref[0],
                )
            return not closed.is_set() and not self.stop.is_set()

        def _resume(_snapshot) -> None:
            with pause_lock:
                pause_requested.clear()
                resume_event.set()

        controller = StreamController("voice_mic", "sounddevice", _pause, _resume)
        self.manager.register_stream(controller)

        try:
            while not self.stop.is_set():
                if pause_requested.is_set():
                    paused_ack.set()
                    while not self.stop.is_set() and not resume_event.wait(0.05):
                        pass
                    continue

                if preferred_mic and not target_cfg.mic_name:
                    target_cfg.mic_name = preferred_mic
                if preferred_cable and not target_cfg.cable_name:
                    target_cfg.cable_name = preferred_cable

                stream_cm = None
                stream = None
                disconnected = False
                aborted = False
                attempt_rev = self.manager.revision
                with pause_lock:
                    iter_pause_seq = pause_seq

                try:
                    stream_cm = (
                        router.stream(gate, target_cfg, manager=self.manager)
                        if router.stream is _DEFAULT_STREAM
                        else router.stream(gate, target_cfg)
                    )
                    paused_ack.clear()
                    stream = stream_cm.__enter__()
                    active_stream_ref[0] = stream_cm
                    active_stream_ref[1] = stream
                except Exception as exc:
                    close_stream_safely(stream, abort=True, timeout=1.0, context_manager=stream_cm)
                    active_stream_ref[0] = None
                    active_stream_ref[1] = None
                    paused_ack.set()
                    if self.stop.is_set():
                        break
                    if pause_requested.is_set():
                        continue
                    if not self.was_live:
                        self.status.emit(str(exc) or type(exc).__name__)
                        logging.warning("Voice mic failed to start: %s", exc)
                        break
                    # Device dropped while live: mute CABLE Input cleanly and wait for hot-plug.
                    gate.mute_disconnect()
                    self.reconnecting = True
                    self.level.emit(0.0)
                    self.hud.emit("")
                    missing = (
                        getattr(exc, "device_name", "")
                        or preferred_mic
                        or self.active_mic_name
                        or preferred_cable
                        or "microphone"
                    )
                    if waiting_label != missing:
                        waiting_label = missing
                        self.status.emit(f"Waiting for {missing} to reconnect...")
                    new_rev = self.manager.wait_for_refresh(
                        attempt_rev, self.stop, timeout=self.poll_interval
                    )
                    if self.stop.is_set():
                        break
                    if pause_requested.is_set():
                        continue
                    if new_rev == attempt_rev:
                        try:
                            self.manager.refresh(reason="reconnect_poll", exclude_stream_id="voice_mic")
                        except Exception:
                            pass
                    continue

                try:
                    resolved_mic = getattr(stream, "resolved_mic_name", "") or getattr(
                        stream_cm, "resolved_mic_name", ""
                    )
                    resolved_cable = getattr(stream, "resolved_cable_name", "") or getattr(
                        stream_cm, "resolved_cable_name", ""
                    )
                    if resolved_mic:
                        self.active_mic_name = resolved_mic
                        if not preferred_mic:
                            preferred_mic = resolved_mic
                            target_cfg.mic_name = resolved_mic
                    if resolved_cable:
                        self.active_cable_name = resolved_cable
                        if not preferred_cable:
                            preferred_cable = resolved_cable
                            target_cfg.cable_name = resolved_cable

                    reconnected = self.reconnecting
                    self.reconnecting = False
                    waiting_label = ""
                    gate.set_muted(False)

                    if not self.was_live:
                        self.enabled = True
                        self.was_live = True
                        self.live.emit(True)

                    logging.info(
                        "Voice mic passthrough live: %s -> %s (%d Hz)",
                        resolved_mic or preferred_mic or "default",
                        resolved_cable or preferred_cable or "CABLE Input",
                        router.RATE,
                    )

                    if reconnected:
                        label = friendly_device_label(resolved_mic or preferred_mic or "microphone")
                        self.status.emit(
                            f"Mic live • Reconnected to {label} • Hold {cfg.ptt_key} to translate"
                        )
                    else:
                        self.status.emit(
                            f"Mic live • Hold {cfg.ptt_key} to translate • Del or Esc cancels"
                        )

                    if not warmed:
                        warmed = True
                        background(self._warm, cfg, self.stop)

                    pressed = False
                    cancel_pressed = False
                    suppress_hold = False
                    old = "idle"
                    next_level = 0.0
                    while not self.stop.wait(0.008):
                        if pause_requested.is_set():
                            break
                        if not stream.active:
                            disconnected = True
                            break
                        now = time.monotonic()
                        if now >= next_level:
                            self.level.emit(min(1.0, gate.level * 3.5))
                            next_level = now + 0.04
                        down = not self.typing.is_set() and key_down(key)
                        if not down:
                            suppress_hold = False
                        cancel_down = not self.typing.is_set() and (
                            key_down(VK_ESCAPE) or (key != VK_DELETE and key_down(VK_DELETE))
                        )
                        cancelled_now = False
                        if cancel_down and not cancel_pressed and gate.state != "idle":
                            gate.cancel()
                            cancelled_now = True
                            if down:
                                suppress_hold = True
                            self.status.emit("Cancelled • mic passthrough restored")
                            self.hud.emit("")
                            t = np.arange(2400, dtype=np.float32) / 48000
                            freq = np.linspace(540.0, 320.0, len(t), dtype=np.float32)
                            cue = (
                                np.sin(2 * np.pi * np.cumsum(freq) / 48000) * np.hanning(len(t))
                            ).astype(np.float32)
                            background(_monitor, cue, self.stop, 0.05)
                        elif down and not pressed and not suppress_hold and not cancel_down:
                            if gate.state == "speaking":
                                gate.cancel()
                                cancelled_now = True
                                suppress_hold = True
                                self.status.emit("Cancelled • mic passthrough restored")
                                self.hud.emit("")
                            elif token := gate.hold():
                                self.hud.emit("🎙  Recording EN → RU…  •  Del to cancel")
                                t = np.arange(3360, dtype=np.float32) / 48000
                                cue = (np.sin(2 * np.pi * 720 * t) * np.hanning(len(t))).astype(
                                    np.float32
                                )
                                background(_monitor, cue, token, 0.06)
                        elif down and not suppress_hold and gate.state == "recording":
                            gate.deadline = None
                        elif not down and (item := gate.released(now, cfg.tail_ms)):
                            self.hud.emit("Translating EN → RU…  •  Del to cancel")
                            background(self._send, gate, cfg, *item, "")
                        pressed = down
                        cancel_pressed = cancel_down
                        if old == "speaking" and gate.state == "idle" and not cancelled_now:
                            self.hud.emit("")
                            self.status.emit(
                                f"Mic live • Hold {cfg.ptt_key} to translate • Del or Esc cancels"
                            )
                        old = gate.state
                except Exception as exc:
                    if (
                        not self.stop.is_set()
                        and not pause_requested.is_set()
                        and pause_seq == iter_pause_seq
                    ):
                        logging.warning("Voice mic stream interrupted: %s", exc)
                        disconnected = True
                        aborted = True
                finally:
                    if disconnected:
                        gate.mute_disconnect()
                        aborted = True
                    elif pause_requested.is_set() or pause_seq != iter_pause_seq:
                        gate.set_muted(True)
                    close_stream_safely(stream, abort=aborted, timeout=1.0, context_manager=stream_cm)
                    active_stream_ref[0] = None
                    active_stream_ref[1] = None
                    paused_ack.set()

                if self.stop.is_set():
                    break
                if pause_requested.is_set() or pause_seq != iter_pause_seq:
                    continue
                if disconnected:
                    self.reconnecting = True
                    self.level.emit(0.0)
                    self.hud.emit("")
                    missing = preferred_mic or self.active_mic_name or "microphone"
                    waiting_label = missing
                    self.status.emit(f"Waiting for {missing} to reconnect...")
                    rev = self.manager.revision
                    try:
                        self.manager.refresh(reason="disconnect", exclude_stream_id="voice_mic")
                    except Exception:
                        pass
                    if self.manager.revision == rev:
                        self.manager.wait_for_refresh(rev, self.stop, timeout=self.poll_interval)
        except Exception as exc:
            self.status.emit(str(exc) or type(exc).__name__)
        finally:
            closed.set()
            paused_ack.set()
            resume_event.set()
            self.manager.unregister_stream("voice_mic")
            self.enabled = False
            self.reconnecting = False
            self.stop.set()
            gate.mute_disconnect()
            self.hud.emit("")
            self.level.emit(0.0)
            self.live.emit(False)
            if cfg.unload_on_pause:
                self.pool.unload_idle()
                background(self.voices.unload)
            self.ended.emit()

    def play_slot(self, i, cfg):
        samples = self.board.slots.get(i)
        if samples is None:
            raise ValueError("Phrase not ready. Pre-render the cache first.")
        if self.reconnecting:
            raise ValueError("Waiting for the mic to reconnect.")
        if self.enabled:
            token = self.gate.begin_test()
            if not self.gate.speak(token, samples):
                self.gate.cancel(token)
                return
            if self.sidetone:
                background(_monitor, samples, token, self.sidetone / 100)
        else:
            self._direct(cfg, samples, "")
        ru = cfg.phrases[i][1]
        self.status.emit(f"{ru} ({phonetic(ru)})")

    def typed(self, text, cfg):
        if self.enabled:
            self.send_test(text)
        else:
            self._direct(cfg, None, text)

    def _direct(self, cfg, samples, text):
        if self.reconnecting or not self.direct_lock.acquire(False):
            raise ValueError("Voice output busy.")
        self.direct = token = Event()
        cfg = deepcopy(cfg)

        def play():
            try:
                audio = samples
                if audio is None:
                    audio, ru, _ = self.translate(cfg, token, None, text)
                    self.hud.emit(f"{ru} ({phonetic(ru)})")
                check_cancelled(token)
                router.cable_only(audio, token, self.manager, cfg.cable_device)
            except Exception as exc:
                if not token.is_set():
                    self.status.emit(str(exc))
                    self.alert.emit(str(exc))
            finally:
                self.hud.emit("")
                self.direct_lock.release()
                if cfg.unload_on_pause and not self.enabled:
                    self.voices.unload()

        background(play)

    def send_test(self, text):
        if not self.enabled or self.reconnecting:
            raise ValueError("Turn on Virtual Mic to route the test to VC.")
        token = self.gate.begin_test()
        self.hud.emit("Translating test → RU…")
        background(self._send, self.gate, self.cfg, token, None, text)

    def _send(self, gate, cfg, token, audio, text):
        try:
            samples, ru, en = self.translate(cfg, token, audio, text)
            if gate.speak(token, samples):
                self.hud.emit(f"[YOU → RU] {ru} ({phonetic(ru)})")
                self.status.emit(f"{self.voices.hint or self.voices.backend}  ·  {ru} ({phonetic(ru)})")
                if self.sidetone:
                    background(_monitor, samples, token, self.sidetone / 100)
        except Exception as exc:
            if not token.is_set():
                gate.cancel(token)
                self.status.emit(str(exc) or type(exc).__name__)
                self.alert.emit(str(exc))
                self.hud.emit("")

    def translate(self, cfg, token, audio, text):
        if audio is not None and (len(audio) < 9600 or np.max(np.abs(audio)) < 0.003):
            raise ValueError("No speech heard. Hold the key for a full phrase.")
        if audio is None and not text.strip():
            raise ValueError("Enter a phrase first.")
        t_total = time.perf_counter()
        stt_ms = 0
        target = 0.08
        if audio is None and text.strip().lower().split(maxsplit=1)[:1] == ["/ru"]:
            ru = text.strip()[3:].strip()
            if not ru:
                raise ValueError("Enter a Russian phrase after /ru.")
            tr_ms = 0
        elif audio is None and cfg.translator == "web":
            from ryantranslator.ai.translator import web_reverse

            start = time.perf_counter()
            prepared = self.names.replace(text)
            ru = (
                prepared
                if prepared.strip(" !?.,") in self.names.words.values()
                else web_reverse(prepared, token)
            )
            tr_ms = round((time.perf_counter() - start) * 1000)
        else:
            engine = self.pool.acquire(cfg, self.progress, token)
            try:
                if audio is not None:
                    t_stt = time.perf_counter()
                    target = float(np.sqrt(np.mean(audio**2)))
                    speech = soxr.resample(audio, 48000, 16000)
                    processor = SpeechProcessor()
                    speech = np.concatenate(
                        [processor.process(speech[i : i + 512]) for i in range(0, len(speech), 512)]
                    )
                    text, _ = engine.speech.decode(speech, token, mic=True)
                    stt_ms = round((time.perf_counter() - t_stt) * 1000)
                if not text.strip():
                    raise ValueError("No English speech detected.")
                self.progress("Translating English to Russian", 0)
                t_tr = time.perf_counter()
                ru, _ = engine.translator.translate(
                    self.names.replace(text), "en", True, token, reverse=True
                )
                tr_ms = round((time.perf_counter() - t_tr) * 1000)
                check_cancelled(token)
            finally:
                self.pool.release(cfg.unload_on_pause and not self.enabled)
        ru = self.names.replace(ru)
        self.status.emit(ru)
        t_tts = time.perf_counter()
        samples = self.voices.synthesize(
            ru, cfg, self.progress, token, target if cfg.normalize_voice else None
        )
        check_cancelled(token)
        rvc_ms = getattr(self.voices, "rvc_ms", 0)
        tts_ms = max(0, round((time.perf_counter() - t_tts) * 1000) - rvc_ms)
        total_ms = round((time.perf_counter() - t_total) * 1000)
        self.last_timings = {
            "stt_ms": stt_ms,
            "tr_ms": tr_ms,
            "tts_ms": tts_ms,
            "rvc_ms": rvc_ms,
            "total_ms": total_ms,
        }
        summary = (
            f"STT: {stt_ms}ms | TR: {tr_ms}ms | TTS: {tts_ms}ms | RVC: {rvc_ms}ms | Total: {total_ms}ms"
        )
        logging.info("[timing] Voice PTT: %s | backend=%s", summary, self.voices.backend)
        self.status.emit(f"{self.voices.backend} • {ru} ({phonetic(ru)})")
        if getattr(self.voices, "hint", ""):
            self.alert.emit(self.voices.hint)
        self.timing.emit(summary)
        return samples, ru, text
