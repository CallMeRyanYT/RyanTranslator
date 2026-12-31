"""Shared, cancel-aware speech and translation service."""

import gc
import logging
from copy import deepcopy
from dataclasses import dataclass
from threading import Event, RLock, Thread
from time import perf_counter

from ryantranslator.config import data_dir

from .gigaam_stt import GigaSpeech
from .glossary import Glossary
from .models import check_cancelled, prepare_models
from .stt import Speech, is_english_echo, is_junk
from .translator import Dialogue

_log = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class Result:
    english: str
    original: str
    language: str
    stt_ms: int
    tr_ms: int
    offline: bool
    backend: str = ""
    lang_gate_ms: int = 0
    total_ms: int = 0


class Engine:
    def __init__(self, cfg, progress, stop, glossary=None):
        from ryantranslator.core.runtime import prepare_runtime

        self.config = deepcopy(cfg)
        root = data_dir() / "models"
        if cfg.preset.startswith("gigaam_"):
            prepare_models(root, "opus-mt-ru-en", True, progress, stop)
            self.speech = GigaSpeech(root, cfg, progress, stop)
        else:
            self.speech = self._whisper(root, cfg, progress, stop, prepare_runtime)
        try:
            check_cancelled(stop)
            self.translator = Dialogue(self.config, root, glossary)
            progress(f"Ready on {self.device}", 100)
        except Exception:
            self._close_speech()
            raise

    @staticmethod
    def _whisper(root, cfg, progress, stop, prepare_runtime):
        prepare_runtime(progress, stop)
        prepare_models(root, cfg.preset, False, progress, stop)
        speech = Speech(root / cfg.preset, progress, stop)
        if cfg.preset == "large-v3-russian" and not cfg.all_russian:
            try:
                prepare_models(root, "language-check", True, progress, stop)
                speech.enable_language_check(root / "language-check")
            except InterruptedError:
                raise
            except (OSError, RuntimeError):
                progress("Using Whisper’s built-in language check", 97)
        return speech

    @property
    def device(self):
        return self.speech.device

    def decode(self, audio, final, stop):
        start = perf_counter()
        cfg = self.config
        text, language = self.speech.decode(
            audio,
            stop,
            final=final,
            all_russian=cfg.all_russian,
        )
        if not text:
            return None
        return text, language, round((perf_counter() - start) * 1000)

    def decode_window(self, audio, stop, stream_id, clock, all_russian):
        with self.speech.lock:
            self.speech.decode(audio, stop, stream_id=stream_id, clock=clock, all_russian=all_russian)
            return self.speech.words, self.speech.last_metrics

    def translate(self, utterance, final, stop):
        text, language, stt_ms = utterance
        lang_gate_ms = getattr(self.speech.last_metrics, "lang_gate_ms", 0)
        start = perf_counter()
        english, offline = self.translator.translate(text, language, final, stop)
        check_cancelled(stop)
        tr_ms = round((perf_counter() - start) * 1000)
        if not english or is_junk(english):
            return None
        # Layer 3: Reject English echo / already-English text slipping onto the overlay.
        if language != "en" and is_english_echo(text, english):
            _log.info("[timing] English echo rejected")
            return None
        if final:
            self.translator.remember(text, english)
        total_ms = stt_ms + tr_ms
        if final:
            _log.info(
                "[timing] Subtitle: STT=%dms | LangGate=%dms | Translate=%dms | Total=%dms | backend=%s",
                stt_ms,
                lang_gate_ms,
                tr_ms,
                total_ms,
                self.translator.last_engine,
            )
        return Result(
            english,
            text,
            language,
            stt_ms,
            tr_ms,
            offline,
            self.translator.last_engine,
            lang_gate_ms,
            total_ms,
        )

    def recognize(self, audio, final, stop):
        utterance = self.decode(audio, final, stop)
        return self.translate(utterance, final, stop) if utterance else None

    def close(self):
        try:
            self.translator.close()
        finally:
            self._close_speech()

    def _close_speech(self):
        if self.config.preset.startswith("gigaam_"):
            self.speech.close()
        else:
            self.speech.model = None
            self.speech.language_check = None
        gc.collect()


class EnginePool:
    """Reference-counted so mic-only, subtitle-only and warm idle share one model."""

    def __init__(self):
        self.glossary = Glossary()
        self.lock = RLock()
        self.engine = None
        self.users = 0
        self.closed = Event()

    def acquire(self, cfg, progress, stop):
        with self.lock:
            check_cancelled(stop)
            check_cancelled(self.closed)

            def key(c):
                return (
                    c.preset,
                    c.future_context_ms if c.preset.startswith("gigaam_") else None,
                    c.translator,
                    c.endpoint,
                    c.endpoint_model,
                    getattr(c, "api_key", ""),
                    c.web_fallback,
                )

            dead = (
                self.engine
                and self.engine.config.preset.startswith("gigaam_")
                and hasattr(self.engine.speech, "process")
                and self.engine.speech.process.poll() is not None
            )
            if self.engine and (dead or key(cfg) != key(self.engine.config)):
                if self.users:
                    raise RuntimeError("Turn off both switches before changing the shared AI settings.")
                self.engine.close()
                self.engine = None
            if not self.engine:
                self.engine = Engine(cfg, progress, stop, self.glossary)
            else:
                self.engine.config.all_russian = cfg.all_russian
            if self.closed.is_set():
                self.engine.close()
                self.engine = None
                raise InterruptedError
            if cfg.translator == "local":
                self.engine.translator.qwen.prepare()
            self.users += 1
            return self.engine

    def release(self, unload=False):
        with self.lock:
            self.users -= 1
            if self.engine and not self.users and (unload or self.closed.is_set()):
                self.engine.close()
                self.engine = None

    def unload_idle(self):
        def unload():
            with self.lock:
                if self.engine and self.users == 0:
                    self.engine.close()
                    self.engine = None

        thread = Thread(target=unload, daemon=True, name="AI-unload")
        thread.start()
        return thread

    def close(self):
        self.closed.set()
        return self.unload_idle()
