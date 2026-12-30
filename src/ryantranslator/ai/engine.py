"""Shared, cancel-aware speech and translation service."""

import logging
from dataclasses import dataclass
from threading import Event, RLock, Thread
from time import perf_counter

from ryantranslator.config import data_dir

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

        self.config = cfg
        root = data_dir() / "models"
        prepare_runtime(progress, stop)
        prepare_models(root, cfg.preset, False, progress, stop)
        filter_english = cfg.preset == "large-v3-russian" and (cfg.source == "ru" or cfg.hide_english)
        if filter_english:
            try:
                prepare_models(root, "language-check", True, progress, stop)
            except InterruptedError:
                raise
            except (RuntimeError, OSError):
                filter_english = False
                progress("Using Whisper’s built-in language check", 97)
        self.speech = Speech(root / cfg.preset, progress, stop)
        if filter_english and (root / "language-check/model.bin").is_file():
            self.speech.enable_language_check(root / "language-check")
        check_cancelled(stop)
        self.translator = Dialogue(cfg, root, glossary)
        progress(f"Ready on {self.device}", 100)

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
            russian_only=cfg.source == "ru",
            hide_english=cfg.hide_english,
            strictness=getattr(cfg, "strictness", "strict"),
        )
        if not text:
            return None
        return text, language, round((perf_counter() - start) * 1000)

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
        if (self.config.source == "ru" or self.config.hide_english) and is_english_echo(
            text, english
        ):
            _log.info(
                "[timing] Subtitle dropped by Layer3 EnglishEcho: original=%r -> %r",
                text[:60],
                english[:60],
            )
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
        self.translator.close()
        self.speech.model = None
        self.speech.language_check = None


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
                    c.source,
                    c.hide_english,
                    c.translator,
                    c.endpoint,
                    c.endpoint_model,
                    getattr(c, "api_key", ""),
                    c.web_fallback,
                )

            if self.engine and key(cfg) != key(self.engine.config):
                if self.users:
                    raise RuntimeError("Turn off both switches before changing the shared AI settings.")
                self.engine.close()
                self.engine = None
            if not self.engine:
                self.engine = Engine(cfg, progress, stop, self.glossary)
            else:
                self.engine.config.strictness = getattr(cfg, "strictness", "strict")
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
