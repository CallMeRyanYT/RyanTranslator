"""Speech recognition shared by desktop loopback and push-to-translate."""

import logging
import os
import re
import time
from pathlib import Path
from threading import RLock

from . import memory
from .device import detect_device
from .models import check_cancelled

_log = logging.getLogger(__name__)
HOTWORDS = (
    "чел, бро, рофл, кринж, имба, база, жиза, душнила, скуф, альтушка, пикми, "
    "чиназес, обоюдно, сигма, тильт, забей, жесть, треш, хз, пон, норм, вайб, кайф, "
    "пушить, лутать, кемпить, тащить, заруинить, слить, агриться, блять, сука, "
    "пиздец, ебать, нахуй, ахуеть, похуй"
)
PRIMER = "Разговор в Дискорде. Слева двое, прикрой! Чекни мид, я на лоу хп. Ща, бро, всё норм."
_FILLER = (
    "thank you for watching",
    "thanks for watching",
    "subtitles by",
    "продолжение следует",
    "субтитры",
    "редактор субтитров",
    "спасибо за просмотр",
)


def russian_speech(text: str) -> str:
    """Keep Russian clauses, including names like Discord, but drop English-only turns."""
    kept = []
    for sentence in re.split(r"(?<=[.!?…])\s+|\n+", text):
        russian = len(re.findall("[а-яё]", sentence, flags=re.IGNORECASE))
        latin = len(re.findall("[A-Za-z]", sentence))
        if russian and russian * 2 >= latin:
            kept.append(sentence.strip())
    return " ".join(kept)


def is_junk(text: str, no_speech_prob: float = 0, compression_ratio: float = 0) -> bool:
    if no_speech_prob > 0.6 or compression_ratio > 2.2:
        return True
    words = re.findall(r"[^\W_]+", text.casefold())
    normalized = " ".join(words)
    if not words or any(normalized == s or normalized.startswith(s + " ") for s in _FILLER):
        return True
    # Catch loops with differing punctuation and one- to four-word periods.
    if any(len(words) >= 3 * n and words[n:] == words[:-n] for n in range(1, 5)):
        return True
    return any(words[i : i + 4] == [word] * 4 for i, word in enumerate(words))


def _load(path: Path, device: str):
    from faster_whisper import WhisperModel
    from faster_whisper.audio import pad_or_trim

    class LiveWhisper(WhisperModel):
        """Reuse one encoder pass for language detection and speech in a short VAD window."""

        _encoded = None

        def detect_language(self, audio=None, features=None, **kwargs):
            self._encoded = None
            if features is None or features.shape[-1] > self.feature_extractor.nb_max_frames:
                return super().detect_language(audio=audio, features=features, **kwargs)
            # Match the decoding window exactly. Faster-whisper adds one padding frame.
            self._encoded = self.encode(pad_or_trim(features[..., :-1]))
            ranking = self.model.detect_language(self._encoded)[0]
            probabilities = [(token[2:-2], probability) for token, probability in ranking]
            return *probabilities[0], probabilities

        def generate_segments(self, features, tokenizer, options, log_progress, encoder_output=None):
            # transcribe creates this iterator synchronously, even for rejected languages.
            first, self._encoded = self._encoded, None
            return super().generate_segments(
                features,
                tokenizer,
                options,
                log_progress,
                encoder_output=first if first is not None else encoder_output,
            )

    cpu = device == "CPU"
    return LiveWhisper(
        str(path),
        device="cpu" if cpu else "cuda",
        compute_type="int8" if cpu else memory.speech_precision(memory.free_mib(), path.name),
        cpu_threads=min(6, max(2, (os.cpu_count() or 8) // 2)),
        num_workers=1,
        local_files_only=True,
    )


class Speech:
    def __init__(self, path, progress, stop):
        self.lock = RLock()
        self.language_check = None
        self.previous = ""
        self.last_speech = 0.0
        self.path = path
        with memory.allocation:
            self.device = detect_device()
            progress(f"Loading {path.name} on {self.device}", 98)
            check_cancelled(stop)
            try:
                self.model = _load(path, self.device)
            except (OSError, RuntimeError, ValueError, MemoryError):
                if self.device == "CPU":
                    raise
                self._fallback()

    def enable_language_check(self, path):
        from faster_whisper import WhisperModel

        try:
            self.language_check = WhisperModel(
                str(path), device="cpu", compute_type="int8", cpu_threads=4, local_files_only=True
            )
        except (OSError, RuntimeError, ValueError, MemoryError):
            _log.warning("Independent language check unavailable")

    def _english_interjection(self, audio):
        if self.language_check is not None:
            try:
                language, confidence, _ = self.language_check.detect_language(audio)
                return language == "en" and confidence >= 0.55
            except (RuntimeError, ValueError, MemoryError, OSError):
                self.language_check = None
        return False

    def _fallback(self):
        self.model = None
        self.device = "CPU"
        self.model = _load(self.path, "CPU")

    def reset(self):
        self.previous = ""
        self.last_speech = 0.0

    def decode(
        self,
        audio,
        stop,
        *,
        final=True,
        russian_only=True,
        hide_english=True,
        mic=False,
        reference=False,
    ):
        with self.lock:
            check_cancelled(stop)
            now = time.monotonic()
            if now - self.last_speech > 8:
                self.reset()
            prime = not (mic or reference) and russian_only
            options = dict(
                language="en" if mic else None,
                task="transcribe",
                beam_size=5,
                best_of=5,
                patience=1.2,
                temperature=[0.0, 0.2, 0.4],
                condition_on_previous_text=False,
                initial_prompt=(PRIMER + " " + self.previous).strip() if prime else None,
                hotwords=HOTWORDS if prime else None,
                vad_filter=False,
                no_repeat_ngram_size=4,
                without_timestamps=True,
                no_speech_threshold=0.6,
                compression_ratio_threshold=2.2,
                max_new_tokens=300 if (mic or reference) else 160,
            )

            def run():
                segments, info = self.model.transcribe(audio, **options)
                lang = info.language
                if not (mic or reference):
                    if russian_only and lang != "ru":
                        return "", lang
                    if hide_english or russian_only:
                        prob = info.language_probability
                        english = dict(info.all_language_probs or ()).get("en", 0)
                        # The accent fine-tune can turn very short English interjections
                        # into plausible-sounding Cyrillic. Wait for stronger evidence.
                        threshold = 0.35 if final else 0.55
                        if self.path.name == "large-v3-russian" and len(audio) < 26400:
                            threshold = 0.96
                        if lang == "en" or prob < threshold or english * 2 >= prob:
                            return "", lang
                        if (
                            lang == "ru"
                            and (len(audio) < 48000 or prob < 0.99)
                            and self._english_interjection(audio)
                        ):
                            return "", "en"
                parts = []
                for seg in segments:
                    check_cancelled(stop)
                    if not is_junk(seg.text, seg.no_speech_prob, seg.compression_ratio):
                        parts.append(seg.text.strip())
                text = " ".join(parts)
                if prime and (
                    len(text) > 25
                    and (text in HOTWORDS or text in PRIMER)
                    or (len(text) > 20 and text == self.previous)
                ):
                    return "", lang
                if lang == "ru" and not reference:
                    text = russian_speech(text)
                return text, lang

            try:
                text, lang = run()
            except (RuntimeError, ValueError, MemoryError, OSError) as exc:
                check_cancelled(stop)
                if self.device == "CPU":
                    raise
                _log.warning("Falling back to CPU: %s", type(exc).__name__)
                self._fallback()
                text, lang = run()
            check_cancelled(stop)
            if not text or is_junk(text):
                return "", lang
            if not mic and not reference and lang == "ru":
                self.last_speech = time.monotonic()
                if final:
                    self.previous = text[-125:]
            return text, lang
