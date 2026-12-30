"""Low-latency CPU translation with persistent keep-alive web + slang post-processing."""

import logging
import re
import time
from collections.abc import Callable
from concurrent.futures import Future
from functools import partial
from pathlib import Path
from threading import Event, Lock, Thread
from types import SimpleNamespace

import requests
from requests.adapters import HTTPAdapter

from .models import check_cancelled

WEB_TIMEOUT = 1.2
RETRY_DELAY = 30.0
_log = logging.getLogger(__name__)
_request_lock = Lock()
_GTX_URL = "https://translate.googleapis.com/translate_a/single"

_session = requests.Session()
_adapter = HTTPAdapter(pool_connections=4, pool_maxsize=4)
_session.mount("https://", _adapter)
_session.mount("http://", _adapter)

# Expand spoken shorthand only on the copy passed to the offline model. The
# displayed transcript and the optional web translator keep the actual words.
_SPOKEN = {
    "ща": "сейчас",
    "щас": "сейчас",
    "щяс": "сейчас",
    "чё": "что",
    "чо": "что",
    "ваще": "вообще",
    "седня": "сегодня",
    "сёдня": "сегодня",
    "плиз": "пожалуйста",
    "спс": "спасибо",
    "я хз": "я без понятия",
    "хз": "не знаю",
    "не пушь": "не атакуй",
    "не пушьте": "не атакуйте",
    "не рашите": "не атакуйте сразу",
    "я на лоу хп": "у меня осталось мало здоровья",
    "у меня лоу хп": "у меня осталось мало здоровья",
    "он на лоу хп": "у него осталось мало здоровья",
    "я афк": "я отошёл от компьютера",
}
_SHORTCUT = re.compile(r"\b(" + "|".join(map(re.escape, _SPOKEN)) + r")\b", re.IGNORECASE)


def expand_spoken(text: str) -> str:
    def replace(match):
        token = match.group()
        word = _SPOKEN[token.casefold()]
        return word.capitalize() if token[0].isupper() else word

    return _SHORTCUT.sub(replace, text)


class OpusTranslator:
    """Helsinki-NLP/opus-mt-ru-en converted to CTranslate2 by Sams200."""

    def __init__(self, directory: Path):
        import ctranslate2
        import sentencepiece

        self.source = sentencepiece.SentencePieceProcessor(
            model_proto=(directory / "source.spm").read_bytes()
        )
        self.target = sentencepiece.SentencePieceProcessor(
            model_proto=(directory / "target.spm").read_bytes()
        )
        self.model = ctranslate2.Translator(
            str(directory), device="cpu", compute_type="int8", inter_threads=1, intra_threads=4
        )

    def __call__(self, text: str) -> str:
        # Marian was trained one sentence at a time. The conversion disables
        # add_source_eos, so SentencePiece must supply the final </s> itself.
        sentences = re.split(r"(?<=[.!?…])\s+", text.strip())
        pieces = self.source.encode(sentences, out_type=str, add_eos=True)
        results = self.model.translate_batch(
            pieces,
            beam_size=1,
            no_repeat_ngram_size=3,
            max_decoding_length=min(128, 3 * max(map(len, pieces)) + 10),
        )
        return " ".join(self.target.decode(item.hypotheses[0]).strip() for item in results)


def _google(text: str, language: str, target="en") -> str:
    """Translate via persistent HTTP keep-alive session (fast JSON endpoint + deep-translator fallback)."""
    source = language if language in ("ru", "en") else "auto"
    try:
        response = _session.get(
            _GTX_URL,
            params={"client": "gtx", "sl": source, "tl": target, "dt": "t", "q": text},
            timeout=WEB_TIMEOUT,
        )
        if response.status_code == 200:
            data = response.json()
            if isinstance(data, list) and data and isinstance(data[0], list):
                joined = "".join(str(seg[0]) for seg in data[0] if seg and seg[0])
                if joined.strip():
                    return joined.strip()
    except Exception:
        pass

    from deep_translator import google

    google.requests = SimpleNamespace(get=partial(_session.get, timeout=WEB_TIMEOUT))
    return google.GoogleTranslator(source=source, target=target).translate(text)


def _online(text: str, language: str, stop: Event, target="en") -> str | None:
    """Bound total time including DNS, redirects and parsing. Drop late results."""
    if not _request_lock.acquire(blocking=False):
        return None
    response: Future[str | None] = Future()
    deadline = time.monotonic() + WEB_TIMEOUT

    def request() -> None:
        try:
            result = _google(text, language) if target == "en" else _google(text, language, target)
        except Exception as exc:
            # Service exceptions can contain the user's transcript or query URL.
            _log.info("Web translation unavailable: %s", type(exc).__name__)
            result = None
        finally:
            _request_lock.release()
        response.set_result(result)

    # OS name resolution may outlast socket timeouts. At most one daemon
    # can remain outstanding and it never owns the engine or a Qt object.
    try:
        Thread(target=request, name="GoogleTranslate", daemon=True).start()
    except RuntimeError:
        _request_lock.release()
        return None
    while (remaining := deadline - time.monotonic()) > 0:
        check_cancelled(stop)
        try:
            result = response.result(timeout=min(remaining, 0.05))
            return result.strip() if result else None
        except TimeoutError:
            pass
    return None


class Translator:
    def __init__(self, local: Callable[[str], str], web: bool, stop: Event, glossary=None):
        self.local = local
        self.web = web
        self.stop = stop
        self.glossary = glossary
        self.retry_at = 0.0

    def translate(self, text: str, language: str, final: bool) -> tuple[str, bool]:
        """Return (English text, local). Never feed another language to RU→EN."""
        check_cancelled(self.stop)
        if language == "en":
            return text, True
        # Interim RU previews should never wait on the network. Only transmit
        # completed phrases to Google when the local model supports the source.
        if self.web and (final or language != "ru") and time.monotonic() >= self.retry_at:
            query = text
            tokens = {}
            if language == "ru" and self.glossary is not None:
                query, tokens = self.glossary.prepare_slang(text)
            result = _online(query, language, self.stop)
            if result and tokens:
                restored, ok = self.glossary.restore_slang(result, tokens)
                if ok and restored:
                    return restored, False
                # If placeholders were altered by the remote service, retry raw text cleanly.
                result = _online(text, language, self.stop)
            if result and (result != text or language != "ru"):
                return result, False
            self.retry_at = time.monotonic() + RETRY_DELAY
        check_cancelled(self.stop)
        return (self.local(expand_spoken(text)) if language == "ru" else ""), True
