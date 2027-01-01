"""Low-latency CPU translation with persistent keep-alive web + slang post-processing."""

import html
import logging
import re
import socket
import time
from collections.abc import Callable
from concurrent.futures import Future
from functools import partial
from http.cookiejar import DefaultCookiePolicy
from pathlib import Path
from threading import Event, Lock, Thread
from types import SimpleNamespace

import requests
from requests.adapters import HTTPAdapter
from urllib3.connection import HTTPSConnection
from urllib3.connectionpool import HTTPSConnectionPool
from urllib3.exceptions import ConnectTimeoutError, NewConnectionError

from .models import check_cancelled

WEB_TIMEOUT = 1.5
REVERSE_TIMEOUT = 3.0
RETRY_DELAY = 30.0
_log = logging.getLogger(__name__)
_request_lock = Lock()
_reverse_lock = Lock()
_GTX_URL = "https://translate.googleapis.com/translate_a/single"
_CLIENTS5_URL = "https://clients5.google.com/translate_a/t"
_MYMEMORY_URL = "https://api.mymemory.translated.net/get"
_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/134.0.0.0 Safari/537.36"
)


class _IPv4HTTPSConnection(HTTPSConnection):
    """Prefer IPv4 for web translation to avoid multi-second Windows IPv6 connect stalls."""

    def _new_conn(self) -> socket.socket:
        try:
            addrs = socket.getaddrinfo(self._dns_host, self.port, socket.AF_INET, socket.SOCK_STREAM)
        except socket.gaierror:
            return super()._new_conn()
        if not addrs:
            return super()._new_conn()
        err: OSError | None = None
        for af, socktype, proto, _, sa in addrs:
            sock = None
            try:
                sock = socket.socket(af, socktype, proto)
                for opt in self.socket_options or ():
                    sock.setsockopt(*opt)
                if isinstance(self.timeout, (int, float)):
                    sock.settimeout(self.timeout)
                if self.source_address:
                    sock.bind(self.source_address)
                sock.connect(sa)
                try:
                    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                except OSError:
                    pass
                return sock
            except OSError as exc:
                err = exc
                if sock is not None:
                    sock.close()
        if isinstance(err, TimeoutError):
            raise ConnectTimeoutError(self, f"Connection to {self.host} timed out.") from err
        raise NewConnectionError(self, f"Failed to establish a new connection: {err}") from err


class _IPv4HTTPSPool(HTTPSConnectionPool):
    ConnectionCls = _IPv4HTTPSConnection


class _IPv4Adapter(HTTPAdapter):
    def init_poolmanager(self, connections, maxsize, block=False, **pool_kwargs):
        super().init_poolmanager(connections, maxsize, block=block, **pool_kwargs)
        self.poolmanager.pool_classes_by_scheme = {
            **self.poolmanager.pool_classes_by_scheme,
            "https": _IPv4HTTPSPool,
        }


def _build_session() -> requests.Session:
    session = requests.Session()
    session.headers.update({"User-Agent": _USER_AGENT})
    session.cookies.set_policy(DefaultCookiePolicy(allowed_domains=[]))
    adapter = _IPv4Adapter(pool_connections=4, pool_maxsize=4)
    session.mount("https://", adapter)
    return session


_session = _build_session()
_fallback = _session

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


def _timeout_for(target: str) -> float:
    if target == "en" or WEB_TIMEOUT < 0.5:
        return WEB_TIMEOUT
    return max(WEB_TIMEOUT, REVERSE_TIMEOUT)


def _parse_gtx(data) -> str:
    if isinstance(data, list) and data and isinstance(data[0], list):
        joined = "".join(str(seg[0]) for seg in data[0] if isinstance(seg, list) and seg and seg[0])
        return joined.strip()
    return ""


def _parse_clients5(data) -> str:
    if isinstance(data, str):
        return data.strip()
    if isinstance(data, list) and data:
        parts = []
        for item in data:
            if isinstance(item, str) and item:
                parts.append(item)
            elif isinstance(item, list) and item and isinstance(item[0], str) and item[0]:
                parts.append(item[0])
        return " ".join(p.strip() for p in parts if p.strip()).strip()
    return ""


def _parse_mymemory(data) -> str:
    if not isinstance(data, dict):
        return ""
    if data.get("responseStatus") != 200 or data.get("quotaFinished"):
        return ""
    translated = (data.get("responseData") or {}).get("translatedText")
    if not isinstance(translated, str):
        return ""
    cleaned = html.unescape(translated).strip()
    if not cleaned or "MYMEMORY WARNING" in cleaned.upper():
        return ""
    return cleaned


def _google(text: str, language: str, target="en") -> str:
    """Translate via persistent IPv4 keep-alive session with multi-endpoint fallbacks."""
    source = language if language in ("ru", "en") else "auto"
    budget = _timeout_for(target)
    deadline = time.monotonic() + budget
    per_try = min(budget, 1.5) if target != "en" else budget

    # 1. Primary Google JSON endpoint (requests/urllib3 avoids httpx WAF 429s).
    remaining = deadline - time.monotonic()
    if remaining > 0.05:
        try:
            response = _session.get(
                _GTX_URL,
                params={"client": "gtx", "sl": source, "tl": target, "dt": "t", "q": text},
                timeout=min(remaining, per_try),
            )
            if response.status_code == 200:
                joined = _parse_gtx(response.json())
                if joined:
                    return joined
        except Exception:
            pass

    # 2. Secondary Google Chrome-extension endpoint (resists gtx-specific 429s).
    remaining = deadline - time.monotonic()
    if remaining > 0.05:
        try:
            response = _session.get(
                _CLIENTS5_URL,
                params={"client": "dict-chrome-ex", "sl": source, "tl": target, "q": text},
                timeout=min(remaining, per_try),
            )
            if response.status_code == 200:
                joined = _parse_clients5(response.json())
                if joined:
                    return joined
        except Exception:
            pass

    # 3. Non-Google backup (MyMemory) if both Google endpoints are rate-limited.
    remaining = deadline - time.monotonic()
    if remaining > 0.05 and source in ("ru", "en") and target in ("ru", "en") and source != target:
        try:
            response = _session.get(
                _MYMEMORY_URL,
                params={"q": text, "langpair": f"{source}|{target}"},
                timeout=remaining,
            )
            if response.status_code == 200:
                joined = _parse_mymemory(response.json())
                if joined:
                    return joined
        except Exception:
            pass

    # 4. Last-resort deep-translator mobile endpoint if budget remains.
    remaining = deadline - time.monotonic()
    if remaining <= 0.05:
        raise TimeoutError("Web translation timed out")

    from deep_translator import google

    google.requests = SimpleNamespace(get=partial(_fallback.get, timeout=remaining))
    return google.GoogleTranslator(source=source, target=target).translate(text)


def _online(text: str, language: str, stop: Event, target="en") -> str | None:
    """Bound total time including DNS, redirects and parsing. Drop late results."""
    timeout = _timeout_for(target)
    lock = _request_lock if target == "en" else _reverse_lock
    if target == "en":
        if not lock.acquire(blocking=False):
            return None
    else:
        wait_until = time.monotonic() + min(0.5, timeout)
        while not lock.acquire(blocking=False):
            check_cancelled(stop)
            if time.monotonic() >= wait_until:
                return None
            time.sleep(0.02)
    response: Future[str | None] = Future()
    deadline = time.monotonic() + timeout

    def request() -> None:
        try:
            result = _google(text, language) if target == "en" else _google(text, language, target)
        except Exception as exc:
            # Service exceptions can contain the user's transcript or query URL.
            _log.info("Web translation unavailable: %s", type(exc).__name__)
            result = None
        finally:
            lock.release()
        response.set_result(result)

    # OS name resolution may outlast socket timeouts. At most one daemon per
    # direction can remain outstanding and it never owns the engine or a Qt object.
    try:
        Thread(target=request, name="GoogleTranslate", daemon=True).start()
    except RuntimeError:
        lock.release()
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
