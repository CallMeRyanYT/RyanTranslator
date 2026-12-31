"""Bounded, low-latency translations. Turbo Slang default + fast GPU local LLM."""

import hashlib
import json
import logging
import multiprocessing as mp
import os
import re
import sys
import threading
import time
from collections import OrderedDict, deque
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

import requests

from . import memory
from .glossary import Glossary
from .models import SNAPSHOTS, check_cancelled, prepare_models
from .stream_stt import Line
from .stt import DecodeMetrics
from .translation import OpusTranslator, Translator, _online

OPTIONS = dict(temperature=0.2, top_p=0.85, presence_penalty=1.0, max_tokens=64)
LOCAL_LLM_KEY = "qwen2.5-1.5b"
FORWARD = (
    "Translate the last live Discord Russian line into natural punchy English. "
    "Understand gaming slang, brainrot, idioms and profanity. Preserve names, negation and intensity. "
    "Return ONLY the English translation with no quotes or notes. /no_think"
)
REVERSE = (
    "Translate this English line into casual native Russian for Discord voice chat. "
    "Match energy, preserve names, numbers and swearing. "
    "Return ONLY the Russian text to speak with no quotes or notes. /no_think"
)


def messages(text, context, glossary, reverse=False, language="ru"):
    system = REVERSE if reverse else FORWARD
    if not reverse and language != "ru":
        system = system.replace("Russian", f"language {language}")
    data = {
        "previous": [] if reverse else list(context)[-4:],
        "hints": glossary.matches(text),
        "translate": text,
    }
    payload = json.dumps(data, ensure_ascii=False).replace("<|", "< |")
    return [{"role": "system", "content": system}, {"role": "user", "content": payload}]


def prompt_for(chat, *, thinking_stub: bool = True):
    base = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in chat)
    if thinking_stub:
        return base + "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    return base + "<|im_start|>assistant\n"


def clean(text, reverse=False):
    if not isinstance(text, str):
        return ""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S | re.I)
    if "<think>" in text.lower():
        return ""
    text = " ".join(text.split()).strip('“”"«»')
    text = re.sub(r"^(?:translation|english|russian|перевод|subtitle)\s*:\s*", "", text, flags=re.I)
    if not text or len(text) > 650 or (reverse and not re.search("[А-Яа-яЁё]", text)):
        return ""
    if not reverse and re.search("[А-Яа-яЁё]", text) and not re.search("[a-z]", text, re.I):
        return ""
    return text


def cpu_backend():
    path = (
        Path(sys._MEIPASS) / "llama-cpu"
        if getattr(sys, "frozen", False)
        else Path(__file__).resolve().parents[3] / ".cache" / "llama-cpu"
    )
    if (path / "llama.dll").is_file():
        os.environ["LLAMA_CPP_LIB_PATH"] = str(path)
        os.environ["MTMD_CPP_LIB"] = str(path)


def _serve(pipe, abort, path, layers):
    # This process cannot take down capture or the UI on native allocation failure.
    try:
        if layers == 0:
            cpu_backend()
        else:
            os.environ.pop("LLAMA_CPP_LIB_PATH", None)
            os.environ.pop("MTMD_CPP_LIB", None)
        import llama_cpp

        if layers != 0 and not llama_cpp.llama_supports_gpu_offload():
            raise RuntimeError("GPU offloading unavailable")
        threads = max(2, (os.cpu_count() or 8) // 2)
        model = llama_cpp.Llama(
            model_path=path,
            n_gpu_layers=layers,
            n_ctx=512,
            n_batch=256,
            n_threads=threads,
            n_threads_batch=threads,
            verbose=False,
        )
        pipe.send(("ready", layers))
        while True:
            prompt = pipe.recv()
            if prompt is None:
                break
            if len(model.tokenize(prompt.encode(), special=True)) > 440:
                pipe.send(("result", ""))
                continue
            result = model(
                prompt,
                stop=["<|im_end|>", "<|endoftext|>", "<think>", "\n"],
                **OPTIONS,
                stopping_criteria=llama_cpp.StoppingCriteriaList([lambda *_: abort.is_set()]),
            )
            pipe.send(("result", result["choices"][0]["text"]))
        model.close()
    except (EOFError, BrokenPipeError):
        pass
    except Exception as exc:
        pipe.send(
            ("error", type(exc).__name__ + (f" {exc}" if os.getenv("RYANTRANSLATOR_DEBUG") else ""))
        )
    finally:
        pipe.close()


class LocalModel:
    def __init__(self, root, model_key: str = LOCAL_LLM_KEY):
        self.root = root
        self.model_key = model_key
        self.lock = threading.RLock()
        self.worker = self.conn = self.abort = None
        self.layers = 0
        self.status = "Waiting for Qwen"
        self.loading = False
        self.ready = False
        self.closed = threading.Event()
        self._verified = False

    def _file(self):
        snap = SNAPSHOTS[self.model_key]
        name = next(iter(snap.files))
        path = self.root / self.model_key / name
        size, digest = snap.files[name]
        if not path.exists() or path.stat().st_size != size:
            self.status = "Downloading Qwen2.5 1.5B • 1.0 GB"
            try:
                from huggingface_hub import hf_hub_download

                hf_hub_download(
                    repo_id=snap.repo,
                    filename=name,
                    revision=snap.revision,
                    local_dir=str(path.parent),
                    token=False,
                )
            except Exception:
                check_cancelled(self.closed)
                prepare_models(self.root, self.model_key, True, self._download_status, self.closed)
                self._verified = True
        check_cancelled(self.closed)
        if not self._verified:
            with path.open("rb") as f:
                actual = hashlib.file_digest(f, "sha256").hexdigest()
            if actual != digest:
                prepare_models(self.root, self.model_key, True, self._download_status, self.closed)
            self._verified = True
        return path

    def _download_status(self, message, percent):
        self.status = f"{message} • {percent}%"

    def _wait(self, stop, timeout):
        deadline = time.monotonic() + timeout
        while not self.conn.poll(0.02):
            if stop.is_set() or self.closed.is_set():
                self.abort.set()
                raise InterruptedError
            if time.monotonic() > deadline:
                raise TimeoutError
            if not self.worker.is_alive():
                raise EOFError
        kind, result = self.conn.recv()
        if kind == "error":
            raise RuntimeError(result)
        return result

    def _load(self, path, count):
        context = mp.get_context("spawn")
        self.conn, child = context.Pipe()
        self.abort = context.Event()
        self.worker = context.Process(
            target=_serve, args=(child, self.abort, str(path), count), daemon=True
        )
        self.worker.start()
        child.close()
        self.layers = self._wait(self.closed, 100)
        label = "Qwen2.5-1.5B" if self.model_key == "qwen2.5-1.5b" else "Qwen3"
        if self.layers == -1:
            self.status = f"{label} • GPU"
        elif self.layers > 0:
            self.status = f"{label} • {self.layers} GPU layers"
        else:
            self.status = f"{label} • CPU"
        self.ready = True

    def prepare(self):
        if self.loading or self.ready or self.closed.is_set():
            return
        self.loading = True

        def run():
            try:
                path = self._file()
                with self.lock, memory.allocation:
                    check_cancelled(self.closed)
                    self.status = "Loading fast local LLM"
                    layers = (
                        memory.fast_llm_layers(memory.free_mib())
                        if self.model_key == "qwen2.5-1.5b"
                        else memory.layers(memory.free_mib())
                    )
                    try:
                        self._load(path, layers)
                    except Exception:
                        self._stop()
                        check_cancelled(self.closed)
                        if not layers:
                            raise
                        self._load(path, 0)
            except Exception as exc:
                self.status = f"Qwen unavailable ({type(exc).__name__})"
                with self.lock:
                    self._stop()
                logging.warning(
                    "Qwen unavailable: %s",
                    type(exc).__name__,
                    exc_info=bool(os.getenv("RYANTRANSLATOR_DEBUG")),
                )
            finally:
                self.loading = False

        threading.Thread(target=run, daemon=True, name="qwen-loader").start()

    def complete(self, chat, stop):
        if not self.ready:
            return ""
        use_think = self.model_key.startswith("qwen3")
        with self.lock:
            if not self.ready:
                return ""
            check_cancelled(stop)
            try:
                self.abort.clear()
                self.conn.send(prompt_for(chat, thinking_stub=use_think))
                return self._wait(stop, 12)
            except Exception as exc:
                if isinstance(exc, InterruptedError):
                    if self.conn.poll(0.3):
                        try:
                            if self.conn.recv()[0] == "result":
                                raise InterruptedError from exc
                        except (EOFError, BrokenPipeError):
                            pass
                    self._stop()
                    self.status = "Paused"
                    raise
                self._stop()
                self.status = "Qwen restarting on CPU"
                try:
                    self._load(self._file(), 0)
                    self.conn.send(prompt_for(chat, thinking_stub=use_think))
                    return self._wait(stop, 12)
                except Exception:
                    self._stop()
                    self.status = "Qwen unavailable • using fallback"
                    check_cancelled(stop)
                    return ""

    def _stop(self):
        self.ready = False
        if self.worker and self.worker.is_alive():
            self.worker.terminate()
            self.worker.join(timeout=2)
        if self.conn:
            self.conn.close()
        self.conn = self.worker = None

    def close(self):
        self.closed.set()
        if self.abort:
            self.abort.set()
        with self.lock:
            self._stop()


def cloud(cfg, chat):
    url = cfg.endpoint.rstrip("/")
    parsed = urlparse(url)
    if parsed.scheme != "https" and not (
        parsed.scheme == "http" and parsed.hostname in ("localhost", "127.0.0.1", "::1")
    ):
        raise ValueError("Use HTTPS or a local endpoint")
    if not url.endswith("/chat/completions"):
        url += "/chat/completions"
    token = getattr(cfg, "api_key", "") or os.getenv("RYANTRANSLATOR_API_KEY", "")
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    response = requests.post(
        url,
        json={"model": cfg.endpoint_model, "messages": chat, **OPTIONS},
        headers=headers,
        timeout=(3, 10),
        allow_redirects=False,
    )
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"]


def web_reverse(text, stop):
    """A typed web reply requires neither a microphone nor local recognition models."""
    check_cancelled(stop)
    result = clean(_online(text, "en", stop, target="ru"), True)
    if not result:
        raise RuntimeError("Reverse translation unavailable. Check internet or choose Local LLM.")
    return result


@dataclass(frozen=True, slots=True)
class Job:
    generation: int
    line: Line | None
    language: str
    metrics: DecodeMetrics
    captured: float
    tick: int


class TranslationQueue:
    """Ordered commits plus one replaceable preview. Producers never wait for translation."""

    def __init__(self):
        self.ready = threading.Condition()
        self.finals = deque()
        self.latest = None

    def put(self, job):
        with self.ready:
            self.latest = job
            if job.line.final:
                self.finals.append(job)
            self.ready.notify()

    def take(self):
        with self.ready:
            if not self.ready.wait_for(lambda: self.finals or self.latest, 0.1):
                return None
            job = self.finals.popleft() if self.finals else self.latest
            if job is self.latest:
                self.latest = None
            return job

    def stale(self, job):
        with self.ready:
            return not job.line.final and self.latest is not None

    def clear(self):
        with self.ready:
            self.finals.clear()
            self.latest = None
            self.ready.notify_all()


REACTIONS = {
    "да": "Yes",
    "нет": "No",
    "блять": "Fuck",
    "забей": "Forget it",
    "жесть": "That's wild",
    "погнали": "Let's go",
    "подожди": "Wait",
    "хз": "No idea",
    "пон": "Got it",
    "имба": "Overpowered",
}


class PhraseCache:
    def __init__(self, glossary):
        self.glossary = glossary
        self.entries = OrderedDict()
        self.sources = None
        self.refresh()

    def refresh(self):
        words = getattr(self.glossary, "words", {})
        names = getattr(getattr(self.glossary, "names", None), "words", None)
        if self.sources and self.sources[0] is words and self.sources[1] is names:
            return
        self.entries.clear()
        self.sources = (words, names)
        for word, hint in (REACTIONS | words).items():
            self.put(("seed", word.casefold()), (hint.split(" / ")[0], True))

    def get(self, key):
        if key in self.entries:
            self.entries.move_to_end(key)
            return self.entries[key]

    def put(self, key, value):
        self.entries[key] = value
        self.entries.move_to_end(key)
        if len(self.entries) > 2000:
            self.entries.popitem(last=False)


class Dialogue:
    def __init__(self, cfg, root, glossary=None):
        self.config = cfg
        self.glossary = glossary or Glossary()
        self.cache = PhraseCache(self.glossary)
        self.context = deque(maxlen=4)
        self.qwen = LocalModel(root)
        self.opus = OpusTranslator(root / "opus-mt-ru-en")
        self.retry_at = 0
        self.last_engine = ""
        if cfg.translator == "local":
            self.qwen.prepare()

    def translate(self, text, language, final, stop, reverse=False):
        check_cancelled(stop)
        names = getattr(self.glossary, "names", None)
        if names and (reverse or language == "ru"):
            text = names.replace(text, reverse)
            if text.strip(" !?.,") in (names.words.values() if reverse else names.words):
                self.last_engine = "Friend names"
                return text, True
        cacheable = not reverse and language == "ru"
        if cacheable:
            self.cache.refresh()
            key = ("final" if final and self.config.translator != "offline" else "preview", text)
            cached = self.cache.get(("seed", text.casefold().strip(" .!?…,-"))) or self.cache.get(key)
            if cached:
                self.last_engine = "Phrase cache"
                return cached
        result, offline = self._translate(text, language, final, stop, reverse)
        if names and (reverse or language == "ru"):
            result = names.replace(result, reverse)
        if cacheable and result and (not final or not offline or self.config.translator == "offline"):
            self.cache.put(key, (result, offline))
        return result, offline

    def polish(self, text, context, stop):
        if not self.qwen.ready or (len(text.split()) < 6 and not self.glossary.matches(text)):
            return ""
        result = clean(self.qwen.complete(messages(text, context, self.glossary), stop))
        return self.glossary.names.replace(result, False) if result else ""

    def _translate(self, text, language, final, stop, reverse):
        check_cancelled(stop)
        mode = self.config.translator
        if not final and language not in ("ru", "en"):
            return "", True
        if language == "en" and not reverse:
            self.last_engine = "English"
            return text, True
        # Cheap previews keep pace with speech, even during model setup.
        if final and mode in ("local", "endpoint"):
            if mode == "local" and reverse and not self.qwen.ready and not self.config.web_fallback:
                self.qwen.prepare()
                while self.qwen.loading:
                    if stop.wait(0.05):
                        raise InterruptedError
            chat = messages(text, self.context.copy(), self.glossary, reverse, language)
            try:
                output = (
                    cloud(self.config, chat) if mode == "endpoint" else self.qwen.complete(chat, stop)
                )
                result = clean(output, reverse)
                check_cancelled(stop)
                if result:
                    self.last_engine = "Endpoint" if mode == "endpoint" else self.qwen.status
                    return result, mode == "local"
            except InterruptedError:
                raise
            except Exception as exc:
                logging.info("LLM unavailable: %s", type(exc).__name__)
        if reverse:
            if mode == "offline":
                raise RuntimeError(
                    "Select Turbo Slang, Local GPU LLM or an endpoint to translate English into Russian."
                )
            if mode == "local" and not self.config.web_fallback:
                if not self.qwen.loading and not self.qwen.ready:
                    self.qwen.prepare()
                raise RuntimeError(self.qwen.status + " • try again when ready")
            if mode == "endpoint" and not self.config.web_fallback:
                raise RuntimeError("Endpoint unavailable. Check the URL, model name and API key.")
            result = web_reverse(text, stop)
            self.last_engine = "Turbo Slang"
            return result, False
        # Turbo Slang mode (web + slang_glossary.json) with instant local OPUS fallback.
        web = mode == "web" or (mode in ("local", "endpoint") and self.config.web_fallback)
        if language == "ru" and (hint := self.glossary.exact(text)):
            self.last_engine = "Slang Glossary"
            return hint.split(" / ")[0], True
        service = Translator(self.opus, web, stop, glossary=self.glossary if web else None)
        service.retry_at = self.retry_at
        output, offline = service.translate(text, language, final)
        self.retry_at = service.retry_at
        self.last_engine = "Local OPUS" if offline else "Turbo Slang"
        return output, offline

    def remember(self, source, target):
        self.context.append([source[:220], target[:220]])

    def close(self):
        self.qwen.close()
