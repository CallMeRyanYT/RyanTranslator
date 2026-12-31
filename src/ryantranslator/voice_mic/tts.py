"""Russian preset synthesis with optional local RVC conversion."""

import asyncio
import base64
import hashlib
import io
import json
import queue
import socket
import subprocess
import time
from pathlib import Path
from threading import RLock, Thread

import numpy as np
import soxr

from ryantranslator.ai import memory
from ryantranslator.ai.models import check_cancelled, prepare_models
from ryantranslator.config import data_dir

from . import profiles, runtime

SILERO = "https://models.silero.ai/models/tts/ru/v4_ru.pt"
SILERO_HASH = "896ab96347d5bd781ab97959d4fd6885620e5aab52405d3445626eb7c1414b00"
VOICES = {"dmitry": "ru-RU-DmitryNeural", "svetlana": "ru-RU-SvetlanaNeural"}
EDGE_TIMEOUT = 1.2
EDGE_BACKOFF = 60.0


def read_audio(path, rate=48000):
    from faster_whisper.audio import decode_audio

    return decode_audio(str(path), sampling_rate=rate)


def decode_mp3_bytes(data: bytes, rate: int = 48000) -> np.ndarray:
    """Decode compressed MP3 audio completely in memory via PyAV without touching disk."""
    import av

    if not data:
        raise ValueError("Empty audio buffer returned by edge-tts")
    buf = io.BytesIO(data)
    resampler = av.AudioResampler(format="flt", layout="mono", rate=rate)
    chunks: list[np.ndarray] = []
    with av.open(buf, format="mp3") as container:
        for frame in container.decode(audio=0):
            for out in resampler.resample(frame):
                chunks.append(out.to_ndarray().reshape(-1))
        for out in resampler.resample(None):
            chunks.append(out.to_ndarray().reshape(-1))
    if not chunks:
        raise ValueError("No audio frames decoded from MP3 stream")
    return np.ascontiguousarray(np.concatenate(chunks), dtype=np.float32)


def _format_rate(speed: int | str | None) -> str:
    if isinstance(speed, str) and speed.endswith("%"):
        return speed
    value = int(speed or 0)
    value = max(-40, min(60, value))
    return f"{value:+d}%"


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
    result = np.tanh(audio).astype(np.float32)
    fade = np.linspace(0, 1, min(len(result) // 2, 480), dtype=np.float32)
    if len(fade):
        result[: len(fade)] *= fade
        result[-len(fade) :] *= fade[::-1]
    return np.ascontiguousarray(result, dtype=np.float32)


async def _edge_stream_bytes(text: str, voice_id: str, rate: str, stop) -> bytes:
    """Stream MP3 audio bytes from Microsoft Edge TTS directly into memory (IPv4 fast path)."""
    import aiohttp
    import edge_tts

    buf = io.BytesIO()
    connector = aiohttp.TCPConnector(family=socket.AF_INET)
    try:
        comm = edge_tts.Communicate(
            text,
            voice_id,
            rate=rate,
            pitch={"-5%": "-3Hz", "+18%": "+5Hz"}.get(rate, "+0Hz"),
            connector=connector,
            connect_timeout=1,
            receive_timeout=2,
            max_retries=0,
        )
        async for chunk in comm.stream():
            check_cancelled(stop)
            if chunk.get("type") == "audio":
                buf.write(chunk["data"])
    finally:
        await connector.close()
    return buf.getvalue()


class Voices:
    def __init__(self):
        self.models = data_dir() / "models"
        self.folder = data_dir() / "voice_profiles" / "ryan_profile"
        self.lock = RLock()
        self.python = None
        self.loaded = self.hint = ""
        self.rvc_ms = 0
        self.process = None
        self.backend = ""
        self._silero_verified = False
        self._edge_retry_at = 0.0

    def _shutdown(self):
        self.loaded = ""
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

        try:
            p.stdin.write(json.dumps(payload) + "\n")
            p.stdin.flush()
        except OSError:
            self._shutdown()
            raise
        Thread(target=read, daemon=True, name="synth-reply").start()
        deadline = time.monotonic() + 600
        try:
            while time.monotonic() < deadline:
                check_cancelled(stop)
                try:
                    return response.get(timeout=0.02)
                except queue.Empty:
                    pass
            raise TimeoutError("Voice synthesis timed out")
        except Exception:
            self._shutdown()
            raise

    def _call(self, action, progress, stop, **params):
        self.python = self.python or runtime.prepare(progress, stop)
        if action in ("load", "validate"):
            runtime.prepare_rvc(self.python, progress, stop)
        result = self._request(self.python, dict(action=action, models=str(self.models), **params), stop)
        if result.get("cuda"):
            self._shutdown()
        if "error" in result:
            raise RuntimeError(result["error"])
        if "pcm" in result:
            return np.frombuffer(base64.b64decode(result["pcm"]), dtype="<f4").copy()
        return result["ok"]

    def _local(self, action, text, progress, stop, speaker="aidar"):
        if not self._silero_verified:
            self.models.mkdir(parents=True, exist_ok=True)
            weights = self.models / "silero-v4-ru.pt"
            if not weights.exists() or hashlib.sha256(weights.read_bytes()).hexdigest() != SILERO_HASH:
                progress("Downloading offline Russian voices", 5)
                temp = weights.with_suffix(".part")
                temp.write_bytes(runtime.verified_download(SILERO, SILERO_HASH, stop))
                temp.replace(weights)
            self._silero_verified = True
        return self._call(action, progress, stop, speaker=speaker, text=text)

    def import_profile(self, path, index, progress, stop):
        with self.lock:
            profiles.install(
                path, index, self.folder, lambda p: self._call("validate", progress, stop, path=str(p))
            )
            self.unload()

    def unload(self):
        from threading import Event

        with self.lock, memory.allocation:
            if self.loaded:
                try:
                    self._call("unload", None, Event())
                except Exception:
                    self._shutdown()
                self.loaded = ""

    def preload(self, progress, stop, cpu=False):
        with self.lock:
            if not self.loaded and not (self.folder / "ryan.pth").is_file():
                raise ValueError("No Ryan RVC .pth loaded")
            if self.process and self.process.poll() is not None:
                self._shutdown()
            if not self.loaded:
                prepare_models(self.models, "rvc_base", True, progress, stop)
                progress("Warming up Ryan Profile", 97)
                with memory.allocation:
                    try:
                        self.loaded = self._call(
                            "load",
                            progress,
                            stop,
                            folder=str(self.folder),
                            base=str(self.models / "rvc_base"),
                            cpu=cpu,
                        )
                        progress(self.loaded, 100)
                    except Exception:
                        self._shutdown()
                        raise
            return self.loaded

    def convert(self, audio, cfg, progress, stop):
        self.preload(progress, stop)
        params = {
            k: getattr(cfg, k)
            for k in (
                "pitch_shift",
                "protect",
                "filter_radius",
                "index_rate",
                "rms_mix_rate",
                "f0_method",
            )
        }
        with memory.allocation:
            return self._call(
                "convert",
                progress,
                stop,
                pcm=base64.b64encode(audio.astype("<f4")).decode("ascii"),
                **params,
            )

    def _edge_synthesize(self, text: str, voice_key: str, speed, stop) -> np.ndarray:
        voice_id = VOICES[voice_key]
        rate = _format_rate(speed)
        raw_mp3 = asyncio.run(
            asyncio.wait_for(_edge_stream_bytes(text, voice_id, rate, stop), timeout=EDGE_TIMEOUT)
        )
        check_cancelled(stop)
        self.backend = voice_id
        return decode_mp3_bytes(raw_mp3, rate=48000)

    def warm(self, cfg, stop, progress=lambda *_: None):
        with self.lock:
            if cfg.voice_mode != "ryan_rvc":
                self.unload()
            try:
                self._local("warm-silero", "", progress, stop)
                progress("Offline voices ready", 100)
                if cfg.voice_mode == "ryan_rvc" and cfg.preload:
                    self.preload(progress, stop)
            except Exception as exc:
                check_cancelled(stop)
                progress(str(exc), 100)

    def base_voice(self, text, cfg, progress, stop):
        with self.lock:
            speed = {"Chill": -5, "Normal": 8, "Hyped": 18}[cfg.delivery]
            speaker = cfg.voice
            if speaker in VOICES:
                if time.monotonic() >= self._edge_retry_at:
                    try:
                        return self._edge_synthesize(text, speaker, speed, stop)
                    except Exception:
                        check_cancelled(stop)
                        self._edge_retry_at = time.monotonic() + EDGE_BACKOFF
                speaker = "aidar" if speaker == "dmitry" else "xenia"
                progress("Using offline Silero", 96)
            audio = self._local("silero", text, progress, stop, speaker=speaker)
            self.backend = "Silero • " + speaker
            return delivery(audio, speed)

    def synthesize(self, text, cfg, progress, stop, target=0.08):
        with self.lock:
            self.hint = ""
            self.rvc_ms = 0
            audio = self.base_voice(text, cfg, progress, stop)
            if cfg.voice_mode == "ryan_rvc":
                started = time.perf_counter()
                try:
                    converted = self.convert(audio, cfg, progress, stop)
                    if not len(converted) or not np.isfinite(converted).all():
                        raise ValueError("Invalid RVC output")
                    audio = converted
                    self.backend += " → " + self.loaded
                except Exception as exc:
                    check_cancelled(stop)
                    self.unload()
                    self.hint = f"{str(exc)[:100]} — using default Russian voice"
                    progress(self.hint, 100)
                self.rvc_ms = round((time.perf_counter() - started) * 1000)
            else:
                self.unload()
            return shape(audio, 48000, target)


def delivery(audio, speed):
    """Apply tempo independently of pitch to the offline PCM stream."""
    from fractions import Fraction

    import av

    pitch = {-5: 0.975, 8: 1, 18: 1.04}[speed]
    frame = av.AudioFrame.from_ndarray(audio.reshape(1, -1), format="flt", layout="mono")
    frame.sample_rate = 48000
    frame.time_base = Fraction(1, 48000)
    graph = av.filter.Graph()
    graph.link_nodes(
        graph.add_abuffer(sample_rate=48000, format="flt", layout="mono", time_base=frame.time_base),
        graph.add("asetrate", str(round(48000 * pitch))),
        graph.add("aresample", "48000"),
        graph.add("atempo", str((1 + speed / 100) / pitch)),
        graph.add("abuffersink"),
    )
    graph.configure()
    graph.push(frame)
    graph.push(None)
    chunks = []
    try:
        while True:
            chunks.append(graph.pull().to_ndarray().ravel())
    except av.error.EOFError:
        return np.concatenate(chunks) if chunks else audio
