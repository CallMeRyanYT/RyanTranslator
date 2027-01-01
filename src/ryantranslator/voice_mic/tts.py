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


def _format_rate(speed: int | float | str | None) -> str:
    if isinstance(speed, str) and speed.endswith("%"):
        return speed
    value = round(float(speed or 0))
    value = max(-50, min(80, value))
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


async def _edge_stream_bytes(
    text: str, voice_id: str, rate: str, stop, *, pitch: str | None = None
) -> bytes:
    """Stream MP3 audio bytes from Microsoft Edge TTS directly into memory (IPv4 fast path)."""
    import aiohttp
    import edge_tts

    buf = io.BytesIO()
    connector = aiohttp.TCPConnector(family=socket.AF_INET)
    edge_pitch = pitch if pitch is not None else {"-5%": "-3Hz", "+18%": "+5Hz"}.get(rate, "+0Hz")
    try:
        comm = edge_tts.Communicate(
            text,
            voice_id,
            rate=rate,
            pitch=edge_pitch,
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

    def profile_info(self) -> dict[str, str]:
        return profiles.read_meta(self.folder)

    def import_profile(self, path, index, progress, stop):
        with self.lock:
            meta = profiles.install(
                path, index, self.folder, lambda p: self._call("validate", progress, stop, path=str(p))
            )
            self.unload()
            return meta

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

    def _edge_synthesize(
        self, text: str, voice_key: str, speed, stop, *, pitch: str | None = None
    ) -> np.ndarray:
        voice_id = VOICES[voice_key]
        rate = _format_rate(speed)
        default_pitch = {"-5%": "-3Hz", "+18%": "+5Hz"}.get(rate, "+0Hz")
        coro = (
            _edge_stream_bytes(text, voice_id, rate, stop, pitch=pitch)
            if pitch is not None and pitch != default_pitch
            else _edge_stream_bytes(text, voice_id, rate, stop)
        )
        raw_mp3 = asyncio.run(asyncio.wait_for(coro, timeout=EDGE_TIMEOUT))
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
            base_speed, pitch_factor, edge_pitch = {
                "Chill": (-5.0, 0.975, "-3Hz"),
                "Normal": (8.0, 1.0, "+0Hz"),
                "Hyped": (18.0, 1.04, "+5Hz"),
            }[cfg.delivery]
            speed_mult = float(np.clip(getattr(cfg, "voice_speed", 1.0), 0.65, 1.6))
            combined_speed = ((1.0 + base_speed / 100.0) * speed_mult - 1.0) * 100.0
            speaker = cfg.voice
            if speaker in VOICES:
                if time.monotonic() >= self._edge_retry_at:
                    try:
                        return self._edge_synthesize(
                            text, speaker, combined_speed, stop, pitch=edge_pitch
                        )
                    except Exception:
                        check_cancelled(stop)
                        self._edge_retry_at = time.monotonic() + EDGE_BACKOFF
                speaker = "aidar" if speaker == "dmitry" else "xenia"
                progress("Using offline Silero", 96)
            audio = self._local("silero", text, progress, stop, speaker=speaker)
            self.backend = "Silero • " + speaker
            return delivery(audio, combined_speed, pitch=pitch_factor)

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


def delivery(audio, speed, *, pitch=None):
    """Apply tempo independently of pitch to the offline PCM stream."""
    from fractions import Fraction

    import av

    if pitch is None:
        pitch = {-5: 0.975, 8: 1.0, 18: 1.04}.get(speed, 1.0)
    tempo = max(0.5, min(2.0, (1.0 + speed / 100.0) / pitch))
    if abs(pitch - 1.0) < 1e-4 and abs(tempo - 1.0) < 1e-4:
        return np.ascontiguousarray(audio, dtype=np.float32)
    frame = av.AudioFrame.from_ndarray(audio.reshape(1, -1), format="flt", layout="mono")
    frame.sample_rate = 48000
    frame.time_base = Fraction(1, 48000)
    graph = av.filter.Graph()
    nodes = [
        graph.add_abuffer(sample_rate=48000, format="flt", layout="mono", time_base=frame.time_base),
    ]
    if abs(pitch - 1.0) >= 1e-4:
        nodes.append(graph.add("asetrate", str(round(48000 * pitch))))
        nodes.append(graph.add("aresample", "48000"))
    nodes.append(graph.add("atempo", f"{tempo:.4f}"))
    nodes.append(graph.add("abuffersink"))
    graph.link_nodes(*nodes)
    graph.configure()
    graph.push(frame)
    graph.push(None)
    chunks = []
    try:
        while True:
            chunks.append(graph.pull().to_ndarray().ravel())
    except av.error.EOFError:
        return np.concatenate(chunks) if chunks else audio
