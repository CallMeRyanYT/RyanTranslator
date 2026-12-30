"""Ultra-fast Russian TTS: zero-disk in-memory edge-tts + 48 kHz Silero fallback + optional clone."""

import asyncio
import base64
import hashlib
import io
import json
import logging
import queue
import socket
import subprocess
import tempfile
import time
import wave
from pathlib import Path
from threading import Lock, Thread

import numpy as np
import soxr

from ryantranslator.ai.models import check_cancelled, prepare_models
from ryantranslator.config import data_dir

from . import runtime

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


def save_sample(path, samples, rate):
    if not 5 <= len(samples) / rate <= 15:
        raise ValueError("Choose 5–15 seconds of clear speech.")
    if not np.isfinite(samples).all() or np.sqrt(np.mean(samples**2)) < 0.001:
        raise ValueError("The recording is silent. Check the mic and try again.")
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    with wave.open(str(temp), "wb") as f:
        f.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        f.writeframes((samples.clip(-1, 1) * 32767).astype("<i2").tobytes())
    temp.replace(path)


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
    result = np.clip(audio, np.float32(-1), np.float32(1)).astype(np.float32, copy=False)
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
        self.sample = data_dir() / "voice_profiles" / "reference.wav"
        self.profile = self.sample.with_name("qwen3-0.6b.pt")
        self.lock = Lock()
        self.process = None
        self.backend = ""
        self._silero_verified = False
        self._edge_retry_at = 0.0

    def _shutdown(self):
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

        p.stdin.write(json.dumps(payload) + "\n")
        p.stdin.flush()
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

    def _local(self, action, text, path, offload, progress, stop, *, inline=False, speaker="aidar"):
        python = runtime.prepare(progress, stop)
        self.models.mkdir(parents=True, exist_ok=True)
        if action in ("silero", "warm-silero"):
            weights = self.models / "silero-v4-ru.pt"
            if not self._silero_verified:
                if not weights.exists() or hashlib.sha256(weights.read_bytes()).hexdigest() != SILERO_HASH:
                    progress("Downloading the offline Russian voice", 5)
                    temp = weights.with_suffix(".part")
                    temp.write_bytes(runtime.verified_download(SILERO, SILERO_HASH, stop))
                    temp.replace(weights)
                self._silero_verified = True
        else:
            prepare_models(self.models, "qwen3-tts", True, progress, stop)
        check_cancelled(stop)
        if not action.startswith("warm-"):
            progress(
                "Extracting your voice prompt" if action == "build" else "Synthesizing Russian speech",
                97,
            )
        payload = dict(
            models=str(self.models),
            action=action,
            text=text,
            output=str(path) if path is not None else "",
            profile=str(self.profile),
            sample=str(self.sample),
            offload=offload,
            inline=inline,
            speaker=speaker,
        )
        result = self._request(python, payload, stop)
        if result.get("cuda"):
            self._shutdown()
            progress("Retrying voice synthesis on CPU", 97)
            result = self._request(python, dict(payload, cpu=True), stop)
        if "error" in result:
            self._shutdown()
            raise RuntimeError(f"Voice engine failed ({result['error']})")
        self.backend = result["ok"]
        if inline and "pcm16_b64" in result:
            raw = base64.b64decode(result["pcm16_b64"])
            return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32767.0
        return None

    def _edge_synthesize(self, text: str, voice_key: str, speed, stop) -> np.ndarray:
        voice_id = VOICES[voice_key]
        rate = _format_rate(speed)
        raw_mp3 = asyncio.run(
            asyncio.wait_for(_edge_stream_bytes(text, voice_id, rate, stop), timeout=EDGE_TIMEOUT)
        )
        check_cancelled(stop)
        self.backend = voice_id
        return decode_mp3_bytes(raw_mp3, rate=48000)

    def warm(self, cfg, stop):
        """Warm fast CPU Silero fallback when already installed. Never load Qwen3-TTS unless chosen."""
        if not (data_dir() / "voice-runtime" / ".qwen-0.1.1-ready").exists():
            return
        if cfg.voice == "clone" and self.profile.exists():
            from ryantranslator.ai.models import SNAPSHOTS

            if not all((self.models / "qwen3-tts" / f).exists() for f in SNAPSHOTS["qwen3-tts"].files):
                return
            name = "clone"
        elif (self.models / "silero-v4-ru.pt").exists():
            # Pre-warm Silero on CPU (0 GB VRAM) so offline/timeout fallback takes ~75ms.
            name = "silero"
        else:
            return
        with self.lock:
            self._local("warm-" + name, "", None, cfg.offload_tts, lambda *_: None, stop)

    def build(self, text, offload, progress, stop):
        if not text.strip() or not self.sample.is_file():
            raise ValueError("Record or import a sample and enter its exact words.")
        with self.lock:
            self._local("build", text, None, offload, progress, stop)

    def synthesize(self, text, cfg, progress, stop, target=0.08):
        with self.lock:
            check_cancelled(stop)
            voice = cfg.voice
            if voice == "clone" and not self.profile.is_file():
                progress("No profile yet • using offline Silero", 0)
                voice = "silero"

            norm_target = target if cfg.normalize_voice else None
            speaker = "xenia" if voice == "svetlana" else "aidar"

            if voice in VOICES and time.monotonic() >= self._edge_retry_at:
                try:
                    samples = self._edge_synthesize(
                        text, voice, getattr(cfg, "voice_speed", 10), stop
                    )
                    return shape(samples, 48000, norm_target)
                except InterruptedError:
                    raise
                except Exception as exc:
                    logging.warning("Edge voice unavailable (%s); falling back to Silero", type(exc).__name__)
                    self._edge_retry_at = time.monotonic() + EDGE_BACKOFF
                    voice = "silero"
            elif voice in VOICES:
                voice = "silero"

            if voice == "silero":
                with tempfile.TemporaryDirectory() as temp:
                    path = Path(temp) / "voice.wav"
                    inline_audio = self._local(
                        "silero",
                        text,
                        path,
                        True,
                        progress,
                        stop,
                        inline=True,
                        speaker=speaker,
                    )
                    check_cancelled(stop)
                    if inline_audio is not None:
                        return shape(inline_audio, 48000, norm_target)
                    return shape(read_audio(path), 48000, norm_target)

            with tempfile.TemporaryDirectory() as temp:
                path = Path(temp) / "voice.wav"
                try:
                    self._local(voice, text, path, cfg.offload_tts, progress, stop, speaker=speaker)
                except InterruptedError:
                    raise
                except (RuntimeError, OSError) as exc:
                    if voice != "clone":
                        raise
                    logging.warning("Clone unavailable: %s", type(exc).__name__)
                    progress("Cloning unavailable • switching to Silero", 0)
                    inline_audio = self._local(
                        "silero", text, path, True, progress, stop, inline=True, speaker=speaker
                    )
                    if inline_audio is not None:
                        return shape(inline_audio, 48000, norm_target)
                check_cancelled(stop)
                return shape(read_audio(path), 48000, norm_target)
