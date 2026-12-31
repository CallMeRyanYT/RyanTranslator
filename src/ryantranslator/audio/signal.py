"""Bounded, mono 16 kHz transport from WASAPI to Silero."""

import time
from math import log10
from threading import Condition

import numpy as np
import soxr

RATE = 16_000
FRAME = 512  # Silero at 16 kHz, 32 ms


class AudioRing:
    """A slow consumer loses old audio instead of blocking the capture thread."""

    def __init__(self, seconds: float = 3.0):
        self._samples = np.empty(max(FRAME, round(seconds * RATE)), dtype=np.float32)
        self._ready = Condition()
        self._revision = 0
        self._written = 0.0
        self.captured = 0.0
        self._end = self._count = 0

    def write(self, chunk: np.ndarray) -> None:
        capacity = self._samples.size
        chunk = chunk[-capacity:]
        with self._ready:
            first = min(len(chunk), capacity - self._end)
            self._samples[self._end : self._end + first] = chunk[:first]
            self._samples[: len(chunk) - first] = chunk[first:]
            self._end = (self._end + len(chunk)) % capacity
            self._written = time.perf_counter()
            self._count = min(capacity, self._count + len(chunk))
            if self._count >= FRAME:
                self._ready.notify()

    def read(self, timeout: float = 0.1) -> np.ndarray | None:
        with self._ready:
            revision = self._revision
            self._ready.wait_for(lambda: self._count >= FRAME or revision != self._revision, timeout)
            if revision != self._revision or self._count < FRAME:
                return None
            start = (self._end - self._count) % self._samples.size
            self._count -= FRAME
            self.captured = self._written - self._count / RATE
            frame = self._samples[start : start + FRAME]
            if len(frame) == FRAME:
                return frame.copy()
            return np.concatenate((frame, self._samples[: FRAME - len(frame)]))

    def clear(self) -> None:
        with self._ready:
            self._end = self._count = 0
            self._revision += 1
            self._ready.notify_all()


class Resampler:
    """Downmix native, interleaved signed 16-bit PCM and retain filter state."""

    def __init__(self, rate: int, channels: int):
        self._channels = channels
        self._stream = soxr.ResampleStream(rate, RATE, 1, dtype="float32", quality="MQ")

    def convert(self, pcm: bytes) -> np.ndarray:
        samples = np.frombuffer(pcm, dtype="<i2").reshape(-1, self._channels)
        mono = samples.mean(axis=1, dtype=np.float32) * np.float32(1 / 32768)
        return self._stream.resample_chunk(mono)


def meter(chunk: np.ndarray) -> float:
    """Map -60 to 0 dBFS RMS onto the dashboard's 0..1 scale."""
    if not chunk.size:
        return 0.0
    power = float(np.mean(np.square(chunk)))
    return min(1.0, 1.0 + log10(power) / 6) if power > 1e-6 else 0.0
