"""Mono PCM storage and export processing. No microphone access here."""

import wave

import numpy as np


def save(path, audio):
    if not len(audio) or not np.isfinite(audio).all():
        raise ValueError("No usable recording.")
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".wav.part")
    with wave.open(str(temp), "wb") as f:
        f.setparams((1, 2, 48000, 0, "NONE", "not compressed"))
        f.writeframes((audio.clip(-1, 1) * 32767).round().astype("<i2").tobytes())
    temp.replace(path)


def clean(audio):
    # First order 80 Hz DC blocker, vectorized in short blocks for numerical stability.
    x = np.asarray(audio, dtype=np.float32)
    y = np.empty_like(x)
    alpha = np.exp(-2 * np.pi * 80 / 48000)
    powers = alpha ** np.arange(1, 1025)
    prev = last = 0.0
    for i in range(0, len(x), 1024):
        block = x[i : i + 1024]
        p = powers[: len(block)]
        filtered = p * (last + np.cumsum(np.diff(block, prepend=prev) / p) * alpha)
        y[i : i + len(block)] = filtered
        prev, last = block[-1], filtered[-1]
    frames = len(y) // 960
    quiet = np.mean(y[: frames * 960].reshape(frames, 960) ** 2, axis=1) < 1e-5
    edges = np.flatnonzero(np.diff(np.r_[False, quiet, False]))
    keep = np.ones(len(y), bool)
    for start, end in edges.reshape(-1, 2):
        if end - start > 75:
            keep[(start + 5) * 960 : (end - 5) * 960] = False
    y = y[keep]
    peak = np.max(np.abs(y), initial=0.0)
    if peak < 0.001:
        raise ValueError("Recording is silent. Check your mic.")
    return y * np.float32(10 ** (-1 / 20) / peak)
