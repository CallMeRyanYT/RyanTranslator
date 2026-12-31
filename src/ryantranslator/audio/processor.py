"""Causal conditioning for 16 kHz speech. Does not touch the cable passthrough."""

import math

import numpy as np


class SpeechProcessor:
    """80 Hz high pass, +2.5 dB high shelf, soft knee and peak limiter."""

    def __init__(self, denoise=False):
        self.denoise = denoise
        self.pole = math.exp(-2 * math.pi * 80 / 16000)
        # First-order bilinear shelf with unity DC gain and a 3 kHz corner.
        k = math.tan(math.pi * 3000 / 16000)
        g = 10 ** (2.5 / 20)
        self.b0, self.b1, self.a1 = (k + g) / (1 + k), (k - g) / (1 + k), (k - 1) / (1 + k)
        self.reset()

    def reset(self):
        self.previous = self.filtered = self.shelf = 0.0
        self.gain = 1.0
        self.floor = None
        self.mask = None

    def _clean(self, x):
        # Conservative spectral subtraction with asymmetric noise tracking.
        # A floor on the gain preserves weak consonants and limits musical noise.
        spectrum = np.fft.rfft(x)
        power = np.abs(spectrum) ** 2
        if self.floor is None or self.floor.shape != power.shape:
            self.floor = power * 0.12
            self.mask = np.ones_like(power)
        self.floor += np.where(power < self.floor, 0.35, 0.015) * (power - self.floor)
        mask = np.sqrt(np.clip(1 - 1.6 * self.floor / (power + 1e-12), 0.20, 1))
        self.mask = 0.5 * self.mask + 0.5 * mask
        return np.fft.irfft(spectrum * self.mask, n=len(x)).astype(np.float32)

    def process(self, samples):
        if not len(samples):
            return np.empty(0, np.float32)
        if not np.isfinite(samples).all():
            self.reset()
            return np.zeros(len(samples), np.float32)
        out = np.empty(len(samples), np.float32)
        prev, hp, shelf = self.previous, self.filtered, self.shelf
        pole, b0, b1, a1 = self.pole, self.b0, self.b1, self.a1
        for i, x in enumerate(samples.tolist()):
            old = hp
            hp = pole * (hp + x - prev)
            prev = x
            shelf = b0 * hp + b1 * old - a1 * shelf
            out[i] = shelf
        self.previous, self.filtered, self.shelf = prev, hp, shelf
        if self.denoise:
            out = self._clean(out)
        # 5 ms control blocks. Interpolate gain instead of normalizing each frame.
        for i in range(0, len(out), 80):
            block = out[i : i + 80]
            level = 10 * math.log10(float(block @ block) / len(block) + 1e-12)
            over = level + 16
            knee = 0 if over <= -4 else over if over >= 4 else (over + 4) ** 2 / 16
            db = min(21.0, -0.72 * over - 0.18 * knee) * min(1.0, max(0.0, (level + 59) / 12))
            desired = 10 ** (db / 20)
            tau = 160 if desired < self.gain else 1920
            end = desired + (self.gain - desired) * math.exp(-len(block) / tau)
            block *= np.linspace(self.gain, end, len(block), dtype=np.float32)
            self.gain = end
        return np.tanh(out)
