"""Stateful speech conditioning, 16 kHz mono. Never alter the user's live mic feed."""

import math

import numpy as np


class SpeechProcessor:
    def __init__(self):
        self.pole = math.exp(-2 * math.pi * 80 / 16000)
        self.reset()

    def reset(self):
        self.previous = self.filtered = 0.0
        self.gain = 1.0

    def process(self, samples):
        # A single-pole DC blocker. Retain both states across frame boundaries.
        result = np.empty_like(samples, dtype=np.float32)
        prev, y, pole = self.previous, self.filtered, self.pole
        for i, x in enumerate(samples.tolist()):
            y = pole * (y + x - prev)
            prev = x
            result[i] = y
        self.previous, self.filtered = prev, y
        rms = math.sqrt(float(np.mean(result * result)))
        # Do not amplify the noise floor. Fast attenuation and slower release
        # keep large changes in loudness from pumping across frame boundaries.
        desired = min(10.0, max(0.18, 0.105 / rms)) if rms > 0.002 else 1.0
        new = self.gain + (desired - self.gain) * (0.84 if desired < self.gain else 0.25)
        result *= np.linspace(self.gain, new, len(result), dtype=np.float32)
        self.gain = new
        return np.tanh(result)
