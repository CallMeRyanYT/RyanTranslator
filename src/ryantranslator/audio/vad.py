"""Streaming Silero v6 with hysteresis, short pre-roll and bounded utterances."""

import math
import time
from collections import deque
from dataclasses import dataclass
from importlib.util import find_spec
from pathlib import Path

import numpy as np

from .signal import FRAME, RATE

_FRAME_MS = FRAME * 1000 // RATE
_MAX_FRAMES = 6 * RATE // FRAME
_MIN_SPEECH = 4  # 128 ms. A single click should never trigger inference.
_PRE = math.ceil(350 / _FRAME_MS)


class Silero:
    """Feed the faster-whisper ONNX asset one window at a time on CPU."""

    def __init__(self):
        import onnxruntime as ort

        spec = find_spec("faster_whisper")
        if spec is None or not spec.origin:
            raise RuntimeError("Missing faster-whisper and its Silero speech detector")
        path = Path(spec.origin).parent / "assets" / "silero_vad_v6.onnx"
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        options.enable_cpu_mem_arena = False
        self._session = ort.InferenceSession(
            str(path), sess_options=options, providers=["CPUExecutionProvider"]
        )
        self._window = np.empty((1, FRAME + 64), dtype=np.float32)
        self.reset()

    def reset(self) -> None:
        self._window.fill(0)
        self._hidden = np.zeros((1, 1, 128), dtype=np.float32)
        self._cell = np.zeros_like(self._hidden)

    def __call__(self, frame: np.ndarray) -> float:
        # Silero v6 expects 64 samples of previous context and two LSTM states.
        self._window[0, :64] = self._window[0, -64:]
        self._window[0, 64:] = frame
        probability, self._hidden, self._cell = self._session.run(
            None, {"input": self._window, "h": self._hidden, "c": self._cell}
        )
        return float(probability.item())


@dataclass(frozen=True, slots=True)
class Utterance:
    id: int
    audio: np.ndarray
    final: bool
    start: float = 0.0
    end: float = 0.0
    captured: float = 0.0
    quiet_ms: int = 0


class Segmenter:
    """Retain the newest six seconds. VAD controls wake/sleep, never the decode cadence."""

    def __init__(self, threshold=0.5, silence_ms=450):
        self.native = False
        self.threshold = threshold
        self.silence_ms = silence_ms
        self._vad = Silero()
        self._id = 0
        self._pre = deque(maxlen=_PRE)
        self._active = deque(maxlen=_MAX_FRAMES)
        self.reset()

    def reset(self):
        self._active.clear()
        self._pre.clear()
        self._quiet = self._speech = self._samples = self._sent = 0
        self._vad.reset()

    def feed(self, frame):
        probability = self._vad(frame)
        self._samples += len(frame)
        if not self._active:
            if probability < self.threshold:
                self._pre.append(frame)
                return []
            self._id += 1
            self._active.extend(self._pre)
            self._pre.clear()
        self._active.append(frame)
        if probability >= max(0.01, self.threshold - 0.15):
            self._speech += 1
            self._quiet = 0
        else:
            self._quiet += 1
        if self._quiet * _FRAME_MS >= self.silence_ms:
            return self.flush()
        if self.native:
            if self._speech >= _MIN_SPEECH and self._samples - self._sent >= 5 * FRAME:
                return [self._snapshot(False)]
            return []
        if self._speech >= _MIN_SPEECH and len(self._active) * FRAME >= 0.8 * RATE:
            return [self._snapshot(False)]
        return []

    def _snapshot(self, final):
        if self.native:
            # Only send samples once. The rolling six-second window belongs to Whisper.
            n = min(len(self._active), (self._samples - self._sent) // FRAME)
            self._sent = self._samples
            audio = np.concatenate(list(self._active)[-n:]) if n else np.empty(0, np.float32)
            return Utterance(
                self._id,
                audio,
                final,
                (self._samples - len(audio)) / RATE,
                self._samples / RATE,
                time.perf_counter(),
                self._quiet * _FRAME_MS,
            )
        audio = np.concatenate(self._active)
        start = (self._samples - len(audio)) / RATE
        if len(audio) < 0.8 * RATE:
            audio = np.pad(audio, (0, round(0.8 * RATE) - len(audio)))
        return Utterance(self._id, audio, final, start, self._samples / RATE, time.perf_counter())

    def flush(self):
        result = [self._snapshot(True)] if self._speech >= _MIN_SPEECH else []
        if self._quiet:
            self._pre.extend(list(self._active)[-min(self._quiet, _PRE) :])
        self._active.clear()
        self._quiet = self._speech = 0
        return result
