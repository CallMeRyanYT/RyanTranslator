"""Streaming Silero v6 with hysteresis, short pre-roll and bounded utterances."""

import math
from collections import deque
from dataclasses import dataclass
from importlib.util import find_spec
from pathlib import Path

import numpy as np

from .signal import FRAME, RATE

_FRAME_MS = FRAME * 1000 // RATE
_PARTIAL_FRAMES = round(750 / _FRAME_MS)
_MAX_FRAMES = round(5000 / _FRAME_MS)
_BREATH_MS = 4200
_MIN_SPEECH = 4  # 128 ms. A single click should never trigger inference.
_PAD = 5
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


class Segmenter:
    def __init__(self, threshold: float = 0.5, silence_ms: int = 325):
        self.threshold = threshold
        self.silence_ms = silence_ms
        self._vad = Silero()
        self._id = 0
        self._pre: deque[np.ndarray] = deque(maxlen=_PRE)
        self._active: list[np.ndarray] = []
        self._quiet = self._speech = self._elapsed = 0

    def reset(self) -> None:
        """Discard pending speech and all acoustic context, e.g. across a pause."""
        self._active.clear()
        self._pre.clear()
        self._quiet = self._speech = self._elapsed = 0
        self._vad.reset()

    def feed(self, frame: np.ndarray) -> list[Utterance]:
        probability = self._vad(frame)
        if not self._active:
            if probability < self.threshold:
                self._pre.append(frame)
                return []
            self._id += 1
            self._active.extend(self._pre)
            self._pre.clear()

        self._active.append(frame)
        self._elapsed += 1
        if probability >= max(0.01, self.threshold - 0.15):
            self._speech += 1
            self._quiet = 0
        else:
            self._quiet += 1

        # Near the hard 5s cap prefer a breath over splitting a rapid sentence mid-word.
        breath = len(self._active) * _FRAME_MS >= _BREATH_MS and self._quiet >= _PAD
        if breath or self._quiet * _FRAME_MS >= self.silence_ms or len(self._active) >= _MAX_FRAMES:
            return self.flush()
        # Avoid putting a nearly identical interim ahead of a final on slower CPUs.
        closing = (
            _MAX_FRAMES - len(self._active) <= _PAD
            or self.silence_ms - self._quiet * _FRAME_MS < _PAD * _FRAME_MS
        )
        if self._speech >= _MIN_SPEECH and self._elapsed % _PARTIAL_FRAMES == 0 and not closing:
            return [Utterance(self._id, np.concatenate(self._active), False)]
        return []

    def flush(self) -> list[Utterance]:
        """Finalize once. Preserve VAD state across the continuous speech cap."""
        result = []
        if self._speech >= _MIN_SPEECH:
            end = len(self._active) - max(0, self._quiet - _PAD)
            result.append(Utterance(self._id, np.concatenate(self._active[:end]), True))
        if self._quiet:
            self._pre.extend(self._active[-min(self._quiet, _PRE) :])
        self._active.clear()
        self._quiet = self._speech = self._elapsed = 0
        return result
