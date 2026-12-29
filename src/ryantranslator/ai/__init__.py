"""Public API of the inference worker. Native libraries are imported lazily."""

from .device import detect_device, setup_cuda
from .engine import Engine, Result, is_junk

__all__ = ["Engine", "Result", "detect_device", "is_junk", "setup_cuda"]
