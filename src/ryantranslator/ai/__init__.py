"""Native acceleration is configured before importing ASR and translation libraries."""

from .device import detect_device, setup_cuda
from .engine import Engine, EnginePool, Result
from .stt import is_junk

__all__ = ["Engine", "EnginePool", "Result", "detect_device", "is_junk", "setup_cuda"]
