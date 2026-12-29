"""Output-only WASAPI and real-time speech segmentation."""

from .capture import capture, list_devices, list_processes, supports_process_loopback
from .signal import AudioRing, meter
from .vad import Segmenter, Utterance

__all__ = [
    "AudioRing",
    "Segmenter",
    "Utterance",
    "capture",
    "list_devices",
    "list_processes",
    "meter",
    "supports_process_loopback",
]
