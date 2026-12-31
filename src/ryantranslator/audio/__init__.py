"""Output-only WASAPI, device hot-plug management, and real-time speech segmentation."""

from .capture import (
    PREFERRED_VOICE_APPS,
    CaptureTarget,
    capture,
    list_devices,
    list_processes,
    supports_process_loopback,
)
from .devices import (
    DEFAULT_HOST_API,
    DeviceDiff,
    DeviceInfo,
    DeviceSnapshot,
    DeviceSpec,
    friendly_device_label,
    is_cable_input,
    is_loopback_endpoint,
    is_virtual_playback_endpoint,
    match_device,
    normalize_device_name,
)
from .hotplug import AudioHotplugMonitor, Debouncer, DeviceChangeFilter
from .manager import (
    AudioDeviceManager,
    StreamController,
    close_stream_safely,
    get_device_manager,
    set_device_manager,
)
from .signal import AudioRing, meter
from .vad import Segmenter, Utterance

__all__ = [
    "AudioDeviceManager",
    "AudioHotplugMonitor",
    "AudioRing",
    "CaptureTarget",
    "DEFAULT_HOST_API",
    "Debouncer",
    "DeviceChangeFilter",
    "DeviceDiff",
    "DeviceInfo",
    "DeviceSnapshot",
    "DeviceSpec",
    "PREFERRED_VOICE_APPS",
    "Segmenter",
    "StreamController",
    "Utterance",
    "capture",
    "close_stream_safely",
    "friendly_device_label",
    "get_device_manager",
    "is_cable_input",
    "is_loopback_endpoint",
    "is_virtual_playback_endpoint",
    "list_devices",
    "list_processes",
    "match_device",
    "meter",
    "normalize_device_name",
    "set_device_manager",
    "supports_process_loopback",
]
