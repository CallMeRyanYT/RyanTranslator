"""Windows audio hot-plug monitoring with 600ms event debouncing."""

from __future__ import annotations

import logging
import sys
import threading
from collections.abc import Callable
from ctypes import wintypes

from PySide6.QtCore import QAbstractNativeEventFilter

from . import _wasapi
from .manager import AudioDeviceManager, get_device_manager

WM_DEVICECHANGE = 0x0219
DBT_DEVNODES_CHANGED = 0x0007
DBT_DEVICEARRIVAL = 0x8000
DBT_DEVICEREMOVECOMPLETE = 0x8004
_DEVICECHANGE_EVENTS = {DBT_DEVNODES_CHANGED, DBT_DEVICEARRIVAL, DBT_DEVICEREMOVECOMPLETE}
DEFAULT_DEBOUNCE_SECONDS = 0.6


class Debouncer:
    """Coalesce bursts of rapid hardware events into a single callback after `delay` seconds."""

    def __init__(
        self,
        callback: Callable[[str], None],
        *,
        delay: float = DEFAULT_DEBOUNCE_SECONDS,
        timer_factory: Callable[[float, Callable[[], None]], threading.Timer] = threading.Timer,
    ):
        self._callback = callback
        self._delay = delay
        self._timer_factory = timer_factory
        self._lock = threading.Lock()
        self._timer: threading.Timer | None = None
        self._pending_source = ""
        self._closed = False

    def trigger(self, source: str = "core_audio") -> None:
        with self._lock:
            if self._closed:
                return
            # Preserve higher-specificity Core Audio trigger if mixed with WM_DEVICECHANGE in one burst.
            if self._pending_source != "core_audio" or source == "core_audio":
                self._pending_source = source
            if self._timer is not None:
                self._timer.cancel()
            timer = self._timer_factory(self._delay, self._fire)
            timer.daemon = True
            self._timer = timer
            timer.start()

    def _fire(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._timer = None
            source = self._pending_source
            self._pending_source = ""
        try:
            self._callback(source)
        except Exception:
            logging.exception("Debounced hot-plug callback failed")

    def close(self) -> None:
        with self._lock:
            self._closed = True
            if self._timer is not None:
                self._timer.cancel()
                self._timer = None
            self._pending_source = ""


class DeviceChangeFilter(QAbstractNativeEventFilter):
    """PySide6 native event filter listening for Win32 WM_DEVICECHANGE notifications."""

    def __init__(self, on_change: Callable[[int], None]):
        super().__init__()
        self._on_change = on_change

    def nativeEventFilter(self, event_type, message):
        if event_type == b"windows_generic_MSG":
            msg = wintypes.MSG.from_address(int(message))
            if msg.message == WM_DEVICECHANGE and msg.wParam in _DEVICECHANGE_EVENTS:
                self._on_change(int(msg.wParam))
        return False, 0


class AudioHotplugMonitor:
    """Monitors Windows Core Audio notifications and WM_DEVICECHANGE with 600ms debouncing."""

    def __init__(
        self,
        manager: AudioDeviceManager | None = None,
        *,
        app=None,
        debounce_seconds: float = DEFAULT_DEBOUNCE_SECONDS,
        fingerprint_fn: Callable[[], frozenset[tuple[str, str]]] | None = None,
    ):
        self._manager = manager or get_device_manager()
        self._app = app
        self._fingerprint_fn = fingerprint_fn or _wasapi.audio_endpoints_fingerprint
        self._debouncer = Debouncer(self._handle_debounced, delay=debounce_seconds)
        self._watcher: _wasapi.AudioNotificationWatcher | None = None
        self._filter: DeviceChangeFilter | None = None
        self._last_fingerprint: frozenset[tuple[str, str]] | None = None
        self._refresh_lock = threading.Lock()
        self._started = False
        self._closed = False

    def start(self) -> None:
        if self._started or self._closed:
            return
        self._started = True
        try:
            self._last_fingerprint = self._fingerprint_fn()
        except Exception:
            self._last_fingerprint = None

        if sys.platform == "win32":
            self._watcher = _wasapi.AudioNotificationWatcher(self._on_core_audio_event)
            self._watcher.start()
            if self._app is not None:
                self._filter = DeviceChangeFilter(self._on_wm_devicechange)
                self._app.installNativeEventFilter(self._filter)

    def _on_core_audio_event(self, kind: str, device_id: str) -> None:
        if not self._closed:
            self._debouncer.trigger("core_audio")

    def _on_wm_devicechange(self, event_code: int) -> None:
        if not self._closed:
            self._debouncer.trigger("wm_devicechange")

    def _handle_debounced(self, source: str) -> None:
        if self._closed:
            return
        # If Core Audio notifications are active and only a generic WM_DEVICECHANGE arrived
        # (e.g. USB mouse/keyboard), verify audio endpoints actually changed before pausing streams.
        if source == "wm_devicechange" and self._watcher and self._watcher.active:
            try:
                current = self._fingerprint_fn()
            except Exception:
                current = None
            if (
                current is not None
                and self._last_fingerprint is not None
                and current == self._last_fingerprint
            ):
                return
            if current is not None:
                self._last_fingerprint = current
        else:
            try:
                self._last_fingerprint = self._fingerprint_fn()
            except Exception:
                pass

        with self._refresh_lock:
            if self._closed:
                return
            self._manager.refresh(reason="hotplug")

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._debouncer.close()
        if self._filter is not None and self._app is not None:
            try:
                self._app.removeNativeEventFilter(self._filter)
            except Exception:
                pass
            self._filter = None
        if self._watcher is not None:
            self._watcher.close()
            self._watcher = None
