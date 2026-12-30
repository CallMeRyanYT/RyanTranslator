"""Centralized, thread-safe audio device manager coordinating both PortAudio backends."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from .devices import (
    DEFAULT_HOST_API,
    DeviceDiff,
    DeviceInfo,
    DeviceSnapshot,
    DeviceSpec,
    compute_diff,
    is_cable_input,
    is_loopback_endpoint,
    is_virtual_playback_endpoint,
    match_device,
)

RefreshListener = Callable[[DeviceSnapshot, DeviceDiff, str], None]


@dataclass
class StreamController:
    """Coordination handle for an active audio stream worker."""

    stream_id: str
    backend: str
    pause: Callable[[float], bool]
    resume: Callable[[DeviceSnapshot], None]


def close_stream_safely(
    stream: Any,
    *,
    abort: bool = False,
    timeout: float = 1.0,
    context_manager: Any = None,
) -> bool:
    """Close a sounddevice or pyaudiowpatch stream without ever deadlocking the caller."""
    if stream is None and context_manager is None:
        return True

    def _teardown() -> None:
        if context_manager is not None and context_manager is not stream:
            try:
                if abort and stream is not None and hasattr(stream, "abort"):
                    stream.abort()
            except Exception:
                pass
            try:
                context_manager.__exit__(None, None, None)
            except Exception:
                pass
            return

        if stream is None:
            return
        try:
            if abort and hasattr(stream, "abort"):
                stream.abort()
            elif hasattr(stream, "stop"):
                stream.stop()
            elif hasattr(stream, "stop_stream"):
                stream.stop_stream()
        except Exception:
            if hasattr(stream, "abort"):
                try:
                    stream.abort()
                except Exception:
                    pass
        try:
            if hasattr(stream, "close"):
                stream.close()
        except Exception:
            pass

    worker = threading.Thread(target=_teardown, name="audio-stream-close", daemon=True)
    worker.start()
    worker.join(timeout)
    if worker.is_alive():
        logging.warning("Timed out closing audio stream after %.2fs; continuing teardown", timeout)
        if not abort and stream is not None and hasattr(stream, "abort"):
            fallback = threading.Thread(target=_safe_abort, args=(stream,), daemon=True)
            fallback.start()
            fallback.join(0.25)
        return False
    return True


def _safe_abort(stream: Any) -> None:
    try:
        stream.abort()
    except Exception:
        pass
    try:
        if hasattr(stream, "close"):
            stream.close()
    except Exception:
        pass


def _terminate_pa_safely(instance: Any, timeout: float = 1.5) -> None:
    if instance is None:
        return

    def _close() -> None:
        try:
            instance.terminate()
        except Exception:
            logging.warning("PyAudio terminate failed", exc_info=True)

    worker = threading.Thread(target=_close, name="pa-terminate", daemon=True)
    worker.start()
    worker.join(timeout)
    if worker.is_alive():
        logging.warning("Timed out waiting for PyAudio.terminate() after %.2fs", timeout)


class AudioDeviceManager:
    """Thread-safe coordinator for PortAudio re-initialization and stream pause/resume.

    Uses a re-entrant lock (`_lock`) to serialize backend re-initialization and stream
    open operations across both the Subtitle Loopback (`pyaudiowpatch`) and Voice Mic
    (`sounddevice`) worker threads. Stream registration uses a leaf lock (`_registry_lock`)
    so unregistering a stopping stream never deadlocks against an in-progress refresh.
    """

    def __init__(
        self,
        *,
        reinit_delay: float = 0.1,
        pause_timeout: float = 1.5,
        sd_module: Any = None,
        pa_module: Any = None,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self._lock = threading.RLock()
        self._registry_lock = threading.RLock()
        self._revision_cv = threading.Condition(self._registry_lock)
        self._controllers: dict[str, StreamController] = {}
        self._listeners: list[RefreshListener] = []
        self._reinit_delay = reinit_delay
        self._pause_timeout = pause_timeout
        self._sd_override = sd_module
        self._pa_override = pa_module
        self._sleep = sleep
        self._pa: Any = None
        self._pa_factory: Any = None
        self._snapshot: DeviceSnapshot | None = None
        self._revision = 0

    @property
    def lock(self) -> threading.RLock:
        return self._lock

    @property
    def revision(self) -> int:
        with self._registry_lock:
            return self._revision

    def _sounddevice(self) -> Any:
        if self._sd_override is not None:
            return self._sd_override
        import sounddevice as sd

        return sd

    def _pyaudiowpatch(self) -> Any:
        if self._pa_override is not None:
            return self._pa_override
        import pyaudiowpatch as pa

        return pa

    def register_stream(self, controller: StreamController) -> None:
        with self._registry_lock:
            self._controllers[controller.stream_id] = controller

    def unregister_stream(self, stream_id: str) -> None:
        with self._registry_lock:
            self._controllers.pop(stream_id, None)

    def add_listener(self, listener: RefreshListener) -> None:
        with self._registry_lock:
            if listener not in self._listeners:
                self._listeners.append(listener)

    def remove_listener(self, listener: RefreshListener) -> None:
        with self._registry_lock:
            if listener in self._listeners:
                self._listeners.remove(listener)

    def notify_device_change(self) -> None:
        """Wake any worker waiting for a device refresh without altering revision."""
        with self._revision_cv:
            self._revision_cv.notify_all()

    def wait_for_refresh(
        self,
        after_revision: int,
        stop: threading.Event,
        timeout: float | None = None,
        *,
        wake: threading.Event | None = None,
    ) -> int:
        """Block until a newer snapshot revision arrives, `stop`/`wake` is set, or `timeout` elapses."""
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._revision_cv:
            while (
                self._revision <= after_revision
                and not stop.is_set()
                and (wake is None or not wake.is_set())
            ):
                remaining = 0.1
                if deadline is not None:
                    left = deadline - time.monotonic()
                    if left <= 0:
                        break
                    remaining = min(remaining, left)
                self._revision_cv.wait(remaining)
            return self._revision

    def get_pyaudio(self, *, recreate: bool = False) -> Any:
        """Return the managed PyAudio instance, creating a fresh one when needed."""
        with self._lock:
            pa = self._pyaudiowpatch()
            factory = pa.PyAudio
            if recreate or self._pa is None or self._pa_factory is not factory:
                if self._pa is not None:
                    _terminate_pa_safely(self._pa)
                    self._pa = None
                self._pa = factory()
                self._pa_factory = factory
            return self._pa

    def release_pyaudio_if_idle(self) -> None:
        """Terminate cached PyAudio instance when no loopback stream is registered."""
        with self._lock:
            with self._registry_lock:
                has_pa_stream = any(
                    c.backend == "pyaudiowpatch" for c in self._controllers.values()
                )
            if not has_pa_stream and self._pa is not None:
                _terminate_pa_safely(self._pa)
                self._pa = None
                self._pa_factory = None

    def snapshot(self, *, ensure: bool = True) -> DeviceSnapshot:
        """Return the latest snapshot, enumerating once if none exists yet."""
        with self._lock:
            if self._snapshot is not None or not ensure:
                return self._snapshot or DeviceSnapshot()
            return self._enumerate(bump_revision=True)

    def _reinitialize_backends(self) -> tuple[str, str]:
        """Perform a true PortAudio re-initialization for both sounddevice and pyaudiowpatch."""
        sd_error = ""
        pa_error = ""

        # 1. Terminate active PyAudio instance (pyaudiowpatch)
        if self._pa is not None:
            _terminate_pa_safely(self._pa)
            self._pa = None
            self._pa_factory = None

        # 2. Terminate sounddevice PortAudio
        sd = None
        sd_terminated = False
        try:
            sd = self._sounddevice()
            if hasattr(sd, "_terminate"):
                sd._terminate()
                sd_terminated = True
        except Exception as exc:
            logging.warning("sounddevice._terminate() failed: %s", exc)
            sd_error = str(exc)

        # 3. Allow Windows/PortAudio teardown to settle (~100ms)
        if self._reinit_delay > 0:
            self._sleep(self._reinit_delay)

        # 4. Re-initialize sounddevice PortAudio (keep Pa_Initialize refcount balanced)
        if sd is not None and (sd_terminated or getattr(sd, "_initialized", 1) <= 0):
            try:
                sd._initialize()
            except Exception as exc:
                logging.warning("sounddevice._initialize() failed: %s", exc)
                sd_error = str(exc)

        # 5. Create fresh pyaudiowpatch.PyAudio() instance
        try:
            pa = self._pyaudiowpatch()
            self._pa = pa.PyAudio()
            self._pa_factory = pa.PyAudio
        except Exception as exc:
            logging.warning("Fresh pyaudiowpatch.PyAudio() failed: %s", exc)
            pa_error = str(exc)
            self._pa = None
            self._pa_factory = None

        return sd_error, pa_error

    def _enumerate_sounddevice(
        self,
    ) -> tuple[tuple[DeviceInfo, ...], tuple[DeviceInfo, ...], DeviceInfo | None, str, str]:
        """Enumerate physical mics, virtual cables, and default monitor output via sounddevice."""
        try:
            sd = self._sounddevice()
            hostapis = sd.query_hostapis()
            host = next((h for h in hostapis if h["name"] == DEFAULT_HOST_API), None)
            if not host:
                return (), (), None, "", "Windows WASAPI is unavailable."
            entries = sd.query_devices()
            host_name = host["name"]
            default_in = host.get("default_input_device", -1)
            default_out = host.get("default_output_device", -1)

            mics: list[DeviceInfo] = []
            cables: list[DeviceInfo] = []
            seen_mics: set[str] = set()
            seen_cables: set[str] = set()

            for idx in host["devices"]:
                info = entries[idx]
                name = info["name"]
                max_in = int(info.get("max_input_channels", 0) or 0)
                max_out = int(info.get("max_output_channels", 0) or 0)
                rate = float(info.get("default_samplerate", 48000.0) or 48000.0)

                if max_in > 0 and not is_loopback_endpoint(name, info):
                    if name not in seen_mics:
                        seen_mics.add(name)
                        mics.append(
                            DeviceInfo(
                                index=idx,
                                name=name,
                                host_api_name=host_name,
                                direction="input",
                                max_input_channels=max_in,
                                max_output_channels=max_out,
                                default_sample_rate=rate,
                                is_default=(idx == default_in),
                                is_loopback=False,
                            )
                        )

                if max_out > 0 and is_cable_input(name):
                    if name not in seen_cables:
                        seen_cables.add(name)
                        cables.append(
                            DeviceInfo(
                                index=idx,
                                name=name,
                                host_api_name=host_name,
                                direction="output",
                                max_input_channels=max_in,
                                max_output_channels=max_out,
                                default_sample_rate=rate,
                                is_default=(idx == default_out),
                                is_loopback=False,
                            )
                        )

            mics.sort(key=lambda d: (not d.is_default, d.index))
            default_mic_name = next((d.name for d in mics if d.is_default), "")

            monitor_output: DeviceInfo | None = None
            if default_out >= 0 and default_out < len(entries):
                out_info = entries[default_out]
                out_name = out_info["name"]
                if "cable" not in out_name.casefold():
                    monitor_output = DeviceInfo(
                        index=default_out,
                        name=out_name,
                        host_api_name=host_name,
                        direction="output",
                        max_input_channels=int(out_info.get("max_input_channels", 0) or 0),
                        max_output_channels=int(out_info.get("max_output_channels", 0) or 0),
                        default_sample_rate=float(out_info.get("default_samplerate", 48000.0) or 48000.0),
                        is_default=True,
                        is_loopback=False,
                    )

            return tuple(mics), tuple(cables), monitor_output, default_mic_name, ""
        except Exception as exc:
            logging.warning("sounddevice enumeration failed: %s", exc)
            return (), (), None, "", str(exc) or type(exc).__name__

    def _enumerate_pyaudiowpatch(self) -> tuple[tuple[DeviceInfo, ...], str, str]:
        """Enumerate WASAPI output loopback devices via the managed PyAudio instance."""
        try:
            audio = self.get_pyaudio()
            default_index = None
            default_name = ""
            try:
                default_dev = audio.get_default_wasapi_loopback()
                if default_dev:
                    default_index = default_dev.get("index")
                    default_name = default_dev.get("name", "")
            except Exception:
                pass

            loopbacks: list[DeviceInfo] = []
            for d in audio.get_loopback_device_info_generator():
                if not d.get("isLoopbackDevice") or int(d.get("maxInputChannels", 0)) <= 0:
                    continue
                host_api_name = DEFAULT_HOST_API
                host_idx = d.get("hostApi")
                if host_idx is not None and hasattr(audio, "get_host_api_info_by_index"):
                    try:
                        host_api_name = audio.get_host_api_info_by_index(host_idx)["name"]
                    except Exception:
                        pass
                idx = int(d["index"])
                name = str(d["name"])
                loopbacks.append(
                    DeviceInfo(
                        index=idx,
                        name=name,
                        host_api_name=host_api_name,
                        direction="loopback",
                        max_input_channels=int(d.get("maxInputChannels", 0) or 0),
                        max_output_channels=int(d.get("maxOutputChannels", 0) or 0),
                        default_sample_rate=float(d.get("defaultSampleRate", 48000.0) or 48000.0),
                        is_default=(idx == default_index),
                        is_loopback=True,
                    )
                )
            loopbacks.sort(
                key=lambda d: (not d.is_default, is_virtual_playback_endpoint(d.name), d.index)
            )
            return tuple(loopbacks), default_name, ""
        except Exception as exc:
            logging.warning("pyaudiowpatch enumeration failed: %s", exc)
            return (), "", str(exc) or type(exc).__name__

    def _enumerate(
        self,
        *,
        bump_revision: bool = True,
        prior_sd_error: str = "",
        prior_pa_error: str = "",
    ) -> DeviceSnapshot:
        mics, cables, monitor_output, default_mic, sd_err = self._enumerate_sounddevice()
        loopbacks, default_loopback, pa_err = self._enumerate_pyaudiowpatch()
        with self._revision_cv:
            if bump_revision:
                self._revision += 1
            revision = self._revision
            snap = DeviceSnapshot(
                mics=mics,
                cables=cables,
                loopbacks=loopbacks,
                monitor_output=monitor_output,
                default_mic_name=default_mic,
                default_loopback_name=default_loopback,
                revision=revision,
                sd_error=sd_err or prior_sd_error,
                pa_error=pa_err or prior_pa_error,
            )
            self._snapshot = snap
            if bump_revision:
                self._revision_cv.notify_all()
        return snap

    def refresh(
        self, reason: str = "manual", *, exclude_stream_id: str | None = None
    ) -> tuple[DeviceSnapshot, DeviceDiff]:
        """Pause active streams, re-initialize both PortAudio backends, re-enumerate, and resume."""
        with self._lock:
            previous = self._snapshot
            with self._registry_lock:
                controllers = [
                    ctrl
                    for ctrl in self._controllers.values()
                    if ctrl.stream_id != exclude_stream_id
                ]

            paused: list[StreamController] = []
            for ctrl in controllers:
                try:
                    if ctrl.pause(self._pause_timeout):
                        paused.append(ctrl)
                except Exception:
                    logging.warning("Failed to pause stream %s during refresh", ctrl.stream_id, exc_info=True)

            try:
                sd_err, pa_err = self._reinitialize_backends()
                current = self._enumerate(
                    bump_revision=True,
                    prior_sd_error=sd_err,
                    prior_pa_error=pa_err,
                )
            finally:
                snap = self._snapshot or DeviceSnapshot(revision=self._revision)
                for ctrl in paused:
                    try:
                        ctrl.resume(snap)
                    except Exception:
                        logging.warning(
                            "Failed to resume stream %s after refresh", ctrl.stream_id, exc_info=True
                        )

            diff = compute_diff(previous, current)
            with self._registry_lock:
                listeners = list(self._listeners)

        for listener in listeners:
            try:
                listener(current, diff, reason)
            except Exception:
                logging.warning("Audio device refresh listener raised", exc_info=True)

        return current, diff

    def resolve_mic(self, target: DeviceSpec | str | None) -> DeviceInfo | None:
        snap = self.snapshot()
        if not snap.mics:
            return None
        name = target.device_name if isinstance(target, DeviceSpec) else (target or "")
        if not name.strip():
            return snap.mics[0]
        return match_device(snap.mics, target, direction="input")

    def resolve_cable(self, target: DeviceSpec | str | None) -> DeviceInfo | None:
        snap = self.snapshot()
        if not snap.cables:
            return None
        name = target.device_name if isinstance(target, DeviceSpec) else (target or "")
        if not name.strip():
            return snap.cables[0]
        return match_device(snap.cables, target, direction="output")

    def resolve_loopback(self, target: DeviceSpec | str | None) -> DeviceInfo | None:
        snap = self.snapshot()
        if not snap.loopbacks:
            return None
        name = target.device_name if isinstance(target, DeviceSpec) else (target or "")
        if not name.strip():
            return next((d for d in snap.loopbacks if d.is_default), snap.loopbacks[0])
        return match_device(snap.loopbacks, target, direction="loopback")

    def close(self) -> None:
        with self._lock:
            with self._registry_lock:
                controllers = list(self._controllers.values())
                self._controllers.clear()
                self._listeners.clear()
                self._revision_cv.notify_all()
            for ctrl in controllers:
                try:
                    ctrl.pause(self._pause_timeout)
                except Exception:
                    pass
            if self._pa is not None:
                _terminate_pa_safely(self._pa)
                self._pa = None
                self._pa_factory = None


_manager_lock = threading.Lock()
_default_manager: AudioDeviceManager | None = None


def get_device_manager() -> AudioDeviceManager:
    global _default_manager
    with _manager_lock:
        if _default_manager is None:
            _default_manager = AudioDeviceManager()
        return _default_manager


def set_device_manager(manager: AudioDeviceManager | None) -> None:
    global _default_manager
    with _manager_lock:
        _default_manager = manager
