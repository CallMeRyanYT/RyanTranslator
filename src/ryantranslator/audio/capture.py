"""Output-only capture. Both backends deliver the same 16 kHz mono stream."""

import logging
import sys
import threading
import time
from collections.abc import Callable
from contextlib import closing
from queue import Empty, Full, Queue

import numpy as np
import psutil
import pyaudiowpatch as pa

from . import _wasapi
from .devices import DEFAULT_HOST_API, DeviceInfo, DeviceSpec, match_device
from .manager import (
    AudioDeviceManager,
    StreamController,
    close_stream_safely,
    get_device_manager,
)
from .signal import Resampler

AudioCallback = Callable[[np.ndarray], None]
StatusCallback = Callable[[str], None]
_stream_context = threading.local()


def supports_process_loopback() -> bool:
    return sys.getwindowsversion().build >= 20348


def list_processes() -> list[tuple[int, str]]:
    """Show the roots of multi-process applications such as Discord and Chrome."""
    processes = {
        p.pid: (p.info["ppid"], p.info["name"])
        for p in psutil.process_iter(["name", "ppid"])
        if p.pid > 4 and p.info["name"]
    }
    roots = [
        (pid, name)
        for pid, (parent, name) in processes.items()
        if parent not in processes or processes[parent][1].casefold() != name.casefold()
    ]
    preferred = {"discord.exe", "discordptb.exe", "discordcanary.exe", "vesktop.exe"}
    return sorted(roots, key=lambda p: (p[1].casefold() not in preferred, p[1].casefold(), p[0]))


def _devices(audio) -> list[tuple[int, str]]:
    return [
        (d["index"], d["name"])
        for d in audio.get_loopback_device_info_generator()
        if d["isLoopbackDevice"] and d["maxInputChannels"] > 0
    ]


def _device_infos(audio) -> tuple[list[DeviceInfo], dict[int, dict]]:
    raw_by_index: dict[int, dict] = {}
    infos: list[DeviceInfo] = []
    default_index = None
    try:
        default_dev = audio.get_default_wasapi_loopback()
        if default_dev:
            default_index = default_dev.get("index")
    except Exception:
        pass
    for d in audio.get_loopback_device_info_generator():
        if not d.get("isLoopbackDevice") or int(d.get("maxInputChannels", 0)) <= 0:
            continue
        idx = int(d["index"])
        host_api_name = DEFAULT_HOST_API
        host_idx = d.get("hostApi")
        if host_idx is not None and hasattr(audio, "get_host_api_info_by_index"):
            try:
                host_api_name = audio.get_host_api_info_by_index(host_idx)["name"]
            except Exception:
                pass
        raw_by_index[idx] = d
        infos.append(
            DeviceInfo(
                index=idx,
                name=str(d["name"]),
                host_api_name=host_api_name,
                direction="loopback",
                max_input_channels=int(d.get("maxInputChannels", 0) or 0),
                max_output_channels=int(d.get("maxOutputChannels", 0) or 0),
                default_sample_rate=float(d.get("defaultSampleRate", 48000.0) or 48000.0),
                is_default=(idx == default_index),
                is_loopback=True,
            )
        )
    return infos, raw_by_index


def list_devices(manager: AudioDeviceManager | None = None) -> list[tuple[int, str]]:
    mgr = manager or get_device_manager()
    return mgr.snapshot().loopback_pairs()


def _resolve(items: list[tuple[int, str]], key: int | None, name: str) -> int | None:
    """Persist names as well as ephemeral PortAudio indices and Windows PIDs."""
    lookup = dict(items)
    if key in lookup and (not name or lookup[key] == name):
        return key
    return next((index for index, label in items if label == name), None)


class _Sink:
    """When playback stops, some endpoints stop delivering buffers entirely."""

    def __init__(self, rate: int, channels: int, output: AudioCallback):
        self._converter = Resampler(rate, channels)
        self._silence = bytes(round(rate * 0.032) * channels * 2)
        self._output = output
        self._last = time.monotonic()

    def push(self, pcm: bytes) -> None:
        now = time.monotonic()
        if pcm:
            self._last = now
        elif now - self._last >= 0.032:
            # Advance both the resampler and the VAD clock so the last phrase
            # finalizes even when Discord closes its render stream.
            self._last = max(now - 0.032, self._last + 0.032)
            pcm = self._silence
        else:
            return
        samples = self._converter.convert(pcm)
        if samples.size:
            self._output(samples)


def _process(pid, name, stop, on_audio, on_status):
    if not supports_process_loopback():
        raise OSError("Windows build 20348 or newer required")
    if name:
        pid = _resolve(list_processes(), pid, name)
    if not pid:
        raise OSError("Application is not running")
    target = psutil.Process(pid)
    label = target.name()
    if name and label != name:
        raise OSError("Application changed")
    sink = _Sink(48000, 2, on_audio)
    next_check = 0
    with closing(_wasapi.process_pcm(pid, stop)) as packets:
        for packet in packets:
            now = time.monotonic()
            if now >= next_check:
                if not target.is_running():
                    raise OSError(f"{label} exited")
                if next_check == 0:
                    on_status(f"App • {label} ({pid})")
                next_check = now + 0.5
            sink.push(packet)


def _safe_render_endpoints(default_only: bool) -> frozenset[str] | None:
    try:
        return _wasapi.render_endpoints(default_only)
    except Exception:
        return None


def _system(audio, device, stop, on_audio):
    rate = int(device["defaultSampleRate"])
    channels = int(device["maxInputChannels"])
    sink = _Sink(rate, channels, on_audio)
    packets: Queue[bytes] = Queue(maxsize=16)
    pause = getattr(_stream_context, "pause", None)
    stream_ref = getattr(_stream_context, "stream_ref", None)

    def receive(data, frames, timing, flags):
        try:
            packets.put_nowait(data)
        except Full:
            pass
        return None, pa.paContinue

    # Callback mode allows shutdown even when the output device is silent.
    stream = audio.open(
        format=pa.paInt16,
        channels=channels,
        rate=rate,
        input=True,
        input_device_index=device["index"],
        frames_per_buffer=round(rate * 0.02),
        stream_callback=receive,
    )
    if stream_ref is not None:
        stream_ref[0] = stream
    failed = False
    try:
        # PortAudio may remain active after USB unplug. Watch Core Audio too.
        endpoints = _safe_render_endpoints(False)
        default = _safe_render_endpoints(True)
        next_check = time.monotonic() + 1.0
        while not stop.is_set():
            if pause is not None and pause.is_set():
                return
            try:
                packet = packets.get(timeout=0.032)
            except Empty:
                packet = b""
            sink.push(packet)
            if time.monotonic() >= next_check:
                if not stream.is_active():
                    failed = True
                    raise OSError("Audio device stopped")
                cur_endpoints = _safe_render_endpoints(False)
                cur_default = _safe_render_endpoints(True)
                if (
                    endpoints is not None
                    and cur_endpoints is not None
                    and (endpoints != cur_endpoints or default != cur_default)
                ):
                    failed = True
                    raise OSError("Audio devices changed")
                next_check = time.monotonic() + 1.0
    except Exception:
        failed = True
        raise
    finally:
        if stream_ref is not None:
            stream_ref[0] = None
        close_stream_safely(stream, abort=failed, timeout=1.0)


def _lookup_device_dict(audio, info: DeviceInfo, raw_by_index: dict[int, dict]) -> dict:
    if hasattr(audio, "get_device_info_by_index"):
        try:
            return audio.get_device_info_by_index(info.index)
        except Exception:
            pass
    if info.index in raw_by_index:
        return raw_by_index[info.index]
    raise LookupError(f"Device {info.name} unavailable")


def capture(
    device_index: int | None,
    process_id: int | None,
    stop: threading.Event,
    on_audio: AudioCallback,
    on_status: StatusCallback,
    *,
    device_name: str = "",
    host_api_name: str = DEFAULT_HOST_API,
    process_name: str = "",
    manager: AudioDeviceManager | None = None,
    poll_interval: float = 1.5,
) -> None:
    """Blocking worker entry point coordinated with AudioDeviceManager for hot-plug recovery."""
    if stop.is_set():
        return
    fallback = ""
    if process_id is not None or process_name:
        try:
            _process(process_id, process_name, stop, on_audio, on_status)
            return
        except (OSError, psutil.Error, ValueError, OverflowError) as exc:
            if stop.is_set():
                return
            logging.warning("Application loopback failed: %s", exc)
            fallback = "App unavailable • "

    mgr = manager or get_device_manager()
    preferred_name = device_name.strip()
    preferred_spec = (
        DeviceSpec(preferred_name, host_api_name, "loopback") if preferred_name else None
    )
    legacy_index = device_index if not preferred_name else None
    last_name = preferred_name

    pause_requested = threading.Event()
    paused_ack = threading.Event()
    paused_ack.set()
    resume_event = threading.Event()
    resume_event.set()
    closed = threading.Event()
    active_stream_ref: list = [None]

    def _pause(timeout: float) -> bool:
        if closed.is_set() or stop.is_set():
            return False
        resume_event.clear()
        pause_requested.set()
        if not paused_ack.wait(timeout):
            close_stream_safely(active_stream_ref[0], abort=True, timeout=0.5)
        return not closed.is_set() and not stop.is_set()

    def _resume(_snapshot) -> None:
        pause_requested.clear()
        resume_event.set()

    controller = StreamController("subtitle_loopback", "pyaudiowpatch", _pause, _resume)
    mgr.register_stream(controller)
    waiting_label = ""

    try:
        while not stop.is_set():
            if pause_requested.is_set():
                paused_ack.set()
                while not stop.is_set() and not resume_event.wait(0.05):
                    pass
                continue

            device = None
            audio = None
            wait_needed = False
            attempt_rev = mgr.revision

            try:
                with mgr.lock:
                    if stop.is_set() or pause_requested.is_set():
                        continue
                    attempt_rev = mgr.revision
                    audio = mgr.get_pyaudio()
                    infos, raw_by_index = _device_infos(audio)
                    if preferred_spec is not None:
                        matched = match_device(infos, preferred_spec, direction="loopback")
                        if matched is None:
                            wait_needed = True
                        else:
                            device = _lookup_device_dict(audio, matched, raw_by_index)
                    else:
                        pairs = [(d.index, d.name) for d in infos]
                        selected = (
                            _resolve(pairs, legacy_index, last_name)
                            if legacy_index is not None
                            else None
                        )
                        if selected is not None:
                            matched_info = next((d for d in infos if d.index == selected), None)
                            if matched_info is not None:
                                device = _lookup_device_dict(audio, matched_info, raw_by_index)
                                last_name = device["name"]
                        if device is None:
                            try:
                                device = audio.get_default_wasapi_loopback()
                            except (OSError, LookupError, ValueError):
                                if infos:
                                    device = _lookup_device_dict(audio, infos[0], raw_by_index)
                                else:
                                    wait_needed = True
            except (OSError, LookupError, ValueError) as exc:
                if stop.is_set():
                    return
                if pause_requested.is_set():
                    continue
                logging.warning("Loopback device lookup failed: %s", exc)
                wait_needed = True

            if wait_needed or device is None:
                paused_ack.set()
                label = preferred_name or "audio output device"
                if waiting_label != label:
                    waiting_label = label
                    on_status(f"Waiting for {label} to reconnect...")
                new_rev = mgr.wait_for_refresh(attempt_rev, stop, timeout=poll_interval)
                if stop.is_set():
                    return
                if pause_requested.is_set():
                    continue
                if new_rev == attempt_rev:
                    with mgr.lock:
                        try:
                            mgr.get_pyaudio(recreate=True)
                        except Exception:
                            pass
                continue

            if not device.get("isLoopbackDevice") or int(device.get("maxInputChannels", 0)) <= 0:
                paused_ack.set()
                label = preferred_name or "audio output device"
                if waiting_label != label:
                    waiting_label = label
                    on_status(f"Waiting for {label} to reconnect...")
                rev = mgr.revision
                mgr.wait_for_refresh(rev, stop, timeout=poll_interval)
                continue

            waiting_label = ""
            on_status(f"{fallback}System • {device['name']}")
            paused_ack.clear()
            _stream_context.pause = pause_requested
            _stream_context.stream_ref = active_stream_ref
            try:
                _system(audio, device, stop, on_audio)
            except (OSError, LookupError, ValueError) as exc:
                if stop.is_set():
                    return
                if pause_requested.is_set():
                    continue
                logging.warning("Loopback stream interrupted: %s", exc)
                if preferred_name:
                    waiting_label = preferred_name
                    on_status(f"Waiting for {preferred_name} to reconnect...")
                    rev = mgr.revision
                    with mgr.lock:
                        try:
                            mgr.get_pyaudio(recreate=True)
                        except Exception:
                            pass
                    # If the preferred device is already gone, wait for hot-plug or next poll.
                    with mgr.lock:
                        try:
                            infos, _ = _device_infos(mgr.get_pyaudio())
                            still_present = (
                                match_device(infos, preferred_spec, direction="loopback")
                                is not None
                            )
                        except Exception:
                            still_present = False
                    if not still_present:
                        mgr.wait_for_refresh(rev, stop, timeout=poll_interval)
                else:
                    on_status("Reconnecting to system output…")
                    with mgr.lock:
                        try:
                            mgr.get_pyaudio(recreate=True)
                        except Exception:
                            pass
                    stop.wait(0.25)
                continue
            else:
                if pause_requested.is_set():
                    continue
                return
            finally:
                _stream_context.pause = None
                _stream_context.stream_ref = None
                active_stream_ref[0] = None
                paused_ack.set()
    finally:
        closed.set()
        paused_ack.set()
        resume_event.set()
        mgr.unregister_stream("subtitle_loopback")
        mgr.release_pyaudio_if_idle()
