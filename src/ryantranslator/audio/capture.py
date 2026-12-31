"""Output-only capture. Both backends deliver the same 16 kHz mono stream."""

import logging
import sys
import threading
import time
from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass, field
from queue import Empty, Full, Queue

import numpy as np
import psutil
import pyaudiowpatch as pa

from . import _wasapi
from .devices import (
    DEFAULT_HOST_API,
    DeviceInfo,
    DeviceSpec,
    friendly_device_label,
    match_device,
    normalize_device_name,
)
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
PREFERRED_VOICE_APPS = ("discord.exe", "discordptb.exe", "discordcanary.exe", "vesktop.exe")


@dataclass(frozen=True)
class CaptureTarget:
    """Live subtitle capture route (System loopback or isolated Per-app loopback)."""

    mode: str = "system"
    output_device: DeviceSpec = field(
        default_factory=lambda: DeviceSpec("", DEFAULT_HOST_API, "loopback")
    )
    process_id: int | None = None
    process_name: str = ""


def supports_process_loopback() -> bool:
    return sys.getwindowsversion().build >= 20348


def _safe_audio_session_pids() -> dict[int, int]:
    try:
        return _wasapi.audio_session_pids()
    except Exception:
        return {}


def list_processes() -> list[tuple[int, str]]:
    """Show the roots of multi-process applications, prioritizing voice apps and active audio."""
    processes = {
        p.pid: (p.info["ppid"], p.info["name"])
        for p in psutil.process_iter(["name", "ppid"])
        if p.pid > 4 and p.info["name"]
    }
    roots_map: dict[int, str] = {}
    for pid, (parent, name) in processes.items():
        if parent not in processes or processes[parent][1].casefold() != name.casefold():
            roots_map[pid] = name

    # Walk each active/registered Windows audio session PID up to its same-app root PID
    # so apps actively producing audio (and the real audio-owning Discord tree) rank first.
    session_states = _safe_audio_session_pids()
    root_audio_rank: dict[int, int] = {}
    for spid, state in session_states.items():
        if spid not in processes:
            continue
        cur = spid
        app_name = processes[cur][1].casefold()
        seen: set[int] = set()
        while cur in processes and cur not in seen:
            seen.add(cur)
            parent, _ = processes[cur]
            if parent in processes and processes[parent][1].casefold() == app_name:
                cur = parent
            else:
                break
        if cur in roots_map:
            rank = 0 if state == 1 else 1  # 0 = actively playing audio, 1 = registered session
            if rank < root_audio_rank.get(cur, 2):
                root_audio_rank[cur] = rank

    preferred = set(PREFERRED_VOICE_APPS)
    roots = list(roots_map.items())
    return sorted(
        roots,
        key=lambda p: (
            p[1].casefold() not in preferred,
            root_audio_rank.get(p[0], 2),
            p[1].casefold(),
            p[0],
        ),
    )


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
    if key in lookup and (not name or lookup[key].casefold() == name.casefold()):
        return key
    target = name.casefold()
    return next((index for index, label in items if label.casefold() == target), None)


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


def _process(
    pid, name, stop, on_audio, on_status, *, reconfigure: threading.Event | None = None
):
    if not supports_process_loopback():
        raise OSError("Windows build 20348 or newer required")
    if name:
        pid = _resolve(list_processes(), pid, name)
    if not pid:
        raise OSError("Application is not running")
    target = psutil.Process(pid)
    label = target.name()
    if name and label.casefold() != name.casefold():
        raise OSError("Application changed")
    sink = _Sink(48000, 2, on_audio)
    next_check = 0
    with closing(_wasapi.process_pcm(pid, stop)) as packets:
        for packet in packets:
            if reconfigure is not None and reconfigure.is_set():
                return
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


def _safe_render_peak(device_name: str = "") -> float:
    try:
        return _wasapi.render_peak(device_name)
    except Exception:
        return 0.0


def _safe_default_render_info() -> tuple[str, float]:
    try:
        return _wasapi.default_render_info()
    except Exception:
        return "", 0.0


def _has_pcm_signal(packet: bytes) -> bool:
    if len(packet) < 2:
        return False
    samples = np.frombuffer(packet, dtype="<i2")
    return bool(samples.size and int(np.max(np.abs(samples))) > 16)


def _system(audio, device, stop, on_audio):
    rate = int(device["defaultSampleRate"])
    channels = int(device["maxInputChannels"])
    sink = _Sink(rate, channels, on_audio)
    packets: Queue[bytes] = Queue(maxsize=16)
    pause = getattr(_stream_context, "pause", None)
    stream_ref = getattr(_stream_context, "stream_ref", None)
    on_status = getattr(_stream_context, "on_status", None)
    base_status = getattr(_stream_context, "base_status", "")
    preferred_name = getattr(_stream_context, "preferred_name", "")
    reconfigure = getattr(_stream_context, "reconfigure", None)
    peak_fn = getattr(_stream_context, "peak_fn", None)
    default_info_fn = getattr(_stream_context, "default_info_fn", None)
    check_interval = float(getattr(_stream_context, "check_interval", 1.0))
    stall_seconds = float(getattr(_stream_context, "stall_seconds", 2.5))
    wrong_device_seconds = float(getattr(_stream_context, "wrong_device_seconds", 3.0))
    real_pa = isinstance(audio, pa.PyAudio)
    if peak_fn is None and real_pa:
        peak_fn = _safe_render_peak
    if default_info_fn is None and real_pa:
        default_info_fn = _safe_default_render_info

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
        # PortAudio may remain active after USB unplug or stall silently. Watch Core Audio too.
        endpoints = _safe_render_endpoints(False)
        default = _safe_render_endpoints(True)
        now = time.monotonic()
        last_signal = now
        next_check = now + check_interval
        stall_hits = 0
        wrong_hits = 0
        wrong_notified = False
        while not stop.is_set():
            if (pause is not None and pause.is_set()) or (
                reconfigure is not None and reconfigure.is_set()
            ):
                return
            try:
                packet = packets.get(timeout=0.032)
            except Empty:
                packet = b""
            now = time.monotonic()
            if packet and _has_pcm_signal(packet):
                last_signal = now
                stall_hits = 0
                wrong_hits = 0
                if wrong_notified:
                    wrong_notified = False
                    if on_status is not None and base_status:
                        on_status(base_status)
            sink.push(packet)
            if now >= next_check:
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

                silent_for = now - last_signal
                if peak_fn is not None and silent_for >= stall_seconds:
                    ep_peak = peak_fn(device["name"] if preferred_name else "")
                    if ep_peak >= 0.015:
                        stall_hits += 1
                        if stall_hits >= 2:
                            logging.warning(
                                "WASAPI loopback stalled on %s while endpoint is active (peak=%.3f); reopening",
                                device["name"],
                                ep_peak,
                            )
                            failed = True
                            raise OSError("WASAPI loopback stream stalled")
                    else:
                        stall_hits = 0

                if (
                    preferred_name
                    and default_info_fn is not None
                    and on_status is not None
                    and silent_for >= wrong_device_seconds
                ):
                    def_name, def_peak = default_info_fn()
                    if (
                        def_name
                        and def_peak >= 0.015
                        and normalize_device_name(def_name)
                        != normalize_device_name(device["name"])
                    ):
                        wrong_hits += 1
                        if wrong_hits >= 2 and not wrong_notified:
                            wrong_notified = True
                            on_status(
                                f"No audio on {friendly_device_label(device['name'])} — "
                                f"sound is playing on {friendly_device_label(def_name)}"
                            )
                    else:
                        wrong_hits = 0

                next_check = now + check_interval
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
    target_getter: Callable[[], DeviceSpec | None] | None = None,
    route_getter: Callable[[], CaptureTarget | None] | None = None,
    reconfigure: threading.Event | None = None,
    peak_fn: Callable[[str], float] | None = None,
    default_info_fn: Callable[[], tuple[str, float]] | None = None,
    check_interval: float = 1.0,
    stall_seconds: float = 2.5,
    wrong_device_seconds: float = 3.0,
) -> None:
    """Blocking worker entry point coordinated with AudioDeviceManager for hot-plug recovery."""
    if stop.is_set():
        return
    fallback = ""

    mgr = manager or get_device_manager()
    initial_route = route_getter() if route_getter is not None else None
    if initial_route is not None:
        capture_mode = "process" if initial_route.mode == "process" else "system"
        proc_id = initial_route.process_id
        proc_name = initial_route.process_name.strip()
        preferred_name = initial_route.output_device.device_name.strip()
        preferred_api = initial_route.output_device.host_api_name or DEFAULT_HOST_API
    else:
        capture_mode = "process" if (process_id is not None or process_name.strip()) else "system"
        proc_id = process_id
        proc_name = process_name.strip()
        preferred_name = device_name.strip()
        preferred_api = host_api_name or DEFAULT_HOST_API

    preferred_spec = (
        DeviceSpec(preferred_name, preferred_api, "loopback") if preferred_name else None
    )
    legacy_index = device_index if not preferred_name else None
    last_name = preferred_name
    waiting_label = ""

    def _sync_target() -> None:
        nonlocal capture_mode, proc_id, proc_name, preferred_name, preferred_spec
        nonlocal legacy_index, last_name, waiting_label, fallback
        if route_getter is not None:
            route = route_getter()
            if route is not None:
                new_mode = "process" if route.mode == "process" else "system"
                new_pid = route.process_id
                new_pname = route.process_name.strip()
                new_dev = route.output_device.device_name.strip()
                new_api = route.output_device.host_api_name or DEFAULT_HOST_API
                if (
                    new_mode != capture_mode
                    or new_pid != proc_id
                    or new_pname != proc_name
                    or new_dev != preferred_name
                    or (preferred_spec is not None and preferred_spec.host_api_name != new_api)
                ):
                    capture_mode = new_mode
                    proc_id = new_pid
                    proc_name = new_pname
                    preferred_name = new_dev
                    preferred_spec = (
                        DeviceSpec(new_dev, new_api, "loopback") if new_dev else None
                    )
                    legacy_index = None
                    last_name = new_dev
                    waiting_label = ""
                    fallback = ""
            return
        if target_getter is None:
            return
        spec = target_getter()
        new_name = spec.device_name.strip() if spec else ""
        new_api = (spec.host_api_name if spec else "") or DEFAULT_HOST_API
        if new_name != preferred_name or (
            preferred_spec is not None and preferred_spec.host_api_name != new_api
        ):
            preferred_name = new_name
            preferred_spec = DeviceSpec(new_name, new_api, "loopback") if new_name else None
            legacy_index = None
            last_name = new_name
            waiting_label = ""

    pause_lock = threading.Lock()
    pause_seq = 0
    pause_requested = threading.Event()
    paused_ack = threading.Event()
    paused_ack.set()
    resume_event = threading.Event()
    resume_event.set()
    closed = threading.Event()
    active_stream_ref: list = [None]

    def _pause(timeout: float) -> bool:
        nonlocal pause_seq
        if closed.is_set() or stop.is_set():
            return False
        with pause_lock:
            pause_seq += 1
            resume_event.clear()
            pause_requested.set()
        if not paused_ack.wait(timeout):
            close_stream_safely(active_stream_ref[0], abort=True, timeout=0.5)
        return not closed.is_set() and not stop.is_set()

    def _resume(_snapshot) -> None:
        with pause_lock:
            pause_requested.clear()
            resume_event.set()

    controller = StreamController("subtitle_loopback", "pyaudiowpatch", _pause, _resume)
    mgr.register_stream(controller)

    try:
        while not stop.is_set():
            if reconfigure is not None and reconfigure.is_set():
                reconfigure.clear()
                _sync_target()

            if capture_mode == "process":
                paused_ack.set()
                if not supports_process_loopback():
                    logging.warning("Application loopback failed: Windows build 20348 or newer required")
                    fallback = "App unavailable • "
                    capture_mode = "system"
                    continue
                if proc_id is None and not proc_name:
                    msg = "Select an application (e.g. Discord.exe) in Audio & AI"
                    if waiting_label != msg:
                        waiting_label = msg
                        on_status(msg)
                    rev = mgr.revision
                    mgr.wait_for_refresh(rev, stop, timeout=poll_interval, wake=reconfigure)
                    continue
                try:
                    if reconfigure is not None:
                        _process(proc_id, proc_name, stop, on_audio, on_status, reconfigure=reconfigure)
                    else:
                        _process(proc_id, proc_name, stop, on_audio, on_status)
                except (OSError, psutil.Error, ValueError, OverflowError) as exc:
                    if stop.is_set():
                        return
                    if reconfigure is not None and reconfigure.is_set():
                        continue
                    # Never silently fall back to system loopback (which would translate game audio)
                    # when the user explicitly chose Per-app loopback on a supported Windows build.
                    app_label = proc_name or f"PID {proc_id}"
                    logging.warning("Application loopback waiting for %s: %s", app_label, exc)
                    if waiting_label != app_label:
                        waiting_label = app_label
                        on_status(f"Waiting for {app_label}...")
                    rev = mgr.revision
                    mgr.wait_for_refresh(rev, stop, timeout=poll_interval, wake=reconfigure)
                    continue
                else:
                    if stop.is_set():
                        return
                    if reconfigure is not None and reconfigure.is_set():
                        continue
                    return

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
                new_rev = mgr.wait_for_refresh(
                    attempt_rev, stop, timeout=poll_interval, wake=reconfigure
                )
                if stop.is_set():
                    return
                if pause_requested.is_set() or (reconfigure is not None and reconfigure.is_set()):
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
                mgr.wait_for_refresh(rev, stop, timeout=poll_interval, wake=reconfigure)
                continue

            waiting_label = ""
            base_status = f"{fallback}System • {device['name']}"
            on_status(base_status)
            with pause_lock:
                iter_pause_seq = pause_seq
            paused_ack.clear()
            _stream_context.pause = pause_requested
            _stream_context.stream_ref = active_stream_ref
            _stream_context.on_status = on_status
            _stream_context.base_status = base_status
            _stream_context.preferred_name = preferred_name
            _stream_context.reconfigure = reconfigure
            _stream_context.peak_fn = peak_fn
            _stream_context.default_info_fn = default_info_fn
            _stream_context.check_interval = check_interval
            _stream_context.stall_seconds = stall_seconds
            _stream_context.wrong_device_seconds = wrong_device_seconds
            try:
                _system(audio, device, stop, on_audio)
            except (OSError, LookupError, ValueError) as exc:
                if stop.is_set():
                    return
                if (
                    pause_requested.is_set()
                    or pause_seq != iter_pause_seq
                    or (reconfigure is not None and reconfigure.is_set())
                ):
                    continue
                logging.warning("Loopback stream interrupted: %s", exc)
                if preferred_name:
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
                        waiting_label = preferred_name
                        on_status(f"Waiting for {preferred_name} to reconnect...")
                        mgr.wait_for_refresh(rev, stop, timeout=poll_interval, wake=reconfigure)
                    else:
                        on_status(f"Reconnecting to {friendly_device_label(preferred_name)}…")
                        stop.wait(0.2)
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
                if stop.is_set():
                    return
                if (
                    pause_requested.is_set()
                    or pause_seq != iter_pause_seq
                    or (reconfigure is not None and reconfigure.is_set())
                ):
                    continue
                return
            finally:
                _stream_context.pause = None
                _stream_context.stream_ref = None
                _stream_context.on_status = None
                _stream_context.base_status = ""
                _stream_context.preferred_name = ""
                _stream_context.reconfigure = None
                _stream_context.peak_fn = None
                _stream_context.default_info_fn = None
                active_stream_ref[0] = None
                paused_ack.set()
    finally:
        closed.set()
        paused_ack.set()
        resume_event.set()
        mgr.unregister_stream("subtitle_loopback")
        mgr.release_pyaudio_if_idle()
