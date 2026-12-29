"""Output-only capture. Both backends deliver the same 16 kHz mono stream."""

import logging
import sys
import threading
import time
from collections.abc import Callable
from contextlib import closing, contextmanager
from queue import Empty, Full, Queue

import numpy as np
import psutil
import pyaudiowpatch as pa

from . import _wasapi
from .signal import Resampler

AudioCallback = Callable[[np.ndarray], None]
StatusCallback = Callable[[str], None]
_device_lock = threading.Lock()
_active_devices: list[tuple[int, str]] | None = None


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


def list_devices() -> list[tuple[int, str]]:
    # PortAudio caches device IDs until termination. Never race a live stream's
    # initialization/termination on another thread just to enumerate devices.
    with _device_lock:
        if _active_devices is not None:
            return _active_devices.copy()
        with pa.PyAudio() as audio:
            return _devices(audio)


@contextmanager
def _portaudio():
    global _active_devices
    with _device_lock:
        audio = pa.PyAudio()
        try:
            _active_devices = _devices(audio)
        except Exception:
            audio.terminate()
            raise
    try:
        yield audio, _active_devices
    finally:
        with _device_lock:
            _active_devices = None
            audio.terminate()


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


def _system(audio, device, stop, on_audio):
    rate = int(device["defaultSampleRate"])
    channels = int(device["maxInputChannels"])
    sink = _Sink(rate, channels, on_audio)
    packets: Queue[bytes] = Queue(maxsize=16)

    def receive(data, frames, timing, flags):
        try:
            packets.put_nowait(data)
        except Full:
            pass
        return None, pa.paContinue

    # Callback mode allows shutdown even when the output device is silent.
    with closing(
        audio.open(
            format=pa.paInt16,
            channels=channels,
            rate=rate,
            input=True,
            input_device_index=device["index"],
            frames_per_buffer=round(rate * 0.02),
            stream_callback=receive,
        )
    ) as stream:
        # PortAudio may remain active after USB unplug. Watch Core Audio too.
        endpoints = _wasapi.render_endpoints(False)
        default = _wasapi.render_endpoints(True)
        next_check = time.monotonic() + 1
        while not stop.is_set():
            try:
                packet = packets.get(timeout=0.032)
            except Empty:
                packet = b""
            sink.push(packet)
            if time.monotonic() >= next_check:
                if not stream.is_active():
                    raise OSError("Audio device stopped")
                if endpoints != _wasapi.render_endpoints(False) or default != _wasapi.render_endpoints(
                    True
                ):
                    raise OSError("Audio devices changed")
                next_check = time.monotonic() + 1


def capture(
    device_index: int | None,
    process_id: int | None,
    stop: threading.Event,
    on_audio: AudioCallback,
    on_status: StatusCallback,
    *,
    device_name: str = "",
    process_name: str = "",
) -> None:
    """Blocking worker entry point. Failure of the optional app route is visible."""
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

    failures = 0
    while not stop.is_set():
        started = time.monotonic()
        try:
            with _portaudio() as (audio, devices):
                selected = _resolve(devices, device_index, device_name)
                if selected is None:
                    device = audio.get_default_wasapi_loopback()
                else:
                    device = audio.get_device_info_by_index(selected)
                    device_name = device["name"]
                if not device["isLoopbackDevice"] or device["maxInputChannels"] <= 0:
                    raise OSError("No output loopback device available")
                on_status(f"{fallback}System • {device['name']}")
                _system(audio, device, stop, on_audio)
                return
        except (OSError, LookupError, ValueError) as exc:
            if stop.is_set():
                return
            if time.monotonic() - started >= 2:
                failures = 0
            failures += 1
            if failures >= 4:
                raise RuntimeError(f"Unable to capture system output: {exc}") from exc
            if failures >= 2:
                device_index, device_name = None, ""
            on_status("Reconnecting to system output…")
            stop.wait(0.3 * failures)
