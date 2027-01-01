"""Bounded PTT audio state machine. The PortAudio callback only moves PCM."""

from __future__ import annotations

import logging
import sys
from threading import Event, Lock
from uuid import uuid4

import numpy as np

from ryantranslator.audio import _wasapi
from ryantranslator.audio.devices import (
    DEFAULT_HOST_API,
    DeviceInfo,
    DeviceSpec,
    is_cable_input,
    match_device,
)
from ryantranslator.audio.manager import (
    AudioDeviceManager,
    StreamController,
    close_stream_safely,
    get_device_manager,
)

RATE = 48000
LIMIT = RATE * 28


class DeviceDisconnectedError(ValueError):
    """Raised when a preferred microphone or virtual cable is currently unavailable."""

    def __init__(self, device_name: str, role: str, message: str):
        super().__init__(message)
        self.device_name = device_name
        self.role = role


def is_cable(name):
    return is_cable_input(name)


def devices(manager: AudioDeviceManager | None = None, *, refresh: bool = False):
    mgr = manager or get_device_manager()
    snap = mgr.refresh(reason="manual")[0] if refresh else mgr.snapshot()
    if snap.sd_error and not snap.mics and not snap.cables:
        raise OSError(snap.sd_error)
    output = snap.monitor_output.index if snap.monitor_output is not None else None
    return snap.mic_map(), snap.cable_map(), output


def choose(inputs, name, label):
    if not inputs:
        raise ValueError(f"No {label} available. Check Voice Studio.")
    if not name:
        return next(iter(inputs.values()))
    if name in inputs:
        return inputs[name]
    candidates = [
        DeviceInfo(index=index, name=title, host_api_name=DEFAULT_HOST_API)
        for title, index in inputs.items()
    ]
    matched = match_device(candidates, name)
    if matched is not None:
        return matched.index
    raise DeviceDisconnectedError(name, label, f"{label} disconnected. Select a device in Voice Studio.")


class Gate:
    """Each request owns a cancellation token. Old jobs cannot revive a cancelled utterance."""

    def __init__(self, mute_processing=True, noise_gate=-65):
        self.noise_gate = noise_gate
        self.gain = 1.0
        self.deadline = None
        self.mute_processing = mute_processing
        self.state = "idle"
        self.recorded = np.empty(LIMIT, dtype=np.float32)
        self.token = Event()
        self.size = self.pos = 0
        self.lock = Lock()
        self.voice = None
        self.level = 0.0
        self.muted = False

    def set_muted(self, muted: bool) -> None:
        with self.lock:
            self.muted = bool(muted)
            if self.muted:
                self.level = 0.0

    def mute_disconnect(self) -> None:
        """Atomically zero output and cancel in-flight audio when a device disconnects."""
        with self.lock:
            self.muted = True
            self.token.set()
            self.size = 0
            self.deadline = None
            self.state = "idle"
            self.voice = None
            self.level = 0.0

    def hold(self):
        with self.lock:
            if self.state != "idle" or self.muted:
                return None
            self.token = Event()
            self.size = 0
            self.deadline = None
            self.state = "recording"
            return self.token

    def released(self, now, tail_ms):
        if self.state != "recording":
            return None
        if self.deadline is None:
            self.deadline = now + tail_ms / 1000
        if now >= self.deadline:
            return self.release()
        return None

    def release(self):
        with self.lock:
            if self.state != "recording":
                return None
            self.state = "processing"
            return self.token, self.recorded[: self.size].copy()

    def begin_test(self):
        with self.lock:
            if self.state != "idle":
                raise RuntimeError("Finish the current utterance first.")
            self.token = Event()
            self.state = "processing"
            return self.token

    def speak(self, token, voice):
        with self.lock:
            if (
                self.muted
                or self.state != "processing"
                or token is not self.token
                or token.is_set()
                or not len(voice)
            ):
                return False
            self.voice = voice
            self.pos = 0
            self.state = "speaking"
            return True

    def cancel(self, token=None):
        with self.lock:
            if token is not None and token is not self.token:
                return
            self.token.set()
            self.size = 0
            self.deadline = None
            self.state = "idle"
            self.voice = None

    def callback(self, indata, outdata, frames, timing, status):
        outdata.fill(0)
        mic = indata[:, 0]
        if not np.isfinite(mic).all():
            self.level = 0.0
            return
        with self.lock:
            if self.muted:
                self.level = 0.0
                return
            self.level = float(np.max(np.abs(mic)))
            if self.state == "idle" or (self.state == "processing" and not self.mute_processing):
                if self.noise_gate <= -65:
                    outdata[:] = mic[:, None]
                else:
                    level = float(np.sqrt(np.mean(mic**2)))
                    desired = min(1.0, (level / 10 ** (self.noise_gate / 20)) ** 2)
                    end = (
                        desired
                        if desired > self.gain
                        else self.gain + (desired - self.gain) * min(1, frames / 4800)
                    )
                    outdata[:] = (mic * np.linspace(self.gain, end, frames, dtype=np.float32))[:, None]
                    self.gain = end
            elif self.state == "recording":
                n = min(frames, LIMIT - self.size)
                self.recorded[self.size : self.size + n] = mic[:n]
                self.size += n
            elif self.state == "speaking":
                data = self.voice[self.pos : self.pos + frames]
                outdata[: len(data)] = data[:, None]
                self.pos += len(data)
                if self.pos >= len(self.voice):
                    self.state = "idle"
                    self.voice = None


def _resolve_device_from_cfg(
    mgr: AudioDeviceManager,
    spec: DeviceSpec,
    *,
    role: str,
) -> DeviceInfo:
    snap = mgr.snapshot()
    if role == "microphone":
        if not snap.mics:
            if spec.device_name:
                raise DeviceDisconnectedError(
                    spec.device_name, role, f"Waiting for {spec.device_name} to reconnect..."
                )
            raise ValueError("No microphone available. Check Voice Studio.")
        matched = mgr.resolve_mic(spec)
        if matched is None:
            raise DeviceDisconnectedError(
                spec.device_name, role, "microphone disconnected. Select a device in Voice Studio."
            )
        return matched

    if not snap.cables:
        if spec.device_name:
            raise DeviceDisconnectedError(
                spec.device_name, role, f"Waiting for {spec.device_name} to reconnect..."
            )
        raise ValueError("No VB-Cable available. Check Voice Studio.")
    matched = mgr.resolve_cable(spec)
    if matched is None:
        raise DeviceDisconnectedError(
            spec.device_name, role, "VB-Cable disconnected. Select a device in Voice Studio."
        )
    return matched


def _use_isolated_wasapi(mgr: AudioDeviceManager) -> bool:
    """Use Windows AudioCategory_GameChat render streams on real hardware so Discord
    Screen Share (VAD\\Process_Loopback) never echoes Virtual Mic or sidetone audio."""
    return sys.platform == "win32" and mgr._sd_override is None


class _IsolatedDuplexStream:
    """Full-duplex Virtual Mic stream: WASAPI InputStream -> Gate -> GameChat WasapiRenderStream.

    By tagging the VB-Cable render stream with AudioCategory_GameChat, Windows Core Audio
    excludes it from Process_Loopback (used by Discord Screen Share and OBS app capture),
    preventing double voice while keeping 100% clean passthrough into CABLE Output.
    """

    def __init__(
        self,
        sd,
        gate: Gate,
        mic_index: int,
        cable_index: int,
        mic_name: str,
        cable_name: str,
        out_channels: int,
        *,
        render_factory=_wasapi.WasapiRenderStream,
    ):
        self._sd = sd
        self._gate = gate
        self._mic_index = mic_index
        self._cable_index = cable_index
        self._out_channels = max(1, min(2, int(out_channels)))
        self._render_factory = render_factory
        self.resolved_mic_name = mic_name
        self.resolved_cable_name = cable_name
        self.device = (mic_index, cable_index)
        self._outbuf = np.zeros((480, self._out_channels), dtype=np.float32)
        self._render = None
        self._input = None
        self._fallback = None
        self._closed = False

    def _on_mic(self, indata, frames, timing, status):
        render = self._render
        if render is None or self._closed:
            return
        buf = self._outbuf
        if buf.shape[0] != frames:
            buf = np.zeros((frames, self._out_channels), dtype=np.float32)
            self._outbuf = buf
        self._gate.callback(indata, buf, frames, timing, status)
        render.write(buf)

    @property
    def active(self) -> bool:
        if self._closed:
            return False
        if self._fallback is not None:
            return bool(self._fallback.active)
        return bool(
            self._input is not None
            and self._render is not None
            and self._input.active
            and self._render.active
        )

    def start(self) -> _IsolatedDuplexStream:
        self._closed = False
        render = None
        try:
            render = self._render_factory(
                self.resolved_cable_name,
                samplerate=RATE,
                channels=self._out_channels,
                category=_wasapi.AUDIO_CATEGORY_GAME_CHAT,
            )
            render.start()
        except Exception as exc:
            logging.warning(
                "Screenshare-isolated WASAPI render unavailable for %s (%s); using PortAudio stream",
                self.resolved_cable_name,
                exc,
            )
            if render is not None:
                try:
                    render.close()
                except Exception:
                    pass
            fb = self._sd.Stream(
                samplerate=RATE,
                blocksize=480,
                latency="low",
                device=(self._mic_index, self._cable_index),
                dtype="float32",
                channels=(1, self._out_channels),
                callback=self._gate.callback,
                extra_settings=self._sd.WasapiSettings(auto_convert=True),
            )
            fb.start()
            self._fallback = fb
            return self

        self._render = render
        try:
            inp = self._sd.InputStream(
                samplerate=RATE,
                blocksize=480,
                latency="low",
                device=self._mic_index,
                dtype="float32",
                channels=1,
                callback=self._on_mic,
                extra_settings=self._sd.WasapiSettings(auto_convert=True),
            )
            inp.start()
            self._input = inp
            return self
        except Exception:
            self.abort()
            raise

    def stop(self) -> None:
        self._closed = True
        if self._fallback is not None:
            try:
                self._fallback.stop()
            except Exception:
                pass
            return
        if self._input is not None:
            try:
                self._input.stop()
            except Exception:
                pass
        if self._render is not None:
            try:
                self._render.stop()
            except Exception:
                pass

    def abort(self) -> None:
        self._closed = True
        if self._fallback is not None:
            try:
                self._fallback.abort()
            except Exception:
                pass
            return
        if self._input is not None:
            try:
                self._input.abort()
            except Exception:
                pass
        if self._render is not None:
            try:
                self._render.abort()
            except Exception:
                pass

    def close(self) -> None:
        self._closed = True
        if self._fallback is not None:
            fb, self._fallback = self._fallback, None
            try:
                fb.stop()
            except Exception:
                pass
            try:
                fb.close()
            except Exception:
                pass
            return
        inp, self._input = self._input, None
        render, self._render = self._render, None
        if inp is not None:
            try:
                inp.stop()
            except Exception:
                pass
            try:
                inp.close()
            except Exception:
                pass
        if render is not None:
            try:
                render.close()
            except Exception:
                pass

    def __enter__(self) -> _IsolatedDuplexStream:
        return self.start()

    def __exit__(self, *args) -> None:
        self.close()


def stream(gate, cfg, *, manager: AudioDeviceManager | None = None):
    mgr = manager or get_device_manager()
    sd = mgr._sounddevice()
    with mgr.lock:
        mic_spec = getattr(
            cfg, "mic_device", DeviceSpec(getattr(cfg, "mic_name", ""), DEFAULT_HOST_API, "input")
        )
        cable_spec = getattr(
            cfg,
            "cable_device",
            DeviceSpec(getattr(cfg, "cable_name", ""), DEFAULT_HOST_API, "output"),
        )
        mic = _resolve_device_from_cfg(mgr, mic_spec, role="microphone")
        cable = _resolve_device_from_cfg(mgr, cable_spec, role="VB-Cable")
        output = sd.query_devices(cable.index)
        if not is_cable(output["name"]):
            raise ValueError("Select CABLE Input in Voice Studio.")
        out_channels = min(2, output["max_output_channels"])
        if _use_isolated_wasapi(mgr):
            return _IsolatedDuplexStream(
                sd,
                gate,
                mic.index,
                cable.index,
                mic.name,
                cable.name,
                out_channels,
            )
        handle = sd.Stream(
            samplerate=RATE,
            blocksize=480,
            latency="low",
            device=(mic.index, cable.index),
            dtype="float32",
            channels=(1, out_channels),
            callback=gate.callback,
            extra_settings=sd.WasapiSettings(auto_convert=True),
        )
        handle.resolved_mic_name = mic.name
        handle.resolved_cable_name = cable.name
        return handle


def monitor(audio, token, volume=1, *, manager: AudioDeviceManager | None = None):
    return _play(audio, token, volume, manager, None)


def cable_only(audio, token, manager, spec):
    return _play(audio, token, 1, manager, spec)


def _play(audio, token, volume, manager, cable):
    mgr = manager or get_device_manager()
    sd = mgr._sounddevice()
    stream_id = f"voice_monitor:{uuid4().hex[:8]}"
    done = Event()
    sink_ref: list = [None]

    def _pause(timeout: float) -> bool:
        token.set()
        if not done.wait(timeout):
            close_stream_safely(sink_ref[0], abort=True, timeout=0.5)
        return False

    controller = StreamController(stream_id, "sounddevice", _pause, lambda _: None)
    with mgr.lock:
        snap = mgr.snapshot()
        monitor_dev = (
            snap.monitor_output
            if cable is None
            else _resolve_device_from_cfg(mgr, cable, role="VB-Cable")
        )
        if cable is not None and not is_cable(monitor_dev.name):
            raise ValueError("Select a VB-Cable input.")
        output = monitor_dev.index if monitor_dev is not None else None
        if output is None:
            raise ValueError("Set the Windows default playback device to your headphones.")
        use_isolated = _use_isolated_wasapi(mgr)
        if use_isolated:
            mgr.register_stream(controller)

    if use_isolated:
        try:
            _wasapi.play_render_audio(
                monitor_dev.name,
                audio,
                token,
                volume=float(volume),
                samplerate=RATE,
                category=_wasapi.AUDIO_CATEGORY_GAME_CHAT,
            )
            return
        except Exception as exc:
            logging.warning(
                "Screenshare-isolated local monitor unavailable (%s); falling back to PortAudio",
                exc,
            )
        finally:
            done.set()
            mgr.unregister_stream(stream_id)
        if token.is_set():
            return
        done.clear()

    with mgr.lock:
        if cable is not None and not is_cable(sd.query_devices(output)["name"]):
            raise ValueError("VB-Cable disconnected.")
        sink = sd.OutputStream(
            device=output,
            channels=1,
            dtype="float32",
            samplerate=RATE,
            latency="low",
            extra_settings=sd.WasapiSettings(auto_convert=True),
        )
        sink_ref[0] = sink
        mgr.register_stream(controller)
        sink.start()

    samples = np.ascontiguousarray(audio, dtype=np.float32)
    gain = np.float32(volume)
    aborted = False
    try:
        for offset in range(0, len(samples), 480):
            if token.is_set():
                aborted = True
                return
            sink.write((samples[offset : offset + 480] * gain).astype(np.float32, copy=False))
    except Exception:
        aborted = True
        raise
    finally:
        close_stream_safely(sink, abort=aborted, timeout=1.0)
        sink_ref[0] = None
        done.set()
        mgr.unregister_stream(stream_id)


class RecordBuffer:
    """Thread-safe growing PCM take buffer supporting mid-take preview playback."""

    def __init__(self):
        self._lock = Lock()
        self._chunks: list[np.ndarray] = []
        self._samples = 0

    def clear(self) -> None:
        with self._lock:
            self._chunks.clear()
            self._samples = 0

    def append(self, chunk: np.ndarray) -> None:
        copy = np.ascontiguousarray(chunk, dtype=np.float32).copy()
        with self._lock:
            self._chunks.append(copy)
            self._samples += len(copy)

    @property
    def sample_count(self) -> int:
        with self._lock:
            return self._samples

    def snapshot(self) -> np.ndarray:
        with self._lock:
            if not self._chunks:
                return np.empty(0, dtype=np.float32)
            return np.concatenate(self._chunks)


def record(
    mic_name,
    progress,
    stop,
    *,
    seconds: int | None = 5,
    paused=None,
    finish=None,
    manager: AudioDeviceManager | None = None,
    buffer: RecordBuffer | None = None,
    on_level=None,
):
    from ryantranslator.ai.models import check_cancelled

    mgr = manager or get_device_manager()
    sd = mgr._sounddevice()
    stream_id = f"voice_record:{uuid4().hex[:8]}"
    done = Event()
    source_ref: list = [None]

    def _pause(timeout: float) -> bool:
        stop.set()
        if not done.wait(timeout):
            close_stream_safely(source_ref[0], abort=True, timeout=0.5)
        return False

    controller = StreamController(stream_id, "sounddevice", _pause, lambda _: None)
    with mgr.lock:
        spec = (
            mic_name
            if isinstance(mic_name, DeviceSpec)
            else DeviceSpec(mic_name or "", DEFAULT_HOST_API, "input")
        )
        mic = _resolve_device_from_cfg(mgr, spec, role="microphone")
        source = sd.InputStream(
            device=mic.index,
            channels=1,
            dtype="float32",
            samplerate=RATE,
            extra_settings=sd.WasapiSettings(auto_convert=True),
        )
        source_ref[0] = source
        mgr.register_stream(controller)
        source.start()

    buf = buffer if buffer is not None else RecordBuffer()
    buf.clear()
    progress("Recording", 0)
    max_ticks = None if seconds is None else int(seconds) * 10
    aborted = False
    try:
        i = 0
        while max_ticks is None or i < max_ticks:
            check_cancelled(stop)
            if finish and finish.is_set():
                break
            chunk = source.read(4800)[0][:, 0]
            if paused and paused.is_set():
                if on_level is not None:
                    on_level(0.0)
                continue
            buf.append(chunk)
            i += 1
            peak = float(np.max(np.abs(chunk)))
            if on_level is not None:
                on_level(min(1.0, peak * 3.5))
            if peak >= 0.99:
                progress("Clipping • lower mic gain", i)
            elif i % 10 == 0:
                progress("Recording", i)
        check_cancelled(stop)
        return buf.snapshot()
    except Exception:
        aborted = True
        raise
    finally:
        if on_level is not None:
            on_level(0.0)
        close_stream_safely(source, abort=aborted, timeout=1.0)
        source_ref[0] = None
        done.set()
        mgr.unregister_stream(stream_id)
