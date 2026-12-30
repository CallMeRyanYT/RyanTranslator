import ctypes as ct
import threading
from importlib import import_module
from types import SimpleNamespace

import numpy as np
import pytest

from ryantranslator.audio import AudioRing, Segmenter, _wasapi, capture, meter, vad
from ryantranslator.audio.signal import FRAME, Resampler

backend = import_module("ryantranslator.audio.capture")


def test_ring_wrap_loss_and_pause():
    ring = AudioRing(seconds=0.064)  # two windows
    samples = np.arange(1800, dtype=np.float32)
    ring.write(samples[:400])
    assert ring.read(0) is None
    ring.write(samples[400:800])
    np.testing.assert_array_equal(ring.read(0), samples[:FRAME])
    ring.write(samples[800:])
    np.testing.assert_array_equal(ring.read(0), samples[-2 * FRAME : -FRAME])
    np.testing.assert_array_equal(ring.read(0), samples[-FRAME:])
    ring.write(samples)
    ring.clear()
    assert ring.read(0) is None


@pytest.mark.parametrize("rate", [44100, 48000, 96000])
def test_streaming_resampler_preserves_rate_and_downmix(rate):
    resample = Resampler(rate, 2)
    stereo = np.zeros((rate // 50, 2), dtype="<i2")
    stereo[:, 0] = 16384
    result = np.concatenate([resample.convert(stereo.tobytes()) for _ in range(50)])
    assert 14500 < len(result) <= 16000  # pending filter delay
    assert result.dtype == np.float32 and result.ndim == 1
    np.testing.assert_allclose(result[500:], 0.25, atol=1e-4)
    assert meter(np.zeros(10, np.float32)) == 0
    assert 0.7 < meter(result) < 1


def test_real_silero_asset_suppresses_silence_and_clicks():
    detector = Segmenter()
    for i in range(60):
        frame = np.zeros(FRAME, np.float32)
        if i % 10 == 0:
            frame[32] = 0.5
        assert not detector.feed(frame)
    assert not detector.flush()
    detector.reset()


class _Scores:
    """Treat the first sample as the VAD probability for deterministic timelines."""

    def __call__(self, frame):
        return frame[0]

    def reset(self):
        pass


def _feed(detector, score, frames):
    frame = np.full(FRAME, score, dtype=np.float32)
    return [item for _ in range(frames) for item in detector.feed(frame)]


def test_partial_timing_padding_and_finalization(monkeypatch):
    monkeypatch.setattr(vad, "Silero", _Scores)
    detector = Segmenter(silence_ms=450)
    assert not _feed(detector, 0, 30)
    first, second = _feed(detector, 1, 47)
    assert first.id == second.id and not first.final and not second.final
    assert first.audio.size == (11 + 23) * FRAME
    assert second.audio.size == (11 + 46) * FRAME
    assert not _feed(detector, 0, 14)
    (final,) = _feed(detector, 0, 1)
    assert final.id == first.id and final.final
    assert final.audio.size == (11 + 47 + 5) * FRAME
    assert not detector.flush()


def test_speech_cap_and_pause_cannot_leak_old_context(monkeypatch):
    monkeypatch.setattr(vad, "Silero", _Scores)
    detector = Segmenter()
    items = _feed(detector, 1, 180)
    finals = [item for item in items if item.final]
    assert len(finals) == 1
    assert 4.5 <= len(finals[0].audio) / 16000 <= 5.5
    assert items[-1].id > finals[0].id
    detector.reset()
    assert not detector.flush()
    assert not _feed(detector, 0.9, 1)
    assert not _feed(detector, 0, 16)


def test_windows_abi_and_late_com_callback_lifetime():
    assert ct.sizeof(_wasapi._WaveFormat) == 18
    assert ct.sizeof(_wasapi._ActivationParams) == 12
    assert ct.sizeof(_wasapi._BlobVariant) == 24
    assert _wasapi._BlobVariant.data.offset == 16
    handler = _wasapi._Completion()
    addr = ct.addressof(handler)
    assert _wasapi._add_ref(addr) == 2
    assert _wasapi._drop_ref(addr) == 1
    del handler
    assert _wasapi._completed(addr, None) == 0
    assert _wasapi._handlers[addr].ready.is_set()
    assert _wasapi._drop_ref(addr) == 0
    assert addr not in _wasapi._handlers


def test_matching_names_protects_against_pid_and_device_reuse():
    apps = [(8, "Game.exe"), (34, "Discord.exe")]
    assert backend._resolve(apps, 8, "Discord.exe") == 34
    assert backend._resolve(apps, 8, "missing.exe") is None


def test_only_loopbacks_and_fallback_to_system(monkeypatch):
    microphone = {"isLoopbackDevice": False, "index": 4, "name": "Mic", "maxInputChannels": 1}
    speakers = {"isLoopbackDevice": True, "index": 7, "name": "Speakers", "maxInputChannels": 2}
    devices = SimpleNamespace(
        get_loopback_device_info_generator=lambda: [microphone, speakers],
        get_default_wasapi_loopback=lambda: speakers,
        terminate=lambda: None,
    )
    assert backend._devices(devices) == [(7, "Speakers")]
    monkeypatch.setattr(backend, "supports_process_loopback", lambda: False)
    monkeypatch.setattr(backend.pa, "PyAudio", lambda: devices)
    selected = []
    monkeypatch.setattr(backend, "_system", lambda audio, dev, *args: selected.append(dev))
    statuses = []
    capture(4, 23, threading.Event(), lambda chunk: None, statuses.append)
    assert selected == [speakers]
    assert "App unavailable" in statuses[-1] and "Speakers" in statuses[-1]


def test_hot_unplug_reopens_the_new_default(monkeypatch):
    headset = {"isLoopbackDevice": True, "index": 7, "name": "Headset", "maxInputChannels": 2}
    speakers = dict(headset, name="Speakers")
    selected = []
    devices = SimpleNamespace(
        get_loopback_device_info_generator=lambda: [speakers if selected else headset],
        get_default_wasapi_loopback=lambda: speakers,
        get_device_info_by_index=lambda index: headset,
        terminate=lambda: None,
    )
    monkeypatch.setattr(backend.pa, "PyAudio", lambda: devices)

    def run(audio, device, stop, on_audio):
        selected.append(device)
        if device == headset:
            raise OSError("Audio device removed")
        stop.set()

    monkeypatch.setattr(backend, "_system", run)
    stop = threading.Event()
    monkeypatch.setattr(stop, "wait", lambda seconds: False)
    statuses = []
    capture(7, None, stop, lambda chunk: None, statuses.append)
    assert selected == [headset, speakers]
    assert "Reconnecting" in statuses[1]


def test_silent_endpoint_advances_vad_clock(monkeypatch):
    chunks = []
    # No renderer is active, so the native callback never provides PCM data.
    clock = iter(n * 0.033 for n in range(33))
    monkeypatch.setattr(backend, "time", SimpleNamespace(monotonic=lambda: next(clock)))
    sink = backend._Sink(48000, 2, chunks.append)
    for _ in range(32):
        sink.push(b"")
    assert 15000 < sum(map(len, chunks)) <= 16384
    assert all(not np.any(chunk) for chunk in chunks)
