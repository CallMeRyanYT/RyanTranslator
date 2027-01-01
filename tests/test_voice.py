from threading import Event

import numpy as np
import pytest

from ryantranslator.voice_mic import router, tts


def block(gate, value=0.15, n=480):
    mic = np.full((n, 1), value, np.float32)
    output = np.full((n, 2), np.nan, np.float32)
    gate.callback(mic, output, n, None, None)
    np.testing.assert_array_equal(output[:, 0], output[:, 1])
    return output[:, 0]


@pytest.mark.parametrize("mute", [False, True])
def test_hold_mutes_release_processes_and_resumes(mute):
    gate = router.Gate(mute)
    assert gate.state == "idle" and np.allclose(block(gate), 0.15)
    token = gate.hold()
    assert gate.state == "recording" and not block(gate).any()
    assert not block(gate, 0.25).any()
    job, audio = gate.release()
    assert token is job and gate.state == "processing"
    assert len(audio) == 960 and np.allclose(audio[480:], 0.25)
    assert np.allclose(block(gate), 0 if mute else 0.15)
    assert gate.speak(token, np.full(481, 0.9, np.float32))
    assert np.allclose(block(gate), 0.9) and gate.state == "speaking"
    tail = block(gate)
    assert tail[0] == pytest.approx(0.9) and not tail[1:].any()
    assert gate.state == "idle" and np.allclose(block(gate), 0.15)


@pytest.mark.parametrize("phase", ["recording", "processing", "speaking"])
def test_instant_cancel_and_late_synthesis(phase):
    gate = router.Gate()
    token = gate.hold()
    block(gate)
    if phase != "recording":
        gate.release()
    if phase == "speaking":
        gate.speak(token, np.ones(5000))
        assert block(gate).min() == 1
    gate.cancel()
    assert token.is_set() and np.allclose(block(gate), 0.15)
    other = gate.begin_test()
    assert not gate.speak(token, np.ones(2000))
    gate.cancel(token)
    assert not other.is_set() and not block(gate).any()
    assert gate.speak(other, np.full(960, -0.5))
    assert np.allclose(block(gate), -0.5)


def test_missing_cable_never_uses_default_speakers():
    assert router.is_cable("CABLE Input (VB-Audio Virtual Cable)")
    assert not router.is_cable("Speakers (Realtek Audio)")
    assert not router.is_cable("CABLE Output (VB-Audio Virtual Cable)")
    with pytest.raises(ValueError):
        router.choose({}, "", "VB-Cable")
    with pytest.raises(ValueError):
        router.choose({"Some other device": 1}, "Missing mic", "mic")


def test_voice_fades_gain_resample_and_limiter():
    x = np.sin(np.arange(24000, dtype=np.float32) * 0.05)
    y = tts.shape(x, 24000, 0.07)
    assert y.dtype == np.float32
    assert len(y) == 48000 and y[0] == y[-1] == 0 and np.max(np.abs(y)) < 1
    assert np.sqrt(np.mean(y[500:-500] ** 2)) == pytest.approx(0.07, abs=0.002)


@pytest.mark.parametrize("command", ["esc", "del", "press", "press_del"])
def test_hold_and_cancel_using_simulated_keyboard_and_stream(monkeypatch, command):
    import time
    from contextlib import nullcontext
    from types import SimpleNamespace

    from PySide6.QtCore import Qt

    from ryantranslator.config import Config
    from ryantranslator.voice_mic import service

    v = service.VoiceService(None)
    held = set()
    statuses = []
    v.status.connect(statuses.append, Qt.ConnectionType.DirectConnection)
    monkeypatch.setattr(service, "key_down", lambda key: key in held)
    monkeypatch.setattr(router, "stream", lambda *_: nullcontext(SimpleNamespace(active=True)))
    monkeypatch.setattr(v, "_warm", lambda *_: None)
    monkeypatch.setattr(service, "_monitor", lambda *_: None)
    monkeypatch.setattr(v, "translate", lambda *_: (np.full(48000, 0.5, np.float32), "Привет", "Hello"))

    def wait(state):
        deadline = time.monotonic() + 2
        while v.gate.state != state:
            assert time.monotonic() < deadline
            time.sleep(0.004)

    v.start(Config(ptt_key="Mouse 4"))
    try:
        held.add(5)
        wait("recording")
        assert not block(v.gate).any()
        held.clear()
        wait("speaking")
        assert np.allclose(block(v.gate), 0.5)
        if command == "esc":
            held.add(service.VK_ESCAPE)
        elif command == "del":
            held.add(service.VK_DELETE)
        elif command == "press":
            held.add(5)
        else:
            held.add(5)
            time.sleep(0.02)
            held.add(service.VK_DELETE)
        wait("idle")
        time.sleep(0.03)
        # Holding PTT after cancel must never restart recording until released.
        assert v.gate.state == "idle"
        assert np.allclose(block(v.gate), 0.15)
        assert statuses[-1] == "Cancelled • mic passthrough restored"
    finally:
        v.disable()
        v.thread.join(2)
    assert not v.thread.is_alive()


def test_del_cancels_while_holding_ptt_and_during_processing(monkeypatch):
    import time
    from contextlib import nullcontext
    from types import SimpleNamespace

    from ryantranslator.config import Config
    from ryantranslator.voice_mic import service

    v = service.VoiceService(None)
    held = set()
    translate_calls = []
    processing_entered = Event()
    processing_release = Event()

    def fake_translate(cfg, token, audio, text):
        translate_calls.append(token)
        processing_entered.set()
        processing_release.wait(2)
        if token.is_set():
            raise InterruptedError
        return np.full(48000, 0.5, np.float32), "Привет", "Hello"

    monkeypatch.setattr(service, "key_down", lambda key: key in held)
    monkeypatch.setattr(router, "stream", lambda *_: nullcontext(SimpleNamespace(active=True)))
    monkeypatch.setattr(v, "_warm", lambda *_: None)
    monkeypatch.setattr(service, "_monitor", lambda *_: None)
    monkeypatch.setattr(v, "translate", fake_translate)

    def wait(state):
        deadline = time.monotonic() + 2
        while v.gate.state != state:
            assert time.monotonic() < deadline
            time.sleep(0.004)

    v.start(Config(ptt_key="F1", tail_ms=20))
    try:
        # 1) Hold F1 to record, then tap Del while STILL holding F1 -> cancels cleanly without translating.
        held.add(112)
        wait("recording")
        assert not block(v.gate).any()
        held.add(service.VK_DELETE)
        wait("idle")
        held.discard(service.VK_DELETE)
        time.sleep(0.04)
        # Still holding F1 must NOT start a new recording; releasing F1 must NOT trigger translation.
        assert v.gate.state == "idle"
        assert np.allclose(block(v.gate), 0.15)
        held.clear()
        time.sleep(0.06)
        assert v.gate.state == "idle"
        assert translate_calls == []

        # 2) Next normal F1 hold enters processing; pressing F1 + tapping Del cancels mid-translation.
        held.add(112)
        wait("recording")
        block(v.gate)
        held.clear()
        assert processing_entered.wait(2)
        assert v.gate.state == "processing"
        held.add(112)
        time.sleep(0.02)
        held.add(service.VK_DELETE)
        wait("idle")
        assert translate_calls[0].is_set()
        held.discard(service.VK_DELETE)
        time.sleep(0.04)
        assert v.gate.state == "idle"
        assert np.allclose(block(v.gate), 0.15)
    finally:
        processing_release.set()
        v.disable()
        v.thread.join(2)
    assert not v.thread.is_alive()


def test_monitor_always_writes_float32_to_output_stream():
    from ryantranslator.audio import AudioDeviceManager

    written = []

    class _FakeOut:
        def start(self):
            pass

        def write(self, chunk):
            assert chunk.dtype == np.float32
            written.append(chunk)

        def stop(self):
            pass

        def abort(self):
            pass

        def close(self):
            pass

    class _FakeSD:
        def query_hostapis(self):
            return [
                {
                    "name": "Windows WASAPI",
                    "devices": [0],
                    "default_input_device": -1,
                    "default_output_device": 0,
                }
            ]

        def query_devices(self):
            return [{"name": "Headphones", "max_input_channels": 0, "max_output_channels": 2}]

        def WasapiSettings(self, auto_convert=True):
            return None

        def OutputStream(self, **kwargs):
            assert kwargs["dtype"] == "float32"
            return _FakeOut()

    class _FakePA:
        def PyAudio(self):
            return type(
                "P",
                (),
                {"get_loopback_device_info_generator": lambda s: iter([]), "terminate": lambda s: None},
            )()

    mgr = AudioDeviceManager(reinit_delay=0.0, sd_module=_FakeSD(), pa_module=_FakePA())
    try:
        # Even float64 input with Python float volume must be written strictly as float32.
        router.monitor(np.ones(960, dtype=np.float64), Event(), volume=0.5, manager=mgr)
        assert len(written) == 2 and all(chunk.dtype == np.float32 for chunk in written)
    finally:
        mgr.close()


def test_isolated_duplex_stream_and_ring_buffer_prevent_screenshare_echo():
    from ryantranslator.audio._wasapi import AUDIO_CATEGORY_GAME_CHAT, _FloatRingBuffer

    # 1) Ring buffer bounds clock-drift latency without unbounded growth.
    ring = _FloatRingBuffer(
        channels=2, capacity_frames=1440, high_water_frames=1080, trim_target_frames=480
    )
    empty_chunk, has_audio = ring.read(480)
    assert not has_audio and empty_chunk.shape == (480, 2) and float(np.max(np.abs(empty_chunk))) == 0.0

    for i in range(12):
        block = np.full((480, 2), float(i + 1) * 0.05, dtype=np.float32)
        ring.write(block)
    assert ring.buffered_frames <= 1080
    out, has_audio = ring.read(480)
    assert has_audio and out.dtype == np.float32 and float(out[-1, 0]) >= 0.5

    # 2) _IsolatedDuplexStream tags CABLE Input with AudioCategory_GameChat, runs Gate, and detects drop.
    created_renders = []
    created_inputs = []

    class _FakeRender:
        def __init__(self, device_name, *, samplerate, channels, category):
            self.device_name = device_name
            self.samplerate = samplerate
            self.channels = channels
            self.category = category
            self.active = False
            self.chunks = []
            self.closed = False
            created_renders.append(self)

        def start(self):
            self.active = True
            return self

        def write(self, buf):
            self.chunks.append(buf.copy())

        def stop(self):
            self.active = False

        def abort(self):
            self.active = False

        def close(self):
            self.active = False
            self.closed = True

    class _FakeInput:
        def __init__(self, *, callback, **kwargs):
            self.callback = callback
            self.kwargs = kwargs
            self.active = False
            self.closed = False
            created_inputs.append(self)

        def start(self):
            self.active = True

        def stop(self):
            self.active = False

        def abort(self):
            self.active = False

        def close(self):
            self.active = False
            self.closed = True

    class _FakeSD:
        def WasapiSettings(self, auto_convert=True):
            return {"auto_convert": auto_convert}

        def InputStream(self, **kwargs):
            return _FakeInput(**kwargs)

        def Stream(self, **kwargs):
            raise AssertionError("Should not fall back when GameChat render succeeds")

    gate = router.Gate(mute_processing=True)
    duplex = router._IsolatedDuplexStream(
        _FakeSD(),
        gate,
        mic_index=1,
        cable_index=2,
        mic_name="Microphone (Razer Seiren Mini)",
        cable_name="CABLE Input (VB-Audio Virtual Cable)",
        out_channels=2,
        render_factory=_FakeRender,
    )

    with duplex as s:
        assert s.active
        assert created_renders[0].category == AUDIO_CATEGORY_GAME_CHAT
        assert created_renders[0].device_name == "CABLE Input (VB-Audio Virtual Cable)"

        # Idle passthrough forwards mic audio to GameChat render stream.
        mic_block = np.full((480, 1), 0.25, dtype=np.float32)
        created_inputs[0].callback(mic_block, 480, None, None)
        assert np.allclose(created_renders[0].chunks[-1], 0.25)

        # PTT recording mutes output cleanly.
        tok = gate.hold()
        assert tok is not None
        created_inputs[0].callback(mic_block, 480, None, None)
        assert float(np.max(np.abs(created_renders[0].chunks[-1]))) == 0.0

        # PTT speaking sends Russian TTS through GameChat render stream.
        rel = gate.release()
        assert rel is not None
        assert gate.speak(rel[0], np.full(480, 0.4, dtype=np.float32))
        created_inputs[0].callback(mic_block, 480, None, None)
        assert np.allclose(created_renders[0].chunks[-1], 0.4)

        # Render device drop marks stream inactive so VoiceService auto-reconnects.
        created_renders[0].active = False
        assert not s.active

    assert created_inputs[0].closed and created_renders[0].closed

    # 3) If isolated WASAPI render fails, _IsolatedDuplexStream falls back cleanly to sd.Stream.
    fallback_streams = []

    class _FallbackSD:
        def WasapiSettings(self, auto_convert=True):
            return None

        def Stream(self, **kwargs):
            st = _FakeInput(callback=kwargs["callback"])
            fallback_streams.append(st)
            return st

    def _boom(*args, **kwargs):
        raise OSError("COM unavailable")

    fb_duplex = router._IsolatedDuplexStream(
        _FallbackSD(),
        router.Gate(),
        mic_index=1,
        cable_index=2,
        mic_name="Mic",
        cable_name="CABLE Input (VB-Audio Virtual Cable)",
        out_channels=2,
        render_factory=_boom,
    )
    with fb_duplex as s:
        assert s.active and len(fallback_streams) == 1
    assert fallback_streams[0].closed
