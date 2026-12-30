import wave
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


def test_voice_fades_gain_resample_and_reference_limits(tmp_path):
    x = np.sin(np.arange(24000, dtype=np.float32) * 0.05)
    y = tts.shape(x, 24000, 0.07)
    assert y.dtype == np.float32
    assert len(y) == 48000 and y[0] == y[-1] == 0 and np.max(np.abs(y)) < 1
    assert np.sqrt(np.mean(y[500:-500] ** 2)) == pytest.approx(0.07, abs=0.002)
    path = tmp_path / "my profile" / "sample.wav"
    with pytest.raises(ValueError):
        tts.save_sample(path, x, 24000)
    tts.save_sample(path, np.tile(x, 10), 24000)
    with wave.open(str(path)) as w:
        assert w.getnframes() == 240000 and w.getsampwidth() == 2
    with pytest.raises(ValueError):
        tts.save_sample(path, np.zeros(240000), 24000)


def test_clone_without_profile_stays_local(monkeypatch, tmp_path):
    from ryantranslator.config import Config

    monkeypatch.setenv("APPDATA", str(tmp_path))
    voices = tts.Voices()
    calls = []
    monkeypatch.setattr(voices, "_local", lambda action, *args, **kwargs: calls.append(action))
    monkeypatch.setattr(tts, "read_audio", lambda path: np.ones(4800, np.float32))
    assert len(voices.synthesize("Привет", Config(voice="clone"), lambda *_: None, Event())) == 4800
    assert calls == ["silero"]


def test_voice_worker_retries_cuda_failure_on_cpu(monkeypatch, tmp_path):
    monkeypatch.setenv("APPDATA", str(tmp_path))
    voices = tts.Voices()
    monkeypatch.setattr(tts.runtime, "prepare", lambda *_: "python")
    monkeypatch.setattr(tts, "prepare_models", lambda *_: None)
    jobs = []

    def request(python, payload, stop):
        jobs.append(payload)
        return {"ok": "CPU"} if payload.get("cpu") else {"cuda": True, "error": "OutOfMemory"}

    monkeypatch.setattr(voices, "_request", request)
    voices._local("clone", "Привет", tmp_path / "output.wav", True, lambda *_: None, Event())
    assert len(jobs) == 2 and jobs[-1]["cpu"] and voices.backend == "CPU"


@pytest.mark.parametrize("command", ["esc", "press"])
def test_hold_and_cancel_using_simulated_keyboard_and_stream(monkeypatch, command):
    import time
    from contextlib import nullcontext
    from types import SimpleNamespace

    from ryantranslator.config import Config
    from ryantranslator.voice_mic import service

    v = service.VoiceService(None)
    held = set()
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
        held.add(27 if command == "esc" else 5)
        wait("idle")
        assert np.allclose(block(v.gate), 0.15)
    finally:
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
            return [{"name": "Windows WASAPI", "devices": [0], "default_input_device": -1, "default_output_device": 0}]

        def query_devices(self):
            return [{"name": "Headphones", "max_input_channels": 0, "max_output_channels": 2}]

        def WasapiSettings(self, auto_convert=True):
            return None

        def OutputStream(self, **kwargs):
            assert kwargs["dtype"] == "float32"
            return _FakeOut()

    class _FakePA:
        def PyAudio(self):
            return type("P", (), {"get_loopback_device_info_generator": lambda s: iter([]), "terminate": lambda s: None})()

    mgr = AudioDeviceManager(reinit_delay=0.0, sd_module=_FakeSD(), pa_module=_FakePA())
    try:
        # Even float64 input with Python float volume must be written strictly as float32.
        router.monitor(np.ones(960, dtype=np.float64), Event(), volume=0.5, manager=mgr)
        assert len(written) == 2 and all(chunk.dtype == np.float32 for chunk in written)
    finally:
        mgr.close()
