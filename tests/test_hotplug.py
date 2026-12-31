import ctypes
import json
import threading
import time
from ctypes import wintypes
from importlib import import_module
from types import SimpleNamespace

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from ryantranslator.audio import (
    AudioDeviceManager,
    AudioHotplugMonitor,
    Debouncer,
    DeviceChangeFilter,
    DeviceInfo,
    DeviceSpec,
    StreamController,
    capture,
    close_stream_safely,
    match_device,
    normalize_device_name,
)
from ryantranslator.audio.hotplug import (
    DBT_DEVICEARRIVAL,
    DBT_DEVICEREMOVECOMPLETE,
    DBT_DEVNODES_CHANGED,
    DEFAULT_DEBOUNCE_SECONDS,
    WM_DEVICECHANGE,
)
from ryantranslator.config import Config
from ryantranslator.ui.dashboard import Dashboard
from ryantranslator.voice_mic import router, service

capture_mod = import_module("ryantranslator.audio.capture")


class _FakeSDStream:
    def __init__(self, device, channels, callback):
        self.device = device
        self.channels = channels
        self.callback = callback
        self.active = True
        self.closed = False
        self.aborted = False

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.closed = True
        self.active = False

    def stop(self):
        self.active = False

    def abort(self):
        self.aborted = True
        self.active = False

    def close(self):
        self.closed = True
        self.active = False


class _FakeSoundDevice:
    def __init__(self, devices, *, default_in=-1, default_out=-1):
        self.devices = list(devices)
        self.default_in = default_in
        self.default_out = default_out
        self.events = []
        self.opened_streams: list[_FakeSDStream] = []
        self._initialized = 1

    def _terminate(self):
        self.events.append("sd._terminate")
        self._initialized -= 1

    def _initialize(self):
        self.events.append("sd._initialize")
        self._initialized += 1

    def query_hostapis(self):
        return [
            {
                "name": "Windows WASAPI",
                "devices": list(range(len(self.devices))),
                "default_input_device": self.default_in,
                "default_output_device": self.default_out,
            }
        ]

    def query_devices(self, index=None):
        if index is not None:
            return self.devices[index]
        return list(self.devices)

    def WasapiSettings(self, auto_convert=True):
        return SimpleNamespace(auto_convert=auto_convert)

    def Stream(self, *, device, channels, callback, **kwargs):
        handle = _FakeSDStream(device, channels, callback)
        self.opened_streams.append(handle)
        return handle


class _FakePyAudioInstance:
    def __init__(self, loopbacks, events, default_idx=None):
        self._loopbacks = list(loopbacks)
        self._events = events
        self._default_idx = default_idx
        self.terminated = False

    def get_loopback_device_info_generator(self):
        return iter(self._loopbacks)

    def get_default_wasapi_loopback(self):
        if not self._loopbacks:
            raise OSError("No default loopback")
        if self._default_idx is not None:
            for d in self._loopbacks:
                if d["index"] == self._default_idx:
                    return d
        return self._loopbacks[0]

    def get_device_info_by_index(self, index):
        for d in self._loopbacks:
            if d["index"] == index:
                return d
        raise LookupError(f"Unknown index {index}")

    def get_host_api_info_by_index(self, _index):
        return {"name": "Windows WASAPI"}

    def terminate(self):
        self.terminated = True
        self._events.append("pa.terminate")


class _FakePyAudioModule:
    def __init__(self, loopbacks, events=None, *, default_idx=None):
        self.loopbacks = list(loopbacks)
        self.events = events if events is not None else []
        self.default_idx = default_idx
        self.instances: list[_FakePyAudioInstance] = []

    def PyAudio(self):
        self.events.append("pa.PyAudio")
        inst = _FakePyAudioInstance(self.loopbacks, self.events, default_idx=self.default_idx)
        self.instances.append(inst)
        return inst


def _wait_for(predicate, timeout=3.0, *, qt=False):
    deadline = time.monotonic() + timeout
    while not predicate():
        if qt:
            QApplication.processEvents()
        if time.monotonic() >= deadline:
            pytest.fail("Timed out waiting for condition")
        time.sleep(0.005)


def test_device_matching_across_indices_and_windows_prefixes():
    assert normalize_device_name("2- Razer Seiren Mini") == "razer seiren mini"
    assert (
        normalize_device_name("Microphone (2- Razer Seiren Mini)")
        == "microphone (razer seiren mini)"
    )
    assert (
        normalize_device_name("Speakers (11- AQIRYS Carina Headset) [Loopback]")
        == "speakers (aqirys carina headset)"
    )

    candidates = [
        DeviceInfo(4, "Microphone (Realtek(R) Audio)", "Windows WASAPI", "input"),
        DeviceInfo(19, "Microphone (2- Razer Seiren Mini)", "MME", "input"),
        DeviceInfo(41, "Microphone (2- Razer Seiren Mini)", "Windows WASAPI", "input"),
        DeviceInfo(52, "Speakers (12- AQIRYS Carina Headset) [Loopback]", "Windows WASAPI", "loopback"),
        DeviceInfo(60, "CABLE Input (VB-Audio Virtual Cable)", "Windows WASAPI", "output"),
    ]

    # Exact saved name matches Windows '2- ' re-enumerated device at a new index & prefers WASAPI.
    saved_mic = DeviceSpec("Microphone (Razer Seiren Mini)", "Windows WASAPI", "input")
    matched = match_device(candidates, saved_mic)
    assert matched is not None and matched.index == 41

    # Short / substring hardware name fallback also resolves cleanly.
    assert match_device(candidates, DeviceSpec("Razer Seiren Mini", "Windows WASAPI", "input")).index == 41
    assert match_device(candidates, DeviceSpec("3- Razer Seiren Mini", "Windows WASAPI", "input")).index == 41

    # Loopback numeric prefix re-enumeration (11- -> 12-).
    saved_headset = DeviceSpec(
        "Speakers (11- AQIRYS Carina Headset) [Loopback]", "Windows WASAPI", "loopback"
    )
    assert match_device(candidates, saved_headset).index == 52

    # Direction isolation prevents matching an input spec against an output/loopback device.
    assert match_device(candidates, DeviceSpec("CABLE Input (VB-Audio Virtual Cable)", "Windows WASAPI", "input")) is None
    # Unrelated device does not false-match.
    assert match_device(candidates, DeviceSpec("Blue Yeti Stereo Microphone", "Windows WASAPI", "input")) is None
    # router.choose also uses normalized fallback for Windows re-enumeration prefixes.
    assert router.choose({"Microphone (2- Razer Seiren Mini)": 41}, "Microphone (Razer Seiren Mini)", "microphone") == 41


def test_config_persists_device_specs_without_raw_indices(tmp_path):
    path = tmp_path / "config.json"
    cfg = Config()
    cfg.output_device = DeviceSpec("Speakers (Realtek(R) Audio) [Loopback]", "Windows WASAPI", "loopback")
    cfg.mic_device = DeviceSpec("Microphone (Razer Seiren Mini)", "Windows WASAPI", "input")
    cfg.cable_device = DeviceSpec("CABLE Input (VB-Audio Virtual Cable)", "Windows WASAPI", "output")
    cfg.save(path)

    raw = json.loads(path.read_text(encoding="utf-8"))
    assert "device_index" not in raw
    assert raw["output_device"] == {
        "device_name": "Speakers (Realtek(R) Audio) [Loopback]",
        "host_api_name": "Windows WASAPI",
        "direction": "loopback",
    }
    assert raw["mic_device"] == {
        "device_name": "Microphone (Razer Seiren Mini)",
        "host_api_name": "Windows WASAPI",
        "direction": "input",
    }
    assert raw["cable_device"] == {
        "device_name": "CABLE Input (VB-Audio Virtual Cable)",
        "host_api_name": "Windows WASAPI",
        "direction": "output",
    }
    assert Config.load(path) == cfg

    # Legacy v2 config containing a raw integer device_index migrates cleanly and drops the index.
    legacy = tmp_path / "legacy.json"
    legacy.write_text(
        json.dumps(
            {
                "settings_version": 2,
                "device_index": 7,
                "device_name": "Speakers (Headset) [Loopback]",
                "mic_name": "Microphone (Razer Seiren Mini)",
                "cable_name": "CABLE Input (VB-Audio Virtual Cable)",
            }
        ),
        encoding="utf-8",
    )
    loaded = Config.load(legacy)
    assert loaded.device_name == "Speakers (Headset) [Loopback]"
    assert loaded.mic_name == "Microphone (Razer Seiren Mini)"
    assert loaded.cable_name == "CABLE Input (VB-Audio Virtual Cable)"
    loaded.save(legacy)
    assert "device_index" not in json.loads(legacy.read_text(encoding="utf-8"))


def test_manager_filters_loopbacks_and_reinitializes_both_backends():
    events = []
    initial_sd = [
        {"name": "Microphone (Realtek(R) Audio)", "max_input_channels": 2, "max_output_channels": 0},
        {"name": "CABLE Output (VB-Audio Virtual Cable)", "max_input_channels": 2, "max_output_channels": 0},
        {"name": "Speakers (Realtek(R) Audio) [Loopback]", "max_input_channels": 2, "max_output_channels": 0, "isLoopbackDevice": True},
        {"name": "Stereo Mix (Realtek(R) Audio)", "max_input_channels": 2, "max_output_channels": 0},
        {"name": "CABLE Input (VB-Audio Virtual Cable)", "max_input_channels": 0, "max_output_channels": 2},
        {"name": "Speakers (Realtek(R) Audio)", "max_input_channels": 0, "max_output_channels": 2},
    ]
    fake_sd = _FakeSoundDevice(initial_sd, default_in=0, default_out=5)
    fake_sd.events = events
    fake_pa = _FakePyAudioModule(
        [{"index": 10, "name": "Speakers (Realtek(R) Audio) [Loopback]", "isLoopbackDevice": True, "maxInputChannels": 2, "defaultSampleRate": 48000, "hostApi": 0}],
        events=events,
    )
    slept = []
    mgr = AudioDeviceManager(
        reinit_delay=0.1,
        sd_module=fake_sd,
        pa_module=fake_pa,
        sleep=lambda secs: (slept.append(secs), events.append(f"sleep:{secs}")),
    )

    first = mgr.snapshot()
    # Physical mics exclude CABLE Output, [Loopback], and Stereo Mix.
    assert [m.name for m in first.mics] == ["Microphone (Realtek(R) Audio)"]
    assert [c.name for c in first.cables] == ["CABLE Input (VB-Audio Virtual Cable)"]
    assert [d.name for d in first.loopbacks] == ["Speakers (Realtek(R) Audio) [Loopback]"]

    # Register both stream controllers to verify pause -> reinit -> resume ordering.
    mgr.register_stream(
        StreamController(
            "subtitle_loopback",
            "pyaudiowpatch",
            lambda _t: (events.append("pause:subtitle"), True)[1],
            lambda snap: events.append(f"resume:subtitle:{snap.revision}"),
        )
    )
    mgr.register_stream(
        StreamController(
            "voice_mic",
            "sounddevice",
            lambda _t: (events.append("pause:voice"), True)[1],
            lambda snap: events.append(f"resume:voice:{snap.revision}"),
        )
    )

    # Plug in a brand-new USB mic before refresh.
    fake_sd.devices.append(
        {"name": "Microphone (Razer Seiren Mini)", "max_input_channels": 1, "max_output_channels": 0}
    )
    received = []
    mgr.add_listener(lambda snap, diff, reason: received.append((snap, diff, reason)))

    events.clear()
    snap, diff = mgr.refresh(reason="hotplug")

    assert slept == [0.1]
    assert events.index("pause:subtitle") < events.index("pa.terminate")
    assert events.index("pause:voice") < events.index("sd._terminate")
    assert events.index("sd._terminate") < events.index("sleep:0.1") < events.index("sd._initialize")
    assert events.index("pa.terminate") < events.index("pa.PyAudio")
    assert events.index("pa.PyAudio") < events.index(f"resume:subtitle:{snap.revision}")
    assert events.index("sd._initialize") < events.index(f"resume:voice:{snap.revision}")
    assert fake_pa.instances[0].terminated and not fake_pa.instances[-1].terminated
    assert "Microphone (Razer Seiren Mini)" in [m.name for m in snap.mics]
    assert diff.format_status() == "Audio devices updated: Razer Seiren Mini connected"
    assert len(received) == 1 and received[0][2] == "hotplug"
    mgr.close()


def test_close_stream_safely_never_deadlocks_on_hung_driver():
    release = threading.Event()
    aborted = threading.Event()

    class _HungStream:
        def stop(self):
            release.wait(5)

        def abort(self):
            aborted.set()

        def close(self):
            release.wait(5)

    start = time.monotonic()
    ok = close_stream_safely(_HungStream(), abort=False, timeout=0.08)
    elapsed = time.monotonic() - start
    release.set()

    assert not ok
    assert aborted.is_set()
    assert elapsed < 0.8


def test_debouncer_coalesces_rapid_burst_and_wm_devicechange_filter():
    assert DEFAULT_DEBOUNCE_SECONDS == 0.6

    calls = []
    done = threading.Event()

    def on_fire(source):
        calls.append(source)
        done.set()

    debouncer = Debouncer(on_fire, delay=0.07)
    try:
        # 5 rapid USB arrival events (mixed WM_DEVICECHANGE + Core Audio) coalesce into 1 callback.
        for src in ("wm_devicechange", "core_audio", "wm_devicechange", "wm_devicechange", "core_audio"):
            debouncer.trigger(src)
            time.sleep(0.01)
        assert not done.is_set()
        assert done.wait(timeout=1.0)
        time.sleep(0.05)
        assert calls == ["core_audio"]
    finally:
        debouncer.close()

    # Closing cancels pending callbacks.
    cancelled_calls = []
    d2 = Debouncer(cancelled_calls.append, delay=0.08)
    d2.trigger("core_audio")
    d2.close()
    time.sleep(0.12)
    assert cancelled_calls == []

    # Verify PySide6 WM_DEVICECHANGE native event filter behavior.
    seen = []
    filt = DeviceChangeFilter(seen.append)
    for msg_id, wparam in (
        (WM_DEVICECHANGE, DBT_DEVNODES_CHANGED),
        (WM_DEVICECHANGE, DBT_DEVICEARRIVAL),
        (WM_DEVICECHANGE, DBT_DEVICEREMOVECOMPLETE),
        (WM_DEVICECHANGE, 0x9999),  # ignored subtype
        (0x0312, DBT_DEVNODES_CHANGED),  # unrelated WM_HOTKEY
    ):
        msg = wintypes.MSG()
        msg.message = msg_id
        msg.wParam = wparam
        assert filt.nativeEventFilter(b"windows_generic_MSG", ctypes.addressof(msg)) == (False, 0)
    assert seen == [DBT_DEVNODES_CHANGED, DBT_DEVICEARRIVAL, DBT_DEVICEREMOVECOMPLETE]


def test_hotplug_monitor_ignores_non_audio_wm_devicechange_when_core_audio_active():
    refreshed = []
    fake_mgr = SimpleNamespace(refresh=lambda reason="hotplug": refreshed.append(reason))
    fp = [frozenset({("capture", "mic-1")})]
    monitor = AudioHotplugMonitor(
        fake_mgr,
        debounce_seconds=0.03,
        fingerprint_fn=lambda: fp[0],
    )
    monitor._last_fingerprint = fp[0]
    monitor._watcher = SimpleNamespace(active=True, close=lambda: None)

    try:
        # Unchanged audio endpoints + WM_DEVICECHANGE (e.g. USB mouse) -> no refresh.
        monitor._on_wm_devicechange(DBT_DEVNODES_CHANGED)
        time.sleep(0.08)
        assert refreshed == []

        # Changed audio endpoints + WM_DEVICECHANGE -> refreshes once.
        fp[0] = frozenset({("capture", "mic-1"), ("capture", "mic-2")})
        monitor._on_wm_devicechange(DBT_DEVNODES_CHANGED)
        _wait_for(lambda: len(refreshed) == 1)
        assert refreshed == ["hotplug"]

        # Core Audio event burst -> debounced into one single refresh.
        for _ in range(4):
            monitor._on_core_audio_event("added", "mic-3")
            time.sleep(0.005)
        _wait_for(lambda: len(refreshed) == 2)
        time.sleep(0.06)
        assert refreshed == ["hotplug", "hotplug"]
    finally:
        monitor.close()


def test_voice_mic_disconnect_mutes_cable_and_auto_reconnects_on_new_index(monkeypatch):
    QApplication.instance() or QApplication([])
    # Initial devices: Realtek (0), Razer Seiren Mini (1), CABLE Input (2).
    fake_sd = _FakeSoundDevice(
        [
            {"name": "Microphone (Realtek(R) Audio)", "max_input_channels": 2, "max_output_channels": 0},
            {"name": "Microphone (Razer Seiren Mini)", "max_input_channels": 1, "max_output_channels": 0},
            {"name": "CABLE Input (VB-Audio Virtual Cable)", "max_input_channels": 0, "max_output_channels": 2},
        ],
        default_in=1,
        default_out=2,
    )
    fake_pa = _FakePyAudioModule([])
    mgr = AudioDeviceManager(reinit_delay=0.0, sd_module=fake_sd, pa_module=fake_pa)

    v = service.VoiceService(None, manager=mgr, poll_interval=0.2)
    statuses = []
    v.status.connect(statuses.append)
    monkeypatch.setattr(service, "key_down", lambda _k: False)
    monkeypatch.setattr(v, "_warm", lambda *_: None)

    cfg = Config()
    cfg.mic_device = DeviceSpec("Microphone (Razer Seiren Mini)", "Windows WASAPI", "input")
    cfg.cable_device = DeviceSpec("CABLE Input (VB-Audio Virtual Cable)", "Windows WASAPI", "output")

    v.start(cfg)
    try:
        _wait_for(lambda: v.enabled and len(fake_sd.opened_streams) == 1, qt=True)
        first_stream = fake_sd.opened_streams[0]
        assert first_stream.device == (1, 2)

        # Normal audio passes through to CABLE Input.
        out = np.full((480, 2), np.nan, dtype=np.float32)
        v.gate.callback(np.full((480, 1), 0.2, dtype=np.float32), out, 480, None, None)
        assert np.allclose(out, 0.2)

        # Unplug Razer Seiren Mini mid-stream: remove from backend and drop stream.active.
        fake_sd.devices = [
            {"name": "Microphone (Realtek(R) Audio)", "max_input_channels": 2, "max_output_channels": 0},
            {"name": "CABLE Input (VB-Audio Virtual Cable)", "max_input_channels": 0, "max_output_channels": 2},
        ]
        first_stream.active = False

        _wait_for(
            lambda: v.reconnecting
            and any("Waiting for Microphone (Razer Seiren Mini) to reconnect..." in s for s in statuses),
            qt=True,
        )
        assert v.enabled and v.thread.is_alive()
        assert v.gate.muted

        # While disconnected, CABLE Input output is strictly zeroed (even with loud/NaN input).
        muted_out = np.full((480, 2), 0.9, dtype=np.float32)
        v.gate.callback(np.full((480, 1), 0.7, dtype=np.float32), muted_out, 480, None, None)
        assert not np.any(muted_out)
        nan_out = np.full((480, 2), 0.9, dtype=np.float32)
        v.gate.callback(np.full((480, 1), np.nan, dtype=np.float32), nan_out, 480, None, None)
        assert not np.any(nan_out)

        # Replug Razer Seiren Mini on a different USB port -> new index 3 and '2- ' Windows prefix!
        fake_sd.devices = [
            {"name": "Microphone (Realtek(R) Audio)", "max_input_channels": 2, "max_output_channels": 0},
            {"name": "CABLE Input (VB-Audio Virtual Cable)", "max_input_channels": 0, "max_output_channels": 2},
            {"name": "Speakers (Realtek(R) Audio)", "max_input_channels": 0, "max_output_channels": 2},
            {"name": "Microphone (2- Razer Seiren Mini)", "max_input_channels": 1, "max_output_channels": 0},
        ]
        mgr.refresh(reason="hotplug")

        _wait_for(
            lambda: not v.reconnecting
            and len(fake_sd.opened_streams) == 2
            and any("Reconnected to Razer Seiren Mini" in s for s in statuses),
            qt=True,
        )
        second_stream = fake_sd.opened_streams[1]
        assert second_stream.device == (3, 1)
        assert not v.gate.muted

        # Passthrough resumes cleanly on the reconnected mic.
        resumed_out = np.full((480, 2), np.nan, dtype=np.float32)
        v.gate.callback(np.full((480, 1), 0.35, dtype=np.float32), resumed_out, 480, None, None)
        assert np.allclose(resumed_out, 0.35)
    finally:
        v.disable()
        v.thread.join(timeout=3.0)
        mgr.close()
    assert not v.thread.is_alive()


def test_subtitle_loopback_disconnect_and_auto_reconnect_across_index_shift(monkeypatch):
    headset_old = {
        "index": 45,
        "name": "Speakers (11- AQIRYS Carina Headset) [Loopback]",
        "isLoopbackDevice": True,
        "maxInputChannels": 2,
        "defaultSampleRate": 48000,
        "hostApi": 0,
    }
    speakers = {
        "index": 42,
        "name": "Speakers (Realtek(R) Audio) [Loopback]",
        "isLoopbackDevice": True,
        "maxInputChannels": 2,
        "defaultSampleRate": 48000,
        "hostApi": 0,
    }
    headset_new = {
        "index": 52,
        "name": "Speakers (12- AQIRYS Carina Headset) [Loopback]",
        "isLoopbackDevice": True,
        "maxInputChannels": 2,
        "defaultSampleRate": 48000,
        "hostApi": 0,
    }

    fake_sd = _FakeSoundDevice([])
    fake_pa = _FakePyAudioModule([speakers, headset_old])
    mgr = AudioDeviceManager(reinit_delay=0.0, sd_module=fake_sd, pa_module=fake_pa)

    opened = []
    unplug_trigger = threading.Event()
    reconnected_ok = threading.Event()
    stop = threading.Event()
    statuses = []

    def fake_system(audio, device, stop_ev, _on_audio):
        opened.append((device["index"], device["name"]))
        if device["index"] == 45:
            unplug_trigger.wait(timeout=3.0)
            raise OSError("USB headset unplugged")
        reconnected_ok.set()
        stop_ev.wait(timeout=3.0)

    monkeypatch.setattr(capture_mod, "_system", fake_system)

    worker = threading.Thread(
        target=capture,
        args=(None, None, stop, lambda _chunk: None, statuses.append),
        kwargs={
            "device_name": "Speakers (11- AQIRYS Carina Headset) [Loopback]",
            "host_api_name": "Windows WASAPI",
            "manager": mgr,
            "poll_interval": 0.2,
        },
        daemon=True,
    )
    worker.start()
    try:
        _wait_for(lambda: len(opened) == 1)
        assert opened[0] == (45, "Speakers (11- AQIRYS Carina Headset) [Loopback]")

        # Unplug headset -> disappears from loopback list and active stream raises OSError.
        fake_pa.loopbacks = [speakers]
        unplug_trigger.set()

        _wait_for(
            lambda: any(
                "Waiting for Speakers (11- AQIRYS Carina Headset) [Loopback] to reconnect..." in s
                for s in statuses
            )
        )
        assert worker.is_alive()

        # Replug headset with shifted index (52) and Windows '12- ' prefix -> hot-plug refresh!
        fake_pa.loopbacks = [speakers, headset_new]
        mgr.refresh(reason="hotplug")

        assert reconnected_ok.wait(timeout=3.0)
        assert opened == [
            (45, "Speakers (11- AQIRYS Carina Headset) [Loopback]"),
            (52, "Speakers (12- AQIRYS Carina Headset) [Loopback]"),
        ]
        assert any("Speakers (12- AQIRYS Carina Headset) [Loopback]" in s for s in statuses)
    finally:
        stop.set()
        worker.join(timeout=3.0)
        mgr.close()
    assert not worker.is_alive()


def test_ui_refresh_buttons_and_hotplug_update_both_tabs(monkeypatch, tmp_path):
    from ryantranslator import audio

    monkeypatch.setenv("APPDATA", str(tmp_path))
    monkeypatch.setattr(audio, "list_processes", lambda: [(100, "Discord.exe")])
    app = QApplication.instance() or QApplication([])

    fake_sd = _FakeSoundDevice(
        [
            {"name": "Microphone (Realtek(R) Audio)", "max_input_channels": 2, "max_output_channels": 0},
            {"name": "CABLE Input (VB-Audio Virtual Cable)", "max_input_channels": 0, "max_output_channels": 2},
            {"name": "Speakers (Realtek(R) Audio)", "max_input_channels": 0, "max_output_channels": 2},
        ],
        default_in=0,
        default_out=2,
    )
    fake_pa = _FakePyAudioModule(
        [
            {
                "index": 10,
                "name": "Speakers (Realtek(R) Audio) [Loopback]",
                "isLoopbackDevice": True,
                "maxInputChannels": 2,
                "defaultSampleRate": 48000,
                "hostApi": 0,
            }
        ]
    )
    mgr = AudioDeviceManager(reinit_delay=0.0, sd_module=fake_sd, pa_module=fake_pa)
    window = Dashboard(Config(visible=False), interactive=False, audio_manager=mgr)
    window.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
    window.show()
    app.processEvents()

    try:
        # Clicking Refresh in Audio & AI runs full backend refresh off the Qt main thread.
        window.prefs.refresh_button.click()
        _wait_for(
            lambda: window.prefs.refresh_button.isEnabled()
            and window.prefs.device_box.count() == 2
            and window.studio.mic.count() == 1,
            qt=True,
        )
        assert window.prefs.device_box.itemText(1) == "Speakers (Realtek(R) Audio) [Loopback]"
        assert window.studio.mic.itemText(0) == "Microphone (Realtek(R) Audio)"

        # Selecting an output device persists a DeviceSpec without any raw integer index.
        window.prefs.device_box.setCurrentIndex(1)
        window.prefs._device_selected()
        assert window.cfg.output_device == DeviceSpec(
            "Speakers (Realtek(R) Audio) [Loopback]", "Windows WASAPI", "loopback"
        )

        # Simulate hot-plugging Razer Seiren Mini -> dropdowns and subtle status bar update automatically.
        fake_sd.devices.append(
            {"name": "Microphone (Razer Seiren Mini)", "max_input_channels": 1, "max_output_channels": 0}
        )
        mgr.refresh(reason="hotplug")
        _wait_for(
            lambda: window.studio.mic.count() == 2
            and "Razer Seiren Mini connected" in window.note.text(),
            qt=True,
        )
        assert window.note.text() == "Audio devices updated: Razer Seiren Mini connected"

        # Clicking Refresh in Voice Studio triggers a full backend refresh off the Qt main thread.
        prev_rev = mgr.revision
        window.studio.refresh.click()
        _wait_for(
            lambda: mgr.revision > prev_rev and window.studio.refresh.isEnabled(),
            qt=True,
        )
        assert "sd._terminate" in fake_sd.events and "sd._initialize" in fake_sd.events

        # Startup refresh auto-starts Virtual Mic when mic_enabled is persisted True.
        window.cfg.mic_device = DeviceSpec("Microphone (Razer Seiren Mini)", "Windows WASAPI", "input")
        window.cfg.cable_device = DeviceSpec("CABLE Input (VB-Audio Virtual Cable)", "Windows WASAPI", "output")
        window.cfg.mic_enabled = True
        monkeypatch.setattr(service, "key_down", lambda _k: False)
        monkeypatch.setattr(window.studio.service, "_warm", lambda *_: None)
        mgr.refresh(reason="startup")
        _wait_for(lambda: window.studio.service.enabled and len(fake_sd.opened_streams) == 1, qt=True)
        assert fake_sd.opened_streams[0].device == (3, 1)
        window.studio.service.disable()
        window.studio.service.thread.join(timeout=3.0)
    finally:
        window.save_timer.stop()
        window._cleanup_audio_hooks()
        window.overlay.close()
        window.hide()
        window.deleteLater()
        app.processEvents()
        mgr.close()


def test_simultaneous_subtitle_and_voice_streams_pause_and_resume_on_refresh(monkeypatch):
    QApplication.instance() or QApplication([])
    fake_sd = _FakeSoundDevice(
        [
            {"name": "Microphone (Razer Seiren Mini)", "max_input_channels": 1, "max_output_channels": 0},
            {"name": "CABLE Input (VB-Audio Virtual Cable)", "max_input_channels": 0, "max_output_channels": 2},
        ],
        default_in=0,
        default_out=1,
    )
    fake_pa = _FakePyAudioModule(
        [
            {
                "index": 10,
                "name": "Speakers (Realtek(R) Audio) [Loopback]",
                "isLoopbackDevice": True,
                "maxInputChannels": 2,
                "defaultSampleRate": 48000,
                "hostApi": 0,
            }
        ]
    )
    mgr = AudioDeviceManager(reinit_delay=0.0, sd_module=fake_sd, pa_module=fake_pa)

    sub_opened = []
    sub_stop = threading.Event()

    def fake_system(audio, device, stop_ev, _on_audio):
        sub_opened.append(device["index"])
        pause = getattr(capture_mod._stream_context, "pause", None)
        while not stop_ev.is_set() and not (pause and pause.is_set()):
            time.sleep(0.005)

    monkeypatch.setattr(capture_mod, "_system", fake_system)
    monkeypatch.setattr(service, "key_down", lambda _k: False)

    v = service.VoiceService(None, manager=mgr, poll_interval=0.2)
    monkeypatch.setattr(v, "_warm", lambda *_: None)
    cfg = Config()
    cfg.mic_device = DeviceSpec("Microphone (Razer Seiren Mini)", "Windows WASAPI", "input")
    cfg.cable_device = DeviceSpec("CABLE Input (VB-Audio Virtual Cable)", "Windows WASAPI", "output")

    sub_thread = threading.Thread(
        target=capture,
        args=(None, None, sub_stop, lambda _c: None, lambda _s: None),
        kwargs={"device_name": "Speakers (Realtek(R) Audio) [Loopback]", "manager": mgr},
        daemon=True,
    )
    sub_thread.start()
    v.start(cfg)
    try:
        _wait_for(lambda: len(sub_opened) == 1 and len(fake_sd.opened_streams) == 1, qt=True)
        assert sub_opened == [10]
        assert fake_sd.opened_streams[0].device == (0, 1)

        # Shift BOTH PortAudio index tables simultaneously and trigger a full refresh while live!
        fake_sd.devices = [
            {"name": "Microphone (Realtek(R) Audio)", "max_input_channels": 2, "max_output_channels": 0},
            {"name": "CABLE Input (VB-Audio Virtual Cable)", "max_input_channels": 0, "max_output_channels": 2},
            {"name": "Microphone (2- Razer Seiren Mini)", "max_input_channels": 1, "max_output_channels": 0},
        ]
        fake_pa.loopbacks = [
            {
                "index": 24,
                "name": "Speakers (Realtek(R) Audio) [Loopback]",
                "isLoopbackDevice": True,
                "maxInputChannels": 2,
                "defaultSampleRate": 48000,
                "hostApi": 0,
            }
        ]

        mgr.refresh(reason="hotplug")

        _wait_for(lambda: len(sub_opened) == 2 and len(fake_sd.opened_streams) == 2, qt=True)
        assert sub_opened == [10, 24]
        assert fake_sd.opened_streams[1].device == (2, 1)
        assert fake_sd.opened_streams[0].closed
        assert not v.gate.muted
    finally:
        sub_stop.set()
        v.disable()
        sub_thread.join(timeout=3.0)
        v.thread.join(timeout=3.0)
        mgr.close()
    assert not sub_thread.is_alive() and not v.thread.is_alive()


def test_loopbacks_sorted_default_physical_then_virtual_and_wheel_guarded(monkeypatch, tmp_path):
    from PySide6.QtCore import QPoint, QPointF
    from PySide6.QtGui import QWheelEvent

    from ryantranslator.audio.devices import is_virtual_playback_endpoint

    assert is_virtual_playback_endpoint("Speakers (Steam Streaming Microphone) [Loopback]")
    assert is_virtual_playback_endpoint("CABLE Input (VB-Audio Virtual Cable) [Loopback]")
    assert not is_virtual_playback_endpoint("Speakers (11- AQIRYS Carina Headset) [Loopback]")

    # Config v3/v4 migration automatically recovers accidental virtual output selection.
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(
        json.dumps(
            {
                "settings_version": 3,
                "output_device": {
                    "device_name": "Speakers (Steam Streaming Microphone) [Loopback]",
                    "host_api_name": "Windows WASAPI",
                    "direction": "loopback",
                },
            }
        ),
        encoding="utf-8",
    )
    migrated = Config.load(cfg_path)
    assert migrated.settings_version == 6
    assert migrated.output_device.device_name == ""

    # Explicit v5 choice is preserved.
    cfg_path.write_text(
        json.dumps(
            {
                "settings_version": 5,
                "output_device": {
                    "device_name": "Speakers (Realtek(R) Audio) [Loopback]",
                    "host_api_name": "Windows WASAPI",
                    "direction": "loopback",
                },
            }
        ),
        encoding="utf-8",
    )
    explicit = Config.load(cfg_path)
    assert explicit.output_device.device_name == "Speakers (Realtek(R) Audio) [Loopback]"

    # AudioDeviceManager sorts default playback FIRST, real speakers next, virtual endpoints LAST.
    fake_sd = _FakeSoundDevice([], default_in=-1, default_out=-1)
    fake_pa = _FakePyAudioModule(
        [
            {
                "index": 40,
                "name": "Speakers (Steam Streaming Microphone) [Loopback]",
                "isLoopbackDevice": True,
                "maxInputChannels": 2,
                "defaultSampleRate": 48000,
                "hostApi": 0,
            },
            {
                "index": 41,
                "name": "CABLE Input (VB-Audio Virtual Cable) [Loopback]",
                "isLoopbackDevice": True,
                "maxInputChannels": 2,
                "defaultSampleRate": 48000,
                "hostApi": 0,
            },
            {
                "index": 42,
                "name": "Speakers (Realtek(R) Audio) [Loopback]",
                "isLoopbackDevice": True,
                "maxInputChannels": 2,
                "defaultSampleRate": 48000,
                "hostApi": 0,
            },
            {
                "index": 45,
                "name": "Speakers (11- AQIRYS Carina Headset) [Loopback]",
                "isLoopbackDevice": True,
                "maxInputChannels": 2,
                "defaultSampleRate": 48000,
                "hostApi": 0,
            },
        ],
        default_idx=45,
    )
    mgr = AudioDeviceManager(reinit_delay=0.0, sd_module=fake_sd, pa_module=fake_pa)
    snap, _ = mgr.refresh(reason="manual")
    assert [d.name for d in snap.loopbacks] == [
        "Speakers (11- AQIRYS Carina Headset) [Loopback]",
        "Speakers (Realtek(R) Audio) [Loopback]",
        "Speakers (Steam Streaming Microphone) [Loopback]",
        "CABLE Input (VB-Audio Virtual Cable) [Loopback]",
    ]

    # Wheel events on combos must NEVER silently flip Output device when scrolling settings.
    monkeypatch.setenv("APPDATA", str(tmp_path))
    app = QApplication.instance() or QApplication([])
    window = Dashboard(Config(visible=False), interactive=False, audio_manager=mgr)
    window.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
    window.show()
    try:
        window.prefs.apply_snapshot(snap)
        app.processEvents()
        assert window.prefs.device_box.currentIndex() == 0
        assert "AQIRYS Carina Headset" in window.prefs.device_box.itemText(0)

        wheel = QWheelEvent(
            QPointF(5, 5),
            QPointF(5, 5),
            QPoint(0, 0),
            QPoint(0, -120),
            Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier,
            Qt.ScrollPhase.NoScrollPhase,
            False,
        )
        QApplication.sendEvent(window.prefs.device_box, wheel)
        app.processEvents()
        assert window.prefs.device_box.currentIndex() == 0
        assert window.cfg.output_device.device_name == ""

        # "No audio on ..." status reveals one-click recovery button to switch back to default.
        window.cfg.output_device = DeviceSpec(
            "Speakers (Steam Streaming Microphone) [Loopback]", "Windows WASAPI", "loopback"
        )
        window.session = type("Stub", (), {"stop": threading.Event(), "prepare_only": False, "switch_output_device": lambda self, spec: None})()
        window._listening(
            "No audio on Steam Streaming Microphone — sound is playing on AQIRYS Carina Headset"
        )
        app.processEvents()
        assert not window.use_default_button.isHidden()
        window.use_default_button.click()
        app.processEvents()
        assert window.cfg.output_device.device_name == ""
        assert window.prefs.device_box.currentIndex() == 0
        assert window.use_default_button.isHidden()
    finally:
        window.session = None
        window.save_timer.stop()
        window._cleanup_audio_hooks()
        window.overlay.close()
        window.hide()
        window.deleteLater()
        app.processEvents()
        mgr.close()


def test_loopback_silent_stall_self_heals_and_wrong_device_live_switches(monkeypatch):
    import importlib

    capture_mod = importlib.import_module("ryantranslator.audio.capture")

    monkeypatch.setattr(capture_mod, "_safe_render_endpoints", lambda _d: frozenset({"ep1"}))

    class _SilentActiveStream:
        def __init__(self, idx):
            self.idx = idx
            self.closed = False

        def is_active(self):
            return not self.closed

        def stop_stream(self):
            pass

        def close(self):
            self.closed = True

    opened_indices: list[int] = []
    steam_dev = {
        "index": 40,
        "name": "Speakers (Steam Streaming Microphone) [Loopback]",
        "isLoopbackDevice": True,
        "maxInputChannels": 2,
        "defaultSampleRate": 48000,
        "hostApi": 0,
    }
    headset_dev = {
        "index": 45,
        "name": "Speakers (11- AQIRYS Carina Headset) [Loopback]",
        "isLoopbackDevice": True,
        "maxInputChannels": 2,
        "defaultSampleRate": 48000,
        "hostApi": 0,
    }

    class _OpeningPyAudio(_FakePyAudioModule):
        def PyAudio(self):
            inst = super().PyAudio()

            def _open(**kwargs):
                idx = kwargs["input_device_index"]
                opened_indices.append(idx)
                return _SilentActiveStream(idx)

            inst.open = _open
            return inst

    fake_sd = _FakeSoundDevice([], default_in=-1, default_out=-1)
    fake_pa = _OpeningPyAudio([steam_dev, headset_dev], default_idx=45)
    mgr = AudioDeviceManager(reinit_delay=0.0, sd_module=fake_sd, pa_module=fake_pa)

    # 1) Silent-stall self-healing: endpoint peak is active while PortAudio sends 0 packets -> auto-reopens!
    stop = threading.Event()
    statuses: list[str] = []
    t = threading.Thread(
        target=capture,
        args=(None, None, stop, lambda _c: None, statuses.append),
        kwargs={
            "manager": mgr,
            "peak_fn": lambda _name: 0.25,
            "default_info_fn": lambda: ("Speakers (11- AQIRYS Carina Headset)", 0.25),
            "check_interval": 0.04,
            "stall_seconds": 0.05,
            "wrong_device_seconds": 10.0,
        },
        daemon=True,
    )
    t.start()
    try:
        _wait_for(lambda: len(opened_indices) >= 2)
        assert opened_indices[:2] == [45, 45]
        assert len(fake_pa.instances) >= 2
    finally:
        stop.set()
        t.join(timeout=3.0)
    assert not t.is_alive()

    # 2) Wrong pinned device + live hot-switch back to default without restarting session!
    opened_indices.clear()
    statuses.clear()
    stop2 = threading.Event()
    reconfigure = threading.Event()
    target = [DeviceSpec(steam_dev["name"], "Windows WASAPI", "loopback")]
    t2 = threading.Thread(
        target=capture,
        args=(None, None, stop2, lambda _c: None, statuses.append),
        kwargs={
            "device_name": steam_dev["name"],
            "manager": mgr,
            "target_getter": lambda: target[0],
            "reconfigure": reconfigure,
            "peak_fn": lambda _name: 0.0,
            "default_info_fn": lambda: ("Speakers (11- AQIRYS Carina Headset)", 0.30),
            "check_interval": 0.04,
            "stall_seconds": 10.0,
            "wrong_device_seconds": 0.05,
        },
        daemon=True,
    )
    t2.start()
    try:
        _wait_for(
            lambda: any(
                "No audio on Steam Streaming Microphone — sound is playing on AQIRYS Carina Headset"
                in s
                for s in statuses
            )
        )
        assert opened_indices == [40]

        # Live switch to default playback device!
        target[0] = DeviceSpec("", "Windows WASAPI", "loopback")
        reconfigure.set()
        mgr.notify_device_change()

        _wait_for(lambda: 45 in opened_indices)
        assert any("Speakers (11- AQIRYS Carina Headset) [Loopback]" in s for s in statuses)
    finally:
        stop2.set()
        t2.join(timeout=3.0)
        mgr.close()
    assert not t2.is_alive()


def test_live_switch_between_system_and_discord_never_falls_back_to_game(monkeypatch):
    import importlib

    from ryantranslator.audio.capture import CaptureTarget

    capture_mod = importlib.import_module("ryantranslator.audio.capture")
    monkeypatch.setattr(capture_mod, "supports_process_loopback", lambda: True)

    speakers = {
        "index": 45,
        "name": "Speakers (11- AQIRYS Carina Headset) [Loopback]",
        "isLoopbackDevice": True,
        "maxInputChannels": 2,
        "defaultSampleRate": 48000,
        "hostApi": 0,
    }
    fake_sd = _FakeSoundDevice([], default_in=-1, default_out=-1)
    fake_pa = _FakePyAudioModule([speakers], default_idx=45)
    mgr = AudioDeviceManager(reinit_delay=0.0, sd_module=fake_sd, pa_module=fake_pa)

    system_calls = []
    process_calls = []
    discord_crashed = threading.Event()
    discord_available = threading.Event()
    discord_available.set()

    def fake_system(audio, device, stop_ev, _on_audio):
        system_calls.append(device["name"])
        reconf = getattr(capture_mod._stream_context, "reconfigure", None)
        while not stop_ev.is_set() and not (reconf and reconf.is_set()):
            time.sleep(0.005)

    def fake_process(pid, name, stop_ev, _on_audio, on_status, *, reconfigure=None):
        process_calls.append((pid, name))
        if not discord_available.is_set():
            raise OSError(f"{name} is not running")
        on_status(f"App • {name} ({pid})")
        while not stop_ev.is_set() and not (reconfigure and reconfigure.is_set()):
            if discord_crashed.is_set():
                discord_crashed.clear()
                discord_available.clear()
                raise OSError(f"{name} exited")
            time.sleep(0.005)

    monkeypatch.setattr(capture_mod, "_system", fake_system)
    monkeypatch.setattr(capture_mod, "_process", fake_process)

    route = [CaptureTarget(mode="system")]
    reconfigure = threading.Event()
    stop = threading.Event()
    statuses: list[str] = []

    worker = threading.Thread(
        target=capture,
        args=(None, None, stop, lambda _c: None, statuses.append),
        kwargs={
            "manager": mgr,
            "poll_interval": 0.05,
            "route_getter": lambda: route[0],
            "reconfigure": reconfigure,
        },
        daemon=True,
    )
    worker.start()
    try:
        # 1) Starts on System loopback.
        _wait_for(lambda: len(system_calls) == 1)

        # 2) Live switch to Per-app loopback -> Discord.exe (no Stop/Start needed!).
        route[0] = CaptureTarget(mode="process", process_id=29996, process_name="Discord.exe")
        reconfigure.set()
        mgr.notify_device_change()
        _wait_for(lambda: any("App • Discord.exe (29996)" in s for s in statuses))
        assert len(system_calls) == 1

        # 3) If Discord exits/restarts, wait for Discord — NEVER fall back to System (game audio!).
        discord_crashed.set()
        _wait_for(lambda: any("Waiting for Discord.exe..." in s for s in statuses))
        time.sleep(0.15)
        assert len(system_calls) == 1, "Must NEVER fall back to capturing game/system audio!"

        # 4) Once Discord returns, auto-reattach cleanly.
        discord_available.set()
        _wait_for(lambda: len([s for s in statuses if "App • Discord.exe" in s]) >= 2)
        assert len(system_calls) == 1

        # 5) Switching to Per-app with no app selected prompts instead of capturing system/game.
        route[0] = CaptureTarget(mode="process", process_id=None, process_name="")
        reconfigure.set()
        mgr.notify_device_change()
        _wait_for(lambda: any("Select an application" in s for s in statuses))
        assert len(system_calls) == 1

        # 6) Live switch back to System loopback works cleanly.
        route[0] = CaptureTarget(mode="system")
        reconfigure.set()
        mgr.notify_device_change()
        _wait_for(lambda: len(system_calls) == 2)
    finally:
        stop.set()
        worker.join(timeout=3.0)
        mgr.close()
    assert not worker.is_alive()


def test_list_processes_prioritizes_active_audio_discord_root_and_ui_auto_selects(
    monkeypatch, tmp_path
):
    import importlib

    capture_mod = importlib.import_module("ryantranslator.audio.capture")

    fake_procs = [
        SimpleNamespace(pid=100, info={"ppid": 1, "name": "Discord.exe"}),  # stale root
        SimpleNamespace(pid=29996, info={"ppid": 18080, "name": "Discord.exe"}),  # real root
        SimpleNamespace(pid=31836, info={"ppid": 29996, "name": "Discord.exe"}),  # audio child
        SimpleNamespace(pid=28768, info={"ppid": 34240, "name": "stalzoner.exe"}),
    ]
    monkeypatch.setattr(capture_mod.psutil, "process_iter", lambda _attrs: fake_procs)
    monkeypatch.setattr(capture_mod, "_safe_audio_session_pids", lambda: {31836: 1, 28768: 1})

    listed = capture_mod.list_processes()
    assert listed[0] == (29996, "Discord.exe")
    assert (31836, "Discord.exe") not in listed  # child collapsed into root

    # Switching to Per-app loopback in UI auto-selects Discord.exe and hot-switches live!
    monkeypatch.setenv("APPDATA", str(tmp_path))
    app = QApplication.instance() or QApplication([])
    fake_sd = _FakeSoundDevice([], default_in=-1, default_out=-1)
    fake_pa = _FakePyAudioModule([])
    mgr = AudioDeviceManager(reinit_delay=0.0, sd_module=fake_sd, pa_module=fake_pa)
    window = Dashboard(Config(visible=False), interactive=False, audio_manager=mgr)
    window.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
    window.show()
    try:
        switched = []
        window.session = type(
            "StubSession",
            (),
            {
                "stop": threading.Event(),
                "prepare_only": False,
                "switch_capture_route": lambda self, mode, dev, pid, pname: switched.append(
                    (mode, pid, pname)
                ),
            },
        )()
        window.prefs._sources([], listed, "ok")
        app.processEvents()

        # Switch Capture mode -> Per-app loopback while live.
        idx = window.prefs.mode.findData("process")
        window.prefs.mode.setCurrentIndex(idx)
        app.processEvents()

        assert window.cfg.mode == "process"
        assert window.cfg.process_id == 29996
        assert window.cfg.process_name == "Discord.exe"
        assert switched[-1] == ("process", 29996, "Discord.exe")
        assert window.prefs.change_note.isHidden()
    finally:
        window.session = None
        window.save_timer.stop()
        window._cleanup_audio_hooks()
        window.overlay.close()
        window.hide()
        window.deleteLater()
        app.processEvents()
        mgr.close()
