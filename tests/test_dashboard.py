import ctypes
import time
from ctypes import wintypes
from threading import Event
from unittest.mock import Mock

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from ryantranslator import ai, audio
from ryantranslator.ai import engine as inference
from ryantranslator.config import Config
from ryantranslator.core.hotkeys import MASTER, Hotkeys
from ryantranslator.ui.dashboard import Dashboard


@pytest.fixture
def dashboard(monkeypatch, tmp_path):
    monkeypatch.setenv("APPDATA", str(tmp_path))
    app = QApplication.instance() or QApplication([])
    window = Dashboard(Config(visible=False), interactive=False)
    window.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
    window.show()
    app.processEvents()
    yield window
    window.save_timer.stop()
    if window.session:
        window.session.cancel()
        window.session.thread.join(timeout=3)
    window.overlay.close()
    window.hide()
    window.deleteLater()
    app.processEvents()


def wait_for(condition, timeout=5):
    deadline = time.monotonic() + timeout
    while not condition():
        QApplication.processEvents()
        if time.monotonic() >= deadline:
            pytest.fail("Timed out waiting for dashboard signal")
        time.sleep(0.005)


def test_tab_selection_and_safe_device_restore(dashboard):
    w = dashboard
    for index, tab in enumerate(w.tabs):
        tab.click()
        assert w.stack.currentIndex() == index
    prefs = w.prefs
    w.cfg.process_name = "Discord.exe"
    w.cfg.process_id = 8
    prefs._sources([(3, "Headphones")], [(8, "unrelated.exe"), (22, "Discord.exe")], "OK")
    assert prefs.process_box.currentData() == 22
    prefs.mode.setCurrentIndex(1)
    assert prefs.process_box.isEnabled()
    prefs.preset.setCurrentIndex(5)
    assert w.cfg.preset == "large-v3-russian" and prefs.translator.isEnabled()
    prefs.preset.setCurrentIndex(0)
    assert w.cfg.preset == "gigaam_rnnt" and not prefs.context.isHidden()
    prefs.context.setCurrentIndex(2)
    assert w.cfg.future_context_ms == 640
    prefs.all_russian.click()
    assert w.cfg.all_russian and w.all_russian.isChecked()
    w.all_russian.click()
    assert not prefs.all_russian.isChecked()


def test_final_only_transcript_and_clean_shutdown(dashboard, monkeypatch):
    w = dashboard
    w.cfg.preset = "large-v3-turbo"
    w.cfg.overlay.live_drafts = True
    closed = Event()
    captured = Event()

    class Engine:
        device = "CPU"

        def __init__(self, cfg, progress, stop, glossary):
            self.config = cfg
            self.translator = Mock()
            self.speech = Mock()
            progress("Loaded", 100)

        def decode_window(self, samples, stop, stream_id, clock, all_russian):
            from ryantranslator.ai.stream_stt import Word
            from ryantranslator.ai.stt import DecodeMetrics

            return (Word("Привет!", 0, 0.3),), DecodeMetrics(stt_ms=21)

        def translate(self, utterance, final, stop):
            return ai.Result("Hello!" if final else "Hel", "Привет!", "ru", 21, 14, True)

        def close(self):
            closed.set()

    class Segmenter:
        def __init__(self, *args):
            self.part = 0

        def reset(self):
            self.part = 0

        def feed(self, frame):
            self.part += 1
            return [audio.Utterance(1, frame, self.part == 2, end=0.8 + self.part * 0.1)]

    def capture(device, process, stop, receive, status, **kwargs):
        status("System • Headphones")
        frame = np.ones(512, dtype=np.float32)
        receive(frame)
        captured.wait(3)
        receive(frame)
        stop.wait(5)

    monkeypatch.setattr(inference, "Engine", Engine)
    monkeypatch.setattr(audio, "Segmenter", Segmenter)
    monkeypatch.setattr(audio, "capture", capture)
    w.action.click()
    job = w.session
    wait_for(lambda: "21ms" in w.latency.text())
    assert w.history.count() == 0
    captured.set()
    wait_for(lambda: w.history.count() == 1)
    assert "Hello!\nПривет!" in w.history.export()
    assert "(Russian) Hello!" in w.history.export()
    w._caption(job.generation - 1, 1, ai.Result("Late speech", "", "ru", 1, 1, True), "final")
    assert w.history.count() == 1
    w.action.click()
    assert job.stop.is_set()
    assert w.overlay._queue.latest is None and w.meter.value == 0
    wait_for(lambda: w.session is None)
    job.thread.join(1)
    assert not closed.is_set() and not job.thread.is_alive()
    assert w.pool.users == 0
    w.unload_setting(True)
    wait_for(closed.is_set)
    assert not any(thread.is_alive() for thread in job._workers)
    w.clear_button.click()
    assert not w.history.count() and not w.export_button.isEnabled()


def test_hotkey_dispatch_and_unregister(dashboard):
    calls = []
    keys = Hotkeys(
        QApplication.instance(), dashboard, (lambda: calls.append(1), lambda: None, lambda: None)
    )
    try:
        # Running v1 may own Ctrl+Shift+T. Exercise master dispatch independently.
        registered = keys.set_master("Ctrl+Shift+F22", lambda: calls.append(1))
        assert registered or ord("T") in keys.bound
        msg = wintypes.MSG()
        msg.hWnd = int(dashboard.winId())
        msg.message = 0x0312
        msg.wParam = MASTER if registered else ord("T")
        assert keys.nativeEventFilter(b"windows_generic_MSG", ctypes.addressof(msg)) == (True, 0)
        assert calls == [1]
    finally:
        keys.close()
    assert not keys.bound
