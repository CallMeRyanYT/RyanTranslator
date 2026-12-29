import ctypes
import time
from ctypes import wintypes
from threading import Event

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from ryantranslator import ai, audio
from ryantranslator.config import Config
from ryantranslator.core.hotkeys import Hotkeys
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
    prefs.preset.setCurrentIndex(2)
    prefs.direct.click()
    assert w.cfg.use_direct and not prefs.translator.isEnabled()
    prefs.preset.setCurrentIndex(0)
    assert not w.cfg.use_direct and prefs.translator.isEnabled()
    prefs.source.setCurrentIndex(1)
    assert prefs.hide_english.isEnabled()
    assert w.cfg.source == "auto"


def test_final_only_transcript_and_clean_shutdown(dashboard, monkeypatch):
    w = dashboard
    closed = Event()
    allow_final = Event()
    captured = Event()

    class Engine:
        device = "CPU"

        def __init__(self, *args):
            self.stop = args[-1]
            args[-2]("Loaded", 100)

        def recognize(self, samples, final):
            if final:
                allow_final.wait(3)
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
            return [audio.Utterance(1, frame, self.part == 2)]

    def capture(device, process, stop, receive, status, **kwargs):
        status("System • Headphones")
        frame = np.ones(512, dtype=np.float32)
        receive(frame)
        captured.wait(3)
        receive(frame)
        stop.wait(5)

    monkeypatch.setattr(ai, "Engine", Engine)
    monkeypatch.setattr(audio, "Segmenter", Segmenter)
    monkeypatch.setattr(audio, "capture", capture)
    w.action.click()
    job = w.session
    wait_for(lambda: "21ms" in w.latency.text())
    assert w.history.count() == 0
    captured.set()
    allow_final.set()
    wait_for(lambda: w.history.count() == 1)
    assert "Hello!\nПривет!" in w.history.export()
    w.pause_button.click()
    assert job.paused.is_set()
    w.pause_button.click()
    assert not job.paused.is_set()
    w._caption(job.generation - 1, ai.Result("Late speech", "", "ru", 1, 1, True), True)
    assert w.history.count() == 1
    w.action.click()
    wait_for(lambda: w.session is None)
    job.thread.join(1)
    assert closed.is_set() and not job.thread.is_alive()
    assert not any(thread.is_alive() for thread in job._workers)
    w.clear_button.click()
    assert not w.history.count() and not w.export_button.isEnabled()


def test_hotkey_dispatch_and_unregister(dashboard):
    calls = []
    keys = Hotkeys(
        QApplication.instance(), dashboard, (lambda: calls.append(1), lambda: None, lambda: None)
    )
    try:
        if ord("T") not in keys.bound:
            pytest.skip("Ctrl+Shift+T already in use")
        msg = wintypes.MSG()
        msg.hWnd = int(dashboard.winId())
        msg.message = 0x0312
        msg.wParam = ord("T")
        assert keys.nativeEventFilter(b"windows_generic_MSG", ctypes.addressof(msg)) == (True, 0)
        assert calls == [1]
    finally:
        keys.close()
    assert not keys.bound
