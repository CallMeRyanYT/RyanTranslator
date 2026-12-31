from dataclasses import replace
from threading import Event
from types import SimpleNamespace

import pytest
from PySide6.QtWidgets import QApplication, QSystemTrayIcon

from ryantranslator.ai import Result
from ryantranslator.config import Config, OverlayConfig
from ryantranslator.core.hotkeys import shortcut
from ryantranslator.ui.captions import SubtitleQueue
from ryantranslator.ui.dashboard import Dashboard
from ryantranslator.ui.hud import tray_icon
from ryantranslator.ui.motion import SLIDE, SLOTS, Word, transition
from ryantranslator.ui.overlay import Overlay


def words(sentence):
    return [Word(3, w, i * 15, 5, 1.0, 1.0, i) for i, w in enumerate(sentence.split())]


def test_stable_prefix_repeated_words_and_corrected_suffix():
    old = words("go go right")
    new = words("go go left now")
    tracks = transition(old, new, 3, False)
    assert [t.at(0) for t in tracks[:2]] == old[:2]
    outgoing, left, now = tracks[2:]
    assert outgoing.retiring and outgoing.end.opacity == 0 and outgoing.at(30).opacity > 0
    assert left.delay == 0 and now.delay == 40 and now.duration == 50
    assert left.start.y - left.end.y == 4
    assert now.at(32).opacity == 0 and now.at(65).opacity == pytest.approx(0.875)
    assert now.at(90) == new[-1]


def test_eviction_and_out_cubic_slot_changes():
    assert SLOTS[:3] == ((1, 1), (0.78, 0.70), (0.62, 0.42)) and SLOTS[3][1] == 0
    a = words("Hello")[0]
    b = replace(a, scale=0.78, opacity=0.70, y=-35)
    track = transition([a], [b], 4, True)[0]
    assert track.at(SLIDE // 2).y == pytest.approx(-30.0)
    assert track.at(SLIDE) == b
    evicted = transition([b], [], 6, True)[0]
    assert evicted.retiring and evicted.duration == 250 and evicted.end.y < b.y
    assert evicted.at(250).opacity == 0


def test_late_translation_updates_own_slot_or_expires():
    q = SubtitleQueue()
    for i in range(6):
        q.push(str(i), "", True, (1, i))
    assert [c.english for c in q.stack(4)] == ["5", "4", "3", "2"]
    assert not q.refine((1, 0), "stale", "")
    before = q.stack(4)[2]
    assert q.refine((1, 3), "better", "")
    assert q.stack(4)[2] == replace(before, english="better")
    assert q.latest.english == "5"
    assert q.expire(q.stack(4)[2].touched)
    assert not q.refine((1, 3), "late", "")


def test_font_extremes_keep_all_glyphs_inside_window():
    app = QApplication.instance() or QApplication([])
    for size in (16, 30, 64):
        w = Overlay(OverlayConfig(width=530, font_size=size, outline=8, show_original=True))
        for i in range(5):
            w.push(f"(Russian) Ágý — Jump! {i} " + "going up " * 4, "Ещё раз, бро.")
            for ms in (45, 130, w._enter.duration()):
                w._enter.setCurrentTime(ms)
                for t in w._tracks:
                    word = t.at(ms)
                    if word.opacity <= 0:
                        continue
                    glyph = w._cache[word.token, word.source]
                    top = w.height() - 24 + word.y + glyph.top * word.scale
                    bottom = top + glyph.image.deviceIndependentSize().height() * word.scale
                    assert top >= 0 and bottom <= w.height()
        w.close()
        w.deleteLater()
    app.processEvents()


def test_ui_rejects_stale_interims_and_keeps_english_translation_label(monkeypatch, tmp_path):
    monkeypatch.setenv("APPDATA", str(tmp_path))
    app = QApplication.instance() or QApplication([])
    w = Dashboard(Config(visible=False), interactive=False)
    job = SimpleNamespace(stop=Event(), generation=5, config=w.cfg, prepare_only=False)
    job.cancel = job.stop.set
    w.session = job
    result = Result("Hey", "Привет", "ru", 5, 2, True)
    w._caption(5, 2, result, "pending")
    w._caption(5, 3, replace(result, english="Hello"), "interim")
    w._caption(5, 2, replace(result, english="Too late"), "interim")
    w._caption(5, 2, replace(result, english="Hey there"), "final")
    assert w.overlay._queue.latest.english == "(Russian) Hello"
    assert w.overlay._queue.stack(3)[1].english == "(Russian) Hey there"
    assert w.history.count() == 1
    w._tray_activated(QSystemTrayIcon.ActivationReason.Trigger)
    assert job.stop.is_set() and w.overlay._queue.latest is None
    assert not w.action.isChecked() and not w.pill.live
    w.session = None
    w.deleteLater()
    app.processEvents()


def test_shortcuts_and_tray():
    app = QApplication.instance() or QApplication([])
    assert shortcut("F9") == (0x4000, 120)
    assert shortcut("Ctrl+Shift+Z") == (0x4006, ord("Z"))
    with pytest.raises(ValueError):
        shortcut("")
    for live in [False, True]:
        assert not tray_icon(live).pixmap(32, 32).isNull()
    app.processEvents()


def test_fast_final_keeps_unrevealed_words_on_their_original_clock():
    app = QApplication.instance() or QApplication([])
    w = Overlay(OverlayConfig(width=850))
    w.push("We are going", final=False)
    w._enter.setCurrentTime(25)
    first = w._tracks[0].at(25)
    w.push("We are going left", final=True)
    assert w._tracks[0].at(0).opacity == first.opacity and w._tracks[0].start.x == w._tracks[0].end.x
    assert w._tracks[1].delay == 15 and w._tracks[2].delay == 55
    assert w._tracks[3].delay >= 95
    w.clear()
    w.close()
    w.deleteLater()
    app.processEvents()


def test_smooth_final_only_mode_skips_flickering_interims_and_pending(monkeypatch, tmp_path):
    import time

    import numpy as np

    from ryantranslator import ai, audio
    from ryantranslator.core.pipeline import Session

    monkeypatch.setenv("APPDATA", str(tmp_path))
    app = QApplication.instance() or QApplication([])
    emitted = []

    class _FakeEngine:
        device = "CUDA"

        def __init__(self):
            self.config = Config()
            self.speech = SimpleNamespace(warm=lambda stop: None)
            self.translator = SimpleNamespace(
                context=SimpleNamespace(clear=lambda: None), remember=lambda *_: None
            )

        def decode_window(self, samples, stop, stream_id, clock, all_russian):
            from ryantranslator.ai.stream_stt import Word
            from ryantranslator.ai.stt import DecodeMetrics

            return (Word("Привет!", 0, 0.3),), DecodeMetrics(stt_ms=21)

        def translate(self, utterance, final, stop):
            return ai.Result("Cover me!" if final else "Draft!", utterance[0], "ru", 120, 90, False)

    class _FakePool:
        def acquire(self, *args):
            return _FakeEngine()

        def release(self, *args):
            pass

    class _FakeSegmenter:
        def __init__(self, *args):
            self.n = 0

        def reset(self):
            self.n = 0

        def feed(self, frame):
            self.n += 1
            if self.n <= 3:
                return [audio.Utterance(1, frame, False, end=0.8)]
            if self.n == 4:
                return [audio.Utterance(1, frame, True, end=0.9)]
            return []

    def fake_capture(device, process, stop, receive, status, **kwargs):
        status("System • Speakers")
        frame = np.ones(512, dtype=np.float32)
        for _ in range(4):
            receive(frame)
            time.sleep(0.01)
        stop.wait(2.0)

    monkeypatch.setattr(audio, "Segmenter", _FakeSegmenter)
    monkeypatch.setattr(audio, "capture", fake_capture)

    cfg = Config(preset="large-v3-turbo")
    cfg.overlay.live_drafts = False
    assert cfg.overlay.live_drafts is False and cfg.overlay.max_lines == 2
    session = Session(cfg, prepare_only=False, pool=_FakePool())
    session.caption.connect(
        lambda gen, sid, res, phase: emitted.append((sid, phase, res.english if res else None))
    )
    session.thread.start()
    try:
        deadline = time.monotonic() + 3.0
        while not emitted:
            app.processEvents()
            assert time.monotonic() < deadline
            time.sleep(0.01)
        time.sleep(0.05)
        app.processEvents()
    finally:
        session.cancel()
        session.thread.join(timeout=3.0)

    # Zero interim/pending rewrites — only ONE crisp final subtitle is emitted!
    assert emitted == [(1, "final", "Cover me!")]


def test_russian_prefix_stays_centered_and_upper_slot_refines_cleanly(monkeypatch, tmp_path):
    monkeypatch.setenv("APPDATA", str(tmp_path))
    app = QApplication.instance() or QApplication([])
    w = Overlay(OverlayConfig(width=850, max_lines=2))
    try:
        w.push("(Russian) Hey", final=False, utterance=(1, 1))
        w.push("(Russian) Hey bro come push mid with me right now", final=True, utterance=(1, 1))
        # Words on the expanded "(Russian)" line must be symmetrically centered around x=0.
        active = [t.end for t in w._tracks if not t.retiring and not t.end.source]
        left_edge = min(word.x - w._cache[word.token, False].width / 2 for word in active)
        right_edge = max(word.x + w._cache[word.token, False].width / 2 for word in active)
        assert abs(left_edge + right_edge) < 2.0

        # Roll utterance (1, 1) up into the faded upper slot, then refine it cleanly.
        w.push("(Russian) Second line", final=True, utterance=(1, 2))
        assert w.refine((1, 1), "(Russian) Better accurate line", "Лучше")
        assert w._queue.stack(2)[1].english == "(Russian) Better accurate line"
        assert w._silence.isActive()
    finally:
        w.clear()
        w.close()
        w.deleteLater()
        app.processEvents()
