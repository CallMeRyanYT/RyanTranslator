import ctypes
from ctypes import wintypes
from dataclasses import replace

import pytest
from PySide6.QtCore import QEvent, QPoint, Qt
from PySide6.QtGui import QFont, QFontMetricsF, QMouseEvent
from PySide6.QtWidgets import QApplication

from ryantranslator.config import OverlayConfig
from ryantranslator.ui.captions import Row, SubtitleQueue
from ryantranslator.ui.overlay import Overlay


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def overlay(app):
    widget = Overlay(OverlayConfig(width=600))
    yield widget
    widget.clear()
    widget.close()
    widget.deleteLater()
    app.processEvents()


def test_only_one_provisional_row_and_no_duplicate_when_finalized(app):
    queue = SubtitleQueue()
    normal = QFont("Segoe UI", 14)
    italic = QFont(normal)
    italic.setItalic(True)
    for i in range(7):
        queue.push(str(i), "", True)
    queue.push("partial", "", False)
    queue.push("   second\n draft    ", "   второй   вариант ", False)
    assert queue.latest.original == "второй вариант"
    assert queue.format(normal, italic, 500, 2) == ([Row("6", True), Row("second draft", False)], 1)
    queue.push("final", "готово", True)
    assert not queue.push("    ", "", False)
    assert queue.partial is None
    assert queue.format(normal, italic, 500, 4) == (
        [Row(text, True) for text in ["4", "5", "6", "final"]],
        1,
    )
    queue.clear()
    assert queue.latest is None


def test_wrapping_respects_visual_line_cap_and_unicode(app):
    queue = SubtitleQueue()
    font = QFont("Segoe UI", 16)
    metrics = QFontMetricsF(font)
    queue.push("🚀 Alpha bravo", "", True)
    width = int(metrics.horizontalAdvance("🚀 Alpha")) + 4
    rows, count = queue.format(font, font, width, 4)
    assert [row.text for row in rows] == ["🚀 Alpha", "bravo"]
    assert count == 2
    queue.push("word " * 14 + "X" * 30 + " end", "", False)
    for limit in range(1, 5):
        rows, count = queue.format(font, font, width, limit)
        assert len(rows) == count == limit
        assert rows[-1].text.endswith("end")
        assert all(not row.final for row in rows)
        assert all(metrics.horizontalAdvance(row.text) <= width + 1 for row in rows)


def test_sample_replaced_and_filtered_partial_restores_final(overlay):
    overlay.preview()
    overlay.push("first")
    overlay.push("a draft", "черновик", False)
    overlay.discard_partial()
    assert len(overlay._rows) == 1
    assert overlay._queue.latest.english == "first"
    overlay.discard_partial()
    assert overlay._queue.latest.english == "first"


def test_roll_only_for_new_speech_and_reflow_for_style_changes(overlay):
    config = OverlayConfig(width=500, max_lines=1, show_original=False)
    overlay.apply_config(config)
    overlay.push("First", "Первый")
    overlay.push("Second", "Второй", False)
    assert len(overlay._outgoing) == len(overlay._rows) == 1
    assert overlay._shift == overlay._row_height
    overlay.push("Second!", "Второй!")
    assert overlay._shift == 0
    assert overlay._original is None
    overlay.apply_config(replace(config, max_lines=2, show_original=True))
    assert len(overlay._rows) == 2
    assert overlay._original is not None


def test_clear_fade_and_new_caption_draw(overlay):
    overlay.apply_config(OverlayConfig(width=600, show_original=True, opacity=95))
    overlay.preview()
    assert overlay._original is not None
    overlay._enter.setCurrentTime(overlay._enter.duration())
    before = overlay.grab().toImage()
    center = QPoint(before.width() // 2, before.height() - round(24 * before.devicePixelRatio()))
    assert before.pixelColor(center).alpha() > 0
    overlay._silence.timeout.emit()
    overlay._fade.setCurrentTime(overlay._fade.duration())
    assert not overlay._rows
    assert overlay.grab().toImage().pixelColor(center).alpha() == 0
    overlay.push("Visible again")
    overlay._enter.setCurrentTime(overlay._enter.duration())
    assert overlay.grab().toImage().pixelColor(center).alpha() > 0


def _drag(widget, start, offset):
    # Deliver a drag through Qt without moving the user's real cursor.
    left, none = Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton
    origin = widget.mapToGlobal(start)
    for kind, global_pos, button, held in (
        (QEvent.Type.MouseButtonPress, origin, left, left),
        (QEvent.Type.MouseMove, origin + offset, none, left),
        (QEvent.Type.MouseButtonRelease, origin + offset, left, none),
    ):
        local = widget.mapFromGlobal(global_pos)
        event = QMouseEvent(kind, local, global_pos, button, held, Qt.KeyboardModifier.NoModifier)
        QApplication.sendEvent(widget, event)


def test_mouse_move_resize_geometry_and_reset(app, overlay):
    changes = []
    overlay.geometry_changed.connect(lambda *args: changes.append(args))
    overlay.set_locked(False)
    overlay.show()
    app.processEvents()
    assert not overlay.testAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
    start = overlay.geometry()
    center = overlay.rect().center()
    delta = QPoint(21, -28)
    _drag(overlay, center, delta)
    assert overlay.geometry() == start.translated(delta)
    edge = QPoint(5, center.y())
    _drag(overlay, edge, QPoint(40, 0))
    assert overlay.width() == start.width() - 40
    assert overlay.geometry().right() == start.right() + delta.x()
    assert changes[-1] == (overlay.x(), overlay.y(), overlay.width())
    left = overlay.x()
    _drag(overlay, QPoint(overlay.width() - 6, center.y()), QPoint(-550, 0))
    assert overlay.x() == left
    assert overlay.width() == overlay.minimumWidth()
    moved = overlay.geometry()
    overlay.set_locked(True)
    assert overlay.isVisible() and overlay.geometry() == moved
    overlay.reset_position()
    assert changes[-1] == (overlay.x(), overlay.y(), overlay.width())
    assert (
        abs(overlay.geometry().center().x() - app.primaryScreen().availableGeometry().center().x()) <= 1
    )


def test_restore_valid_and_disconnected_screen_positions(app, overlay):
    area = app.primaryScreen().availableGeometry()
    config = OverlayConfig(x=area.x() + 10, y=area.y() + 10, width=412)
    overlay.apply_config(config)
    assert overlay.pos() == QPoint(config.x, config.y)
    assert overlay.width() == config.width
    overlay.apply_config(replace(config, x=-95000, y=90000))
    assert area.contains(overlay.geometry().center())


def test_native_lock_toggle_survives_hide_show(app, overlay):
    if app.platformName() != "windows":
        pytest.skip("requires a Windows display")
    get_style = ctypes.WinDLL("user32").GetWindowLongPtrW
    get_style.argtypes = [wintypes.HWND, ctypes.c_int]
    get_style.restype = ctypes.c_ssize_t
    overlay.show()
    for locked in (True, False, True):
        overlay.set_locked(locked)
        overlay.hide()
        overlay.show()
        app.processEvents()
        style = get_style(int(overlay.winId()), -20)
        assert style & 0x80000  # WS_EX_LAYERED
        assert bool(style & 0x20) == locked  # WS_EX_TRANSPARENT
