"""Frameless, focus-free subtitle window. Everything here runs on the Qt thread."""

from __future__ import annotations

import ctypes
import logging
import math
from ctypes import wintypes
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from PySide6.QtCore import (
    QAbstractAnimation,
    QEasingCurve,
    QEvent,
    QPoint,
    QPointF,
    QRect,
    QRectF,
    Qt,
    QTimer,
    QVariantAnimation,
    Signal,
)
from PySide6.QtGui import (
    QColor,
    QFont,
    QFontMetricsF,
    QGuiApplication,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QScreen,
)
from PySide6.QtWidgets import QWidget

from .captions import SubtitleQueue

if TYPE_CHECKING:
    from ryantranslator.config import OverlayConfig


_STATUS = {"listening": "#41D69E", "translating": "#FB4268", "paused": "#F0B552"}
_MIN_WIDTH = 300
_RESIZE_ZONE = 18
_BORDER = 12
_HEADER = 24
_PAD = 12


def _win32_click_through(hwnd: int, locked: bool) -> None:
    """Change only the relevant extended styles. Qt owns the layered pixel data."""
    api = ctypes.WinDLL("user32", use_last_error=True)
    get_style = api.GetWindowLongPtrW
    get_style.argtypes = [wintypes.HWND, ctypes.c_int]
    get_style.restype = ctypes.c_ssize_t
    set_style = api.SetWindowLongPtrW
    set_style.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_ssize_t]
    set_style.restype = ctypes.c_ssize_t
    refresh = api.SetWindowPos
    refresh.argtypes = [wintypes.HWND, wintypes.HWND, *[ctypes.c_int] * 4, wintypes.UINT]
    refresh.restype = wintypes.BOOL

    ex_style, layered, transparent = -20, 0x80000, 0x20
    ctypes.set_last_error(0)
    current = get_style(hwnd, ex_style)
    if not current and ctypes.get_last_error():
        raise ctypes.WinError(ctypes.get_last_error())
    desired = current | layered
    desired = desired | transparent if locked else desired & ~transparent
    if current == desired:
        return
    ctypes.set_last_error(0)
    if not set_style(hwnd, ex_style, desired) and ctypes.get_last_error():
        raise ctypes.WinError(ctypes.get_last_error())
    # FRAMECHANGED | NOACTIVATE | NOZORDER | NOMOVE | NOSIZE
    if not refresh(hwnd, None, 0, 0, 0, 0, 0x20 | 0x10 | 0x04 | 0x02 | 0x01):
        raise ctypes.WinError(ctypes.get_last_error())


def _font(size: int, *, italic: bool = False, bold: bool = True) -> QFont:
    font = QFont("Segoe UI")
    font.setPixelSize(size)
    font.setWeight(QFont.Weight.DemiBold if bold else QFont.Weight.Normal)
    font.setItalic(italic)
    return font


@dataclass
class _Glyphs:
    image: QPixmap
    top: int
    width: float

    def draw(self, painter: QPainter, center: float, baseline: float):
        x = center - self.image.deviceIndependentSize().width() / 2
        painter.drawPixmap(QPointF(x, baseline + self.top), self.image)


def _raster(text: str, font: QFont, color: str, outline: int, ratio: float) -> _Glyphs:
    """Shape at native DPI, then expand the alpha mask into a rounded outline."""
    path = QPainterPath()
    path.addText(QPointF(), font, text)
    bounds = path.boundingRect().toAlignedRect()
    pad = outline + 3
    canvas = bounds.adjusted(-pad, -pad, pad, pad)
    path.translate(-canvas.x(), -canvas.y())
    mask = QPixmap(math.ceil(canvas.width() * ratio), math.ceil(canvas.height() * ratio))
    mask.setDevicePixelRatio(ratio)
    mask.fill(Qt.GlobalColor.transparent)
    with QPainter(mask) as p:
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillPath(path, Qt.GlobalColor.black)
    image = QPixmap(mask.size())
    image.setDevicePixelRatio(ratio)
    image.fill(Qt.GlobalColor.transparent)
    with QPainter(image) as p:
        p.setOpacity(0.7)
        p.drawPixmap(0, 2, mask)
        p.setOpacity(0.95)
        for radius in range(outline, 0, -2):
            for i in range(8 * radius):
                angle = math.tau * i / (8 * radius)
                p.drawPixmap(QPointF(radius * math.cos(angle), radius * math.sin(angle)), mask)
        with QPainter(mask) as ink:
            ink.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceIn)
            ink.fillRect(mask.rect(), QColor(color))
        p.setOpacity(1.0)
        p.drawPixmap(0, 0, mask)
    return _Glyphs(image, canvas.top(), bounds.width())


def _animation(parent: QWidget, duration: int) -> QVariantAnimation:
    animation = QVariantAnimation(parent)
    animation.setDuration(duration)
    animation.setEasingCurve(QEasingCurve.Type.OutCubic)
    animation.setStartValue(0.0)
    animation.setEndValue(1.0)
    animation.valueChanged.connect(parent.update)
    return animation


def _progress(animation: QVariantAnimation) -> float:
    if animation.state() == QAbstractAnimation.State.Running:
        return animation.currentValue()
    return 1.0


class Overlay(QWidget):
    geometry_changed = Signal(int, int, int)

    def __init__(self, config: OverlayConfig):
        super().__init__(
            None,
            Qt.WindowType.Tool
            | Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.WindowDoesNotAcceptFocus
            | Qt.WindowType.NoDropShadowWindowHint,
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.setWindowTitle("RyanTranslator • Subtitles")
        self.setMinimumWidth(_MIN_WIDTH)
        self.setMouseTracking(True)
        self._drag: tuple[str, QPoint, QRect] | None = None
        self._status = "idle"
        self._sample = False
        self._queue = SubtitleQueue()
        self._rows: list[tuple[_Glyphs, bool]] = []
        self._outgoing: list[tuple[_Glyphs, bool]] = []
        self._cache: dict[tuple, _Glyphs] = {}
        self._latest_count = 0
        self._enter = _animation(self, 185)
        self._fade = _animation(self, 420)
        self._fade.finished.connect(self.clear)
        self._silence = QTimer(self)
        self._silence.setSingleShot(True)
        self._silence.timeout.connect(self._fade.start)
        self.apply_config(config)
        for screen in QGuiApplication.screens():
            self._watch_screen(screen)
        app = QGuiApplication.instance()
        app.screenAdded.connect(self._watch_screen)
        app.screenAdded.connect(self._screen_changed)
        app.screenRemoved.connect(self._screen_changed)

    def _watch_screen(self, screen: QScreen):
        screen.availableGeometryChanged.connect(self._screen_changed)

    def _screen_changed(self):
        self._restore_position()
        self._layout()

    def event(self, event):
        result = super().event(event)
        if event.type() == QEvent.Type.DevicePixelRatioChange and hasattr(self, "_config"):
            self._layout()
        return result

    def apply_config(self, config: OverlayConfig):
        self._config = replace(config)
        self._normal = _font(config.font_size)
        self._italic = _font(config.font_size, italic=True)
        self._source = _font(max(13, round(config.font_size * 0.67)), bold=False)
        metrics = QFontMetricsF(self._normal)
        self._row_height = math.ceil(metrics.height()) + config.outline
        self._baseline = metrics.ascent() + config.outline / 2
        self._source_height = math.ceil(QFontMetricsF(self._source).height()) + 4
        height = 2 * (_BORDER + _PAD) + _HEADER + self._row_height * config.max_lines
        if config.show_original:
            height += self._source_height
        self.setFixedHeight(height)
        self._silence.setInterval(round(config.fade_seconds * 1000))
        self._restore_position()
        self.set_locked(config.locked)
        self._layout()

    def set_locked(self, locked: bool):
        self._config.locked = locked
        self._drag = None
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, locked)
        flag = Qt.WindowType.WindowTransparentForInput
        if bool(self.windowFlags() & flag) != locked:
            visible, geometry = self.isVisible(), self.geometry()
            self.setWindowFlag(flag, locked)
            self.setGeometry(geometry)
            if visible:
                self.show()
        elif self.isVisible():
            self._sync_native()
        self.setCursor(Qt.CursorShape.ArrowCursor if locked else Qt.CursorShape.OpenHandCursor)
        self.update()

    def showEvent(self, event):
        super().showEvent(event)
        self._sync_native()

    def _sync_native(self):
        if QGuiApplication.platformName() == "windows":
            try:
                _win32_click_through(int(self.winId()), self._config.locked)
            except OSError:
                # Qt's WindowTransparentForInput remains in effect.
                logging.exception("Failed to synchronize native overlay styles")

    def _restore_position(self):
        config = self._config
        if config.x is not None and config.y is not None:
            saved = QRect(config.x, config.y, config.width, self.height())
            # A valid layout may span monitors with different vertical origins.
            anchor = QPoint(saved.center().x(), saved.bottom() - _BORDER - _PAD)
            if QGuiApplication.screenAt(anchor):
                self.setGeometry(saved)
                return
            for screen in QGuiApplication.screens():
                bounds = screen.geometry()
                intersection = saved.intersected(bounds)
                if intersection.width() >= 100 and intersection.height() >= 40:
                    if saved.bottom() > bounds.bottom():
                        saved.moveBottom(bounds.bottom())
                    self.setGeometry(saved)
                    return
        self._bottom_center(config.width)

    def _bottom_center(self, width: int):
        area = QGuiApplication.primaryScreen().availableGeometry()
        width = min(width, max(_MIN_WIDTH, area.width() - 40))
        x = area.left() + (area.width() - width) // 2
        y = max(area.top(), area.bottom() + 1 - self.height() - round(area.height() * 0.065))
        self.setGeometry(x, y, width, self.height())

    def _remember_position(self):
        self._config.x, self._config.y, self._config.width = self.x(), self.y(), self.width()
        self.geometry_changed.emit(self.x(), self.y(), self.width())

    def reset_position(self):
        self._bottom_center(self.width())
        self._remember_position()
        self._layout()

    def _hit(self, x: float) -> str:
        if x < _RESIZE_ZONE:
            return "left"
        if x > self.width() - _RESIZE_ZONE:
            return "right"
        return "move"

    def mousePressEvent(self, event: QMouseEvent):
        if not self._config.locked and event.button() == Qt.MouseButton.LeftButton:
            mode = self._hit(event.position().x())
            self._drag = mode, event.globalPosition().toPoint(), self.geometry()
            if mode == "move":
                self.setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()

    def mouseMoveEvent(self, event: QMouseEvent):
        if self._config.locked:
            return
        if not self._drag:
            edge = self._hit(event.position().x()) != "move"
            self.setCursor(Qt.CursorShape.SizeHorCursor if edge else Qt.CursorShape.OpenHandCursor)
            return
        mode, start, bounds = self._drag
        delta = event.globalPosition().toPoint() - start
        if mode == "move":
            self.move(bounds.topLeft() + delta)
        else:
            change = delta.x() if mode == "right" else -delta.x()
            width = min(32000, max(_MIN_WIDTH, bounds.width() + change))
            x = bounds.right() + 1 - width if mode == "left" else bounds.x()
            self.setGeometry(x, bounds.y(), width, bounds.height())
            self._layout()
        event.accept()

    def mouseReleaseEvent(self, event: QMouseEvent):
        if self._drag and event.button() == Qt.MouseButton.LeftButton:
            self._drag = None
            self.setCursor(Qt.CursorShape.OpenHandCursor)
            self._remember_position()
            event.accept()

    def set_status(self, status: str):
        self._status = status
        if self._config.show_dot:
            self.update()

    def push(self, english: str, original: str = "", final: bool = True):
        if self._sample:
            self.clear()
        replacing = self._queue.partial is not None
        if self._queue.push(english, original, final):
            self._fade.stop()
            self._silence.start()
            self._layout(enter=True, replacing=replacing)

    def discard_partial(self):
        if self._queue.partial:
            self._queue.partial = None
            self._layout()

    def clear(self):
        self._silence.stop()
        self._fade.stop()
        self._sample = False
        self._queue.clear()
        self._layout()

    def preview(self):
        self.clear()
        self.push("I can hear you loud and clear.", "Я тебя отлично слышу.")
        self._sample = True

    def _layout(self, *, enter: bool = False, replacing: bool = False):
        """Shape text once per edit or resize, never in the animation loop."""
        self._enter.stop()
        config = self._config
        width = self.width() - 2 * (_BORDER + 26 + config.outline)
        rows, count = self._queue.format(self._normal, self._italic, width, config.max_lines)
        added = max(0, count - self._latest_count) if replacing else count
        self._latest_count = count
        self._shift = self._row_height * added if self._rows else 8
        displaced = max(0, len(self._rows) + added - len(rows))
        self._outgoing = self._rows[:displaced] if enter else []
        previous, self._cache = self._cache, {}

        ratio = self.devicePixelRatioF()

        def glyphs(text, font, color, outline):
            key = text, font.toString(), color, outline, ratio
            self._cache[key] = previous.get(key) or _raster(text, font, color, outline, ratio)
            return self._cache[key]

        self._rows = [
            (
                glyphs(
                    row.text,
                    self._normal if row.final else self._italic,
                    config.text_color,
                    config.outline,
                ),
                row.final,
            )
            for row in rows
        ]
        self._original = None
        if config.show_original and (last := self._queue.latest) and last.original:
            text = QFontMetricsF(self._source).elidedText(
                last.original, Qt.TextElideMode.ElideRight, width
            )
            self._original = glyphs(text, self._source, "#CCCDD5", min(2, config.outline))
        if enter and added:
            self._enter.start()
        self.update()

    def _draw_frame(self, painter: QPainter):
        # A nonzero alpha across the whole frame makes empty areas draggable on Win32.
        painter.setPen(QPen(QColor("#E11D48"), 1.5))
        painter.setBrush(QColor(11, 11, 14, 130))
        painter.drawRoundedRect(QRectF(self.rect()).adjusted(1, 1, -1, -1), 14, 14)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#FB4268"))
        for x in (6, self.width() - 10):
            painter.drawRoundedRect(QRectF(x, self.height() / 2 - 13, 4, 26), 2, 2)
        painter.drawRoundedRect(QRectF(self.width() / 2 - 18, 9, 36, 3), 1.5, 1.5)
        if not self._rows:
            painter.setPen(QColor("#FAFAFC"))
            painter.setFont(_font(13))
            painter.drawText(
                self.rect(), Qt.AlignmentFlag.AlignCenter, "Drag to move  ·  Pull edges to resize"
            )

    def _draw_captions(self, p: QPainter) -> QRectF:
        config = self._config
        fade = 1.0
        if self._fade.state() == QAbstractAnimation.State.Running:
            fade -= self._fade.currentValue()
        progress = _progress(self._enter)
        offset = (1.0 - progress) * self._shift
        rows = self._outgoing + self._rows if progress < 1 else self._rows
        original_height = self._source_height if self._original else 0
        height = len(self._rows) * self._row_height + original_height + 2 * _PAD
        bottom = self.height() - _BORDER
        width = max(glyphs.width for glyphs, _ in rows)
        if self._original:
            width = max(width, self._original.width)
        width += 44 + 2 * config.outline
        pill = QRectF((self.width() - width) / 2, bottom - height, width, height)
        p.save()
        p.setOpacity(fade)
        p.setBrush(QColor(5, 5, 9, round(config.opacity * 2.55)))
        p.setPen(Qt.PenStyle.NoPen)
        p.drawRoundedRect(pill, 17, 17)
        end = bottom - _PAD - original_height
        # During upward motion the incoming English row slides in behind the
        # source line. Keep its glyphs out of the Russian line's space.
        p.setClipRect(pill.adjusted(0, 0, 0, -original_height - _PAD + 3) if original_height else pill)
        y = end - len(rows) * self._row_height + self._baseline + offset
        for index, (glyphs, final) in enumerate(rows):
            opacity = 1 if final else 0.76
            if index < len(rows) - len(self._rows):
                opacity *= 1 - progress
            elif index >= len(rows) - self._latest_count:
                opacity *= progress
            p.setOpacity(fade * opacity)
            glyphs.draw(p, self.width() / 2, y)
            y += self._row_height
        if self._original:
            p.setClipRect(pill)
            p.setOpacity(fade * progress)
            y = end + 3 + QFontMetricsF(self._source).ascent()
            self._original.draw(p, self.width() / 2, y)
        p.restore()
        return pill

    def paintEvent(self, event):
        with QPainter(self) as painter:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            if not self._config.locked:
                self._draw_frame(painter)
            pill = self._draw_captions(painter) if self._rows else None
            if self._config.show_dot and self._status in _STATUS:
                painter.setBrush(QColor(_STATUS[self._status]))
                painter.setPen(QPen(QColor(10, 10, 14, 165), 2))
                dot = (
                    QPointF(pill.left() + 12, pill.center().y())
                    if pill
                    else QPointF(self.width() / 2, self.height() - 24)
                )
                painter.drawEllipse(dot, 4.5, 4.5)
