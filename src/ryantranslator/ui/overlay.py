"""Frameless, focus-free subtitle window. Everything here runs on the Qt thread."""

from __future__ import annotations

import ctypes
import logging
import math
from ctypes import wintypes
from dataclasses import dataclass, replace
from time import monotonic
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

from .captions import SubtitleQueue, _wrap
from .motion import REVEAL, SLIDE, SLOTS, Track, Word, ease, transition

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
        self._rows = []
        self._outgoing = []
        self._cache = {}
        self._tracks: list[Track] = []
        self._box = self._prior_box = (0, 0)
        self._enter = _animation(self, SLIDE)
        self._enter.setEasingCurve(QEasingCurve.Type.Linear)
        self._enter.finished.connect(self._settle)
        self._fade = _animation(self, 360)
        self._fade.finished.connect(self.clear)
        self._silence = QTimer(self)
        self._silence.setSingleShot(True)
        self._silence.timeout.connect(self._fade.start)
        self._expiry = QTimer(self, singleShot=True)
        self._expiry.timeout.connect(self._expire)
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
        self._italic = self._normal
        self._source = _font(max(13, round(config.font_size * 0.67)), bold=False)
        metrics = QFontMetricsF(self._normal)
        self._row_height = math.ceil(metrics.height()) + 2 * config.outline + 5
        self._baseline = metrics.ascent() + config.outline + 2
        self._source_height = math.ceil(QFontMetricsF(self._source).height()) + 10
        self._base_height = (
            2 * (_BORDER + _PAD)
            + _HEADER
            + math.ceil(self._row_height * (2 + sum(scale for scale, _ in SLOTS[1 : config.max_lines])))
            + (self._source_height if config.show_original else 0)
        )
        self.setFixedHeight(self._base_height)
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

    def push(self, english: str, original: str = "", final: bool = True, utterance=None):
        if self._sample:
            self.clear()
        replacing = self._queue.partial is not None
        if self._queue.push(english, original, final, utterance):
            self._fade.stop()
            self._silence.start()
            self._schedule_expiry()
            self._layout(enter=True, replacing=replacing)

    def refine(self, utterance, english, original) -> bool:
        if self._queue.refine(utterance, english, original):
            self._fade.stop()
            self._silence.start()
            self._schedule_expiry()
            self._layout(enter=True, replacing=True)
            return True
        return False

    def _schedule_expiry(self):
        older = self._queue.stack(4)[1:]
        if older:
            wait = older[-1].touched + self._config.fade_seconds - monotonic()
            self._expiry.start(max(1, math.ceil(wait * 1000)))
        else:
            self._expiry.stop()

    def _expire(self):
        if self._queue.expire(monotonic() - self._config.fade_seconds):
            self._layout(enter=True, replacing=True)
        self._schedule_expiry()

    def discard_partial(self):
        if self._queue.partial:
            self._queue.partial = None
            self._schedule_expiry()
            self._layout(enter=True, replacing=True)

    def clear(self):
        self._silence.stop()
        self._expiry.stop()
        self._fade.stop()
        self._sample = False
        self._queue.clear()
        self._layout()

    def preview(self):
        self.clear()
        self.push("(Russian) I can hear you loud and clear.", "Я тебя отлично слышу.")
        self._sample = True

    def _time(self):
        return (
            self._enter.currentTime()
            if self._enter.state() == QAbstractAnimation.State.Running
            else self._enter.duration()
        )

    def _box_at(self, ms):
        t = ease(ms / SLIDE)
        return tuple(a + (b - a) * t for a, b in zip(self._prior_box, self._box, strict=True))

    def _settle(self):
        self._tracks = [Track(t.end, t.end) for t in self._tracks if not t.retiring and t.end.opacity]
        self._outgoing.clear()
        self._prior_box = self._box
        keep = {(t.end.token, t.end.source) for t in self._tracks}
        self._cache = {k: v for k, v in self._cache.items() if k in keep}
        self.update()

    def _layout(self, *, enter: bool = False, replacing: bool = False):
        config = self._config
        ms = self._time()
        previous = []
        unfinished = {}
        retiring = []
        for t in self._tracks:
            painted = t.at(ms)
            if t.retiring:
                if painted.opacity and ms < t.duration:
                    retiring.append(Track(painted, t.end, duration=t.duration - ms, retiring=True))
                continue
            previous.append(painted)
            if t.duration < SLIDE and ms < t.delay + t.duration:
                unfinished[id(painted)] = t
        old_starts = {
            t.end.serial: t.end
            for t in self._tracks
            if not t.retiring and not t.end.order and not t.end.source
        }
        self._prior_box = self._box_at(ms)
        self._enter.stop()
        width = self.width() - 2 * (_BORDER + 26 + config.outline)
        metrics = QFontMetricsF(self._normal)
        stack = self._queue.stack(config.max_lines)
        self._shift = 0 if replacing else self._row_height
        self._rows = []
        self._original = None
        words = []
        y = 0.0
        widest = 0
        if config.show_original and stack and stack[0].original:
            small = QFontMetricsF(self._source)
            text = small.elidedText(stack[0].original, Qt.TextElideMode.ElideRight, width)
            self._original = text
            words.append(
                Word(
                    stack[0].serial, text, 0, -self._source_height + small.ascent() + 3, 1, 0.84, 0, True
                )
            )
            y -= self._source_height
            widest = small.horizontalAdvance(text)

        for age, caption in enumerate(stack):
            scale, opacity = SLOTS[age]
            if not opacity:
                continue
            lines = _wrap(caption.english, self._normal, width / scale)
            if age and len(lines) > 1:
                lines = [metrics.elidedText(caption.english, Qt.TextElideMode.ElideRight, width / scale)]
            # Keep long utterances inside the actual desktop while preserving all normal wraps.
            available = self.screen().availableGeometry().height() if self.screen() else 1080
            reserve = sum(s for s, a in SLOTS[age + 1 : len(stack)] if a) * self._row_height
            capacity = max(1, int((available - 126 + y - reserve) / (scale * self._row_height)))
            if len(lines) > capacity:
                lines = lines[-capacity:]
                lines[0] = metrics.elidedText(
                    "… " + lines[0], Qt.TextElideMode.ElideRight, width / scale
                )
            self._rows[0:0] = lines
            y -= len(lines) * scale * self._row_height
            order = 0
            for line_index, line in enumerate(lines):
                tokens = line.split()
                widths = [metrics.horizontalAdvance(t) for t in tokens]
                space = metrics.horizontalAdvance(" ")
                line_width = (sum(widths) + max(0, len(tokens) - 1) * space) * scale
                widest = max(widest, line_width)
                x = -line_width / 2
                # Keep an unchanged prefix at its original screen coordinates while
                # there is room. Never pin the shared "(Russian)" tag off-center.
                first = old_starts.get(caption.serial)
                if (
                    not age
                    and not line_index
                    and first
                    and tokens
                    and first.token == tokens[0]
                    and first.token != "(Russian)"
                ):
                    x = max(-width / 2, min(first.x - widths[0] / 2, width / 2 - line_width))
                    widest = max(widest, 2 * max(-x, x + line_width))
                baseline = y + (line_index * self._row_height + self._baseline) * scale
                for token, advance in zip(tokens, widths, strict=True):
                    words.append(
                        Word(
                            caption.serial,
                            token,
                            x + advance * scale / 2,
                            baseline,
                            scale,
                            opacity,
                            order,
                        )
                    )
                    order += 1
                    x += (advance + space) * scale
        self._box = (widest + 44 + 2 * config.outline, -y + 2 * _PAD)
        if not previous:
            self._prior_box = self._box
        goal = max(self._base_height, math.ceil(self._box[1] + 2 * _BORDER + _HEADER + 32))
        if goal > self.height() or not words:
            anchor = self.geometry().bottom() + 1
            self.setFixedHeight(goal)
            self.move(self.x(), anchor - goal)
        if words and self.screen() and not self._drag:
            bounds = self.screen().availableGeometry()
            top = max(bounds.top(), min(self.y(), bounds.bottom() + 1 - self.height()))
            if self.y() != top:
                self.move(self.x(), top)
        if not enter:
            self._cache.clear()
        if enter:
            self._tracks = transition(previous, words, stack[0].serial if stack else -1, not replacing)
            # A revision can arrive before all the original words have appeared.
            pending = 0
            for t in self._tracks:
                prior = unfinished.get(id(t.start))
                if prior and not t.retiring and t.end.scale == prior.end.scale:
                    t.delay = max(0, prior.delay - ms)
                    t.duration = max(1, prior.duration - max(0, ms - prior.delay))
                    pending = max(pending, t.delay + 40)
                elif pending and t.duration == REVEAL and not t.retiring:
                    t.delay += pending
            self._tracks.extend(retiring)
        else:
            self._tracks = [Track(w, w) for w in words]
        self._outgoing = [t for t in self._tracks if t.retiring]
        ratio = self.devicePixelRatioF()
        for t in self._tracks:
            w = t.end
            key = (w.token, w.source)
            if key not in self._cache:
                self._cache[key] = _raster(
                    w.token,
                    self._source if w.source else self._normal,
                    "#D7DAE3" if w.source else config.text_color,
                    min(2, config.outline) if w.source else config.outline,
                    ratio,
                )
        if enter and self._tracks:
            self._enter.setDuration(max(SLIDE, max(t.delay + t.duration for t in self._tracks)))
            self._enter.start()
        else:
            self._settle()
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
        ms = self._time()
        fade = (
            1.0 - self._fade.currentValue()
            if self._fade.state() == QAbstractAnimation.State.Running
            else 1.0
        )
        width, height = self._box_at(ms)
        bottom = self.height() - _BORDER
        pill = QRectF((self.width() - width) / 2, bottom - height, width, height)
        p.save()
        p.setOpacity(fade)
        p.setBrush(QColor(5, 5, 9, round(self._config.opacity * 2.55)))
        p.setPen(Qt.PenStyle.NoPen)
        p.drawRoundedRect(pill, 17, 17)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        # Use the full transparent window for ascending words, never clip to the pill.
        for track in self._tracks:
            word = track.at(ms)
            if word.opacity <= 0:
                continue
            p.save()
            p.setOpacity(fade * word.opacity)
            p.translate(self.width() / 2 + word.x, bottom - _PAD + word.y)
            p.scale(word.scale, word.scale)
            self._cache[word.token, word.source].draw(p, 0, 0)
            p.restore()
        p.restore()
        return pill

    def paintEvent(self, event):
        with QPainter(self) as painter:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            if not self._config.locked:
                self._draw_frame(painter)
            pill = self._draw_captions(painter) if self._tracks else None
            if self._config.show_dot and self._status in _STATUS:
                painter.setBrush(QColor(_STATUS[self._status]))
                painter.setPen(QPen(QColor(10, 10, 14, 165), 2))
                dot = (
                    QPointF(pill.left() + 12, pill.center().y())
                    if pill
                    else QPointF(self.width() / 2, self.height() - 24)
                )
                painter.drawEllipse(dot, 4.5, 4.5)
