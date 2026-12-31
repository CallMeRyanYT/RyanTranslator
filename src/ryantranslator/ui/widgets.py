"""Compact controls and virtualized, selectable transcript rows."""

from dataclasses import dataclass
from datetime import datetime

from PySide6.QtCore import QRect, QSize, Qt, QTimer
from PySide6.QtGui import QColor, QFont, QFontMetrics, QPainter
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QStyledItemDelegate,
    QVBoxLayout,
    QWidget,
)

from .style import icon


def label(text="", kind="", wrap=False):
    result = QLabel(text)
    result.setTextFormat(Qt.TextFormat.PlainText)
    result.setObjectName(kind)
    result.setWordWrap(wrap)
    if kind in ("chip", "version"):
        result.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
    return result


def button(text, callback, glyph="", kind=""):
    result = QPushButton(text)
    result.setObjectName(kind)
    if glyph:
        result.setIcon(icon(glyph, "#FFFFFF" if kind == "primary" else "#DCDCE5"))
    result.setCursor(Qt.CursorShape.PointingHandCursor)
    result.clicked.connect(callback)
    return result


def row(*items, gap=10):
    layout = QHBoxLayout()
    layout.setSpacing(gap)
    for item in items:
        if item is None:
            layout.addStretch()
        else:
            layout.addWidget(item)
    return layout


def card(parent, stretch=0):
    panel = QFrame()
    panel.setObjectName("card")
    layout = QVBoxLayout(panel)
    layout.setContentsMargins(21, 18, 21, 18)
    layout.setSpacing(14)
    parent.addWidget(panel, stretch)
    return layout


def page(stack, scroll=True):
    content = QWidget()
    layout = QVBoxLayout(content)
    layout.setContentsMargins(0, 0, 8 if scroll else 0, 0)
    layout.setSpacing(14)
    if scroll:
        area = QScrollArea()
        area.setWidgetResizable(True)
        area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        area.setWidget(content)
        stack.addWidget(area)
    else:
        stack.addWidget(content)
    return layout


def rule():
    line = QFrame()
    line.setObjectName("rule")
    return line


class LevelMeter(QWidget):
    def __init__(self):
        super().__init__()
        self.setAccessibleName("Output audio level")
        self.setFixedHeight(21)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.value = 0.0
        self._decay = QTimer(self)
        self._decay.setSingleShot(True)
        self._decay.timeout.connect(self.reset)

    def reset(self):
        self.value = 0.0
        self.update()

    def set_level(self, value):
        latest = max(value, self.value * 0.80)
        if latest < 0.01:
            latest = 0.0
        if latest != self.value:
            self.value = latest
            self.update()
            self._decay.start(300)

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(Qt.PenStyle.NoPen)
        count = max(1, self.width() // 10)
        for i in range(count):
            edge = i * self.width() // count
            color = "#FA4067" if i < count * self.value else "#34343E"
            p.setBrush(QColor(color))
            p.drawRoundedRect(edge, 0, (i + 1) * self.width() // count - edge - 3, self.height(), 2, 2)
        p.end()


@dataclass(frozen=True)
class Entry:
    time: str
    english: str
    original: str

    def export(self):
        original = f"\n{self.original}" if self.original else ""
        return f"[{self.time}] {self.english}{original}"


class _Row(QStyledItemDelegate):
    _flags = Qt.TextFlag.TextWordWrap

    def __init__(self, view):
        super().__init__(view)
        self.view = view
        self.normal = QFont("Segoe UI")
        self.normal.setPixelSize(13)
        self.strong = QFont("Segoe UI")
        self.strong.setPixelSize(16)
        self.strong.setWeight(QFont.Weight.DemiBold)
        self.copy = icon("copy", "#A5A5B4")

    def _geometry(self, entry):
        width = max(120, self.view.viewport().width() - 136)
        height = (
            QFontMetrics(self.strong)
            .boundingRect(0, 0, width, 10000, self._flags, entry.english)
            .height()
        )
        sub = (
            QFontMetrics(self.normal)
            .boundingRect(0, 0, width, 10000, self._flags, entry.original)
            .height()
            if entry.original
            else 0
        )
        return width, height, sub

    def sizeHint(self, option, index):
        width, height, sub = self._geometry(index.data(Qt.ItemDataRole.UserRole))
        return QSize(100, height + sub + 34)

    def paint(self, painter, option, index):
        entry = index.data(Qt.ItemDataRole.UserRole)
        width, height, sub = self._geometry(entry)
        r = option.rect
        painter.save()
        painter.setClipRect(r)
        if index == self.view.currentIndex():
            painter.fillRect(r, QColor("#202027"))
        painter.translate(r.topLeft())
        painter.setPen(QColor("#292930"))
        painter.drawLine(0, r.height() - 1, r.width(), r.height() - 1)
        painter.setPen(QColor("#9D9DAC"))
        painter.setFont(self.normal)
        painter.drawText(8, 30, entry.time)
        painter.drawText(QRect(87, 18 + height, width, sub), self._flags, entry.original)
        painter.setPen(QColor("#F4F4F8"))
        painter.setFont(self.strong)
        painter.drawText(QRect(87, 12, width, height), self._flags, entry.english)
        self.copy.paint(painter, r.width() - 32, 17, 17, 17)
        painter.restore()


class History(QListWidget):
    """Bound retained text so a tray session cannot grow indefinitely."""

    def __init__(self):
        super().__init__()
        self.setAccessibleName("Transcript history")
        self.setItemDelegate(_Row(self))
        self.setVerticalScrollMode(QListWidget.ScrollMode.ScrollPerPixel)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setMouseTracking(True)
        self.setMinimumHeight(150)
        self.empty = QWidget(self.viewport())
        empty_layout = QVBoxLayout(self.empty)
        empty_layout.addStretch()
        symbol = label()
        symbol.setPixmap(icon("text", "#F34B70").pixmap(42))
        for element in (
            symbol,
            label("Waiting for speech", "title"),
            label("Start live translation to see the transcript here.", "sub"),
        ):
            element.setAlignment(Qt.AlignmentFlag.AlignCenter)
            empty_layout.addWidget(element)
        empty_layout.addStretch()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.empty.setGeometry(self.viewport().rect())
        self.scheduleDelayedItemsLayout()

    def add(self, english: str, original: str, key=None):
        self.empty.hide()
        bar = self.verticalScrollBar()
        follow = bar.maximum() - bar.value() < 40
        if self.count() >= 1000:
            self.takeItem(0)
        entry = Entry(datetime.now().strftime("%H:%M:%S"), english, original)
        item = QListWidgetItem(english)
        item.setData(Qt.ItemDataRole.UserRole, entry)
        item.setData(Qt.ItemDataRole.UserRole + 1, key)
        self.addItem(item)
        if follow:
            self.scrollToBottom()

    def refine(self, key, english):
        for index in range(self.count() - 1, max(-1, self.count() - 10), -1):
            item = self.item(index)
            if item.data(Qt.ItemDataRole.UserRole + 1) == key:
                old = item.data(Qt.ItemDataRole.UserRole)
                item.setText(english)
                item.setData(Qt.ItemDataRole.UserRole, Entry(old.time, english, old.original))
                break

    def clear(self):
        super().clear()
        self.empty.show()

    def mouseMoveEvent(self, event):
        point = event.position().toPoint()
        copy = self.itemAt(point) and point.x() >= self.viewport().width() - 45
        self.viewport().setCursor(
            Qt.CursorShape.PointingHandCursor if copy else Qt.CursorShape.ArrowCursor
        )
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        point = event.position().toPoint()
        item = self.itemAt(point)
        if item and point.x() >= self.viewport().width() - 45:
            self._copy(item)
        super().mouseReleaseEvent(event)

    def keyPressEvent(self, event):
        if event.modifiers() == Qt.KeyboardModifier.ControlModifier and event.key() == Qt.Key.Key_C:
            if self.currentItem():
                self._copy(self.currentItem())
            return
        super().keyPressEvent(event)

    def _copy(self, item):
        from PySide6.QtGui import QCursor
        from PySide6.QtWidgets import QToolTip

        QApplication.clipboard().setText(item.text())
        QToolTip.showText(QCursor.pos(), "Copied English line", self, QRect(), 1000)

    def export(self):
        return (
            "\n\n".join(
                self.item(i).data(Qt.ItemDataRole.UserRole).export() for i in range(self.count())
            )
            + "\n"
        )
