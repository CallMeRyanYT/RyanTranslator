"""Small, focus-free controls for use over borderless games."""

from PySide6.QtCore import QEasingCurve, QPoint, QPropertyAnimation, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QIcon, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QApplication, QLabel, QLineEdit, QWidget

FLAGS = (
    Qt.WindowType.Tool
    | Qt.WindowType.FramelessWindowHint
    | Qt.WindowType.WindowStaysOnTopHint
    | Qt.WindowType.WindowDoesNotAcceptFocus
    | Qt.WindowType.NoDropShadowWindowHint
)


def tray_icon(live):
    pix = QPixmap(64, 64)
    pix.fill(Qt.GlobalColor.transparent)
    with QPainter(pix) as p:
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(Qt.PenStyle.NoPen)
        if live:
            p.setBrush(QColor(248, 61, 92, 85))
            p.drawEllipse(0, 0, 64, 64)
        p.setBrush(QColor("#E11D48" if live else "#53535F"))
        p.drawRoundedRect(5, 5, 54, 54, 17, 17)
        pen = QPen(QColor("#FFFFFF" if live else "#C2C2C9"), 5)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        p.setPen(pen)
        for i, h in enumerate((5, 12, 17, 9, 5)):
            x = 14 + 9 * i
            p.drawLine(x, 32 - h, x, 32 + h)
    return QIcon(pix)


class Toast(QLabel):
    def __init__(self, offset=32):
        super().__init__(None, FLAGS | Qt.WindowType.WindowTransparentForInput)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setTextFormat(Qt.TextFormat.PlainText)
        self.offset = offset
        self.timer = QTimer(self, singleShot=True)
        self.fade = QPropertyAnimation(self, b"windowOpacity")
        self.fade.setDuration(230)
        self.fade.setStartValue(1.0)
        self.fade.setEndValue(0.0)
        self.fade.setEasingCurve(QEasingCurve.Type.OutCubic)
        self.timer.timeout.connect(self.fade.start)
        self.fade.finished.connect(self.hide)

    def present(self, text, active=True, ms=0):
        self.timer.stop()
        self.fade.stop()
        if not text:
            self.hide()
            return
        color = "#E11D48" if active else "#393943"
        self.setStyleSheet(
            "QLabel { background: "
            + color
            + "; color:white; font-weight:650; padding:10px 20px; border-radius:17px; }"
        )
        self.setWindowOpacity(1)
        self.setText(text)
        self.setWordWrap(len(text) > 55)
        self.setMaximumWidth(620)
        self.adjustSize()
        area = QApplication.primaryScreen().availableGeometry()
        self.move(area.center().x() - self.width() // 2, area.y() + self.offset)
        self.show()
        if ms:
            self.timer.start(max(1, ms - self.fade.duration()))


class Pill(QWidget):
    clicked = Signal()
    moved = Signal(int, int)

    def __init__(self, cfg):
        super().__init__(None, FLAGS)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setToolTip("Click to toggle subtitles  ·  Drag to move  ·  Right dot shows mic status")
        self.setFixedSize(108, 36)
        self.start = None
        self.live = self.mic = False
        if (
            cfg.pill_x is not None
            and cfg.pill_y is not None
            and QApplication.screenAt(QPoint(cfg.pill_x + 54, cfg.pill_y + 18))
        ):
            self.move(cfg.pill_x, cfg.pill_y)
        else:
            area = QApplication.primaryScreen().availableGeometry()
            self.move(area.right() - self.width() - 20, area.top() + 22)

    def sync(self, live, mic):
        self.live, self.mic = live, mic
        self.update()

    def mousePressEvent(self, e):
        if e.button() == Qt.MouseButton.LeftButton:
            self.start = e.globalPosition().toPoint(), self.pos()
            self.dragging = False

    def mouseMoveEvent(self, e):
        if self.start:
            delta = e.globalPosition().toPoint() - self.start[0]
            if self.dragging or delta.manhattanLength() > 4:
                self.dragging = True
                self.move(self.start[1] + delta)

    def mouseReleaseEvent(self, e):
        if self.start:
            if self.dragging:
                self.moved.emit(self.x(), self.y())
            else:
                self.clicked.emit()
            self.start = None

    def paintEvent(self, e):
        with QPainter(self) as p:
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            p.setPen(QColor("#E11D48" if self.live else "#474754"))
            p.setBrush(QColor(15, 15, 21, 218))
            p.drawRoundedRect(1, 1, 106, 34, 17, 17)
            p.setPen(QColor("#F6F6FA"))
            f = p.font()
            f.setBold(True)
            p.setFont(f)
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "LIVE" if self.live else "OFF")
            p.setPen(QColor("#F94570" if self.live else "#A3A3AF"))
            p.setBrush(QColor("#F94570") if self.live else Qt.BrushStyle.NoBrush)
            p.drawEllipse(15, 14, 8, 8)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor("#45E7AB" if self.mic else "#50505B"))
            p.drawEllipse(86, 15, 6, 6)


class TypeBar(QLineEdit):
    submitted = Signal(str)
    dismissed = Signal()

    def __init__(self):
        super().__init__()
        self.setWindowFlags(
            Qt.WindowType.Tool | Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint
        )
        self.setPlaceholderText("Speak to VC   •   English or /ru Привет     ↵ send     Esc cancel")
        self.setMaxLength(350)
        self.setStyleSheet(
            "QLineEdit { background:#141419; color:white; border:2px solid #E11D48; padding:12px 18px; font: 16px 'Segoe UI'; selection-background-color:#E11D48; }"
        )
        self.returnPressed.connect(self.send)

    def present(self):
        from PySide6.QtGui import QCursor

        screen = QApplication.screenAt(QCursor.pos()) or QApplication.primaryScreen()
        area = screen.availableGeometry()
        self.resize(min(640, area.width() - 20), 60)
        self.move(area.center().x() - self.width() // 2, area.bottom() - 150)
        self.clear()
        self.show()
        self.raise_()
        self.activateWindow()
        self.setFocus()

    def hideEvent(self, event):
        self.dismissed.emit()
        super().hideEvent(event)

    def send(self):
        text = self.text().strip()
        self.hide()
        self.clear()
        if text:
            self.submitted.emit(text)

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Escape:
            self.hide()
            self.clear()
            return
        super().keyPressEvent(event)
