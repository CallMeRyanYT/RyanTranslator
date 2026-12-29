"""A small, bounded display queue. The transcript owns the long-term history."""

from collections import deque
from dataclasses import dataclass

from PySide6.QtCore import Qt
from PySide6.QtGui import QFont, QFontMetricsF, QTextLayout, QTextOption


@dataclass(frozen=True)
class Caption:
    english: str
    original: str
    final: bool


@dataclass(frozen=True)
class Row:
    text: str
    final: bool


def _wrap(text: str, font: QFont, width: float) -> list[str]:
    """Let Qt choose break points, including within very long unspaced words."""
    layout = QTextLayout(text, font)
    options = QTextOption()
    options.setWrapMode(QTextOption.WrapMode.WrapAtWordBoundaryOrAnywhere)
    layout.setTextOption(options)
    # Qt indexes UTF-16 code units. Python indexes code points, e.g. one per emoji.
    encoded = text.encode("utf-16-le")
    rows = []
    layout.beginLayout()
    while (line := layout.createLine()).isValid():
        line.setLineWidth(width)
        start = 2 * line.textStart()
        end = start + 2 * line.textLength()
        rows.append(encoded[start:end].decode("utf-16-le").strip())
    layout.endLayout()
    # Avoid a single orphaned word taking up an entire second line. Stop as
    # soon as moving another whole word would make the wider line wider.
    if len(rows) == 2 and " ".join(rows) == text:
        measure = QFontMetricsF(font).horizontalAdvance
        while " " in rows[0]:
            first, _, word = rows[0].rpartition(" ")
            second = word + " " + rows[1]
            if measure(second) >= measure(rows[0]):
                break
            rows = [first, second]
    return rows


class SubtitleQueue:
    """Retain up to four finals while a single interim translation is revised."""

    def __init__(self):
        self._finals: deque[Caption] = deque(maxlen=4)
        self.partial: Caption | None = None

    @property
    def latest(self) -> Caption | None:
        return self.partial or (self._finals[-1] if self._finals else None)

    def push(self, english: str, original: str, final: bool) -> bool:
        english = " ".join(english.split())
        if not english:
            return False
        caption = Caption(english, " ".join(original.split()), final)
        if final:
            self.partial = None
            self._finals.append(caption)
        else:
            self.partial = caption
        return True

    def clear(self):
        self.partial = None
        self._finals.clear()

    def format(self, normal: QFont, italic: QFont, width: int, limit: int) -> tuple[list[Row], int]:
        """Return visible English rows and the number in the latest utterance."""
        visible = []
        latest_count = 0
        captions = list(self._finals)
        if self.partial:
            captions.append(self.partial)
        for caption in reversed(captions):
            font = normal if caption.final else italic
            remaining = limit - len(visible)
            if remaining == 1:
                rows = [
                    QFontMetricsF(font).elidedText(caption.english, Qt.TextElideMode.ElideLeft, width)
                ]
            else:
                rows = _wrap(caption.english, font, width)
                if len(rows) > remaining:
                    rows = rows[-remaining:]
                    rows[0] = QFontMetricsF(font).elidedText(
                        "… " + rows[0], Qt.TextElideMode.ElideLeft, width
                    )
            if not visible:
                latest_count = len(rows)
            visible[:0] = [Row(text, caption.final) for text in rows]
            if len(visible) == limit:
                break
        return visible, latest_count
