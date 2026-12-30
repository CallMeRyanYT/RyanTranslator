"""A small, bounded display queue. The transcript owns the long-term history."""

from collections import deque
from dataclasses import dataclass
from time import monotonic

from PySide6.QtCore import Qt
from PySide6.QtGui import QFont, QFontMetricsF, QTextLayout, QTextOption


@dataclass(frozen=True)
class Caption:
    english: str
    original: str
    final: bool
    serial: int
    touched: float
    utterance: tuple[int, int] | None = None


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
        self.serial = 0

    @property
    def latest(self) -> Caption | None:
        return self.partial or (self._finals[-1] if self._finals else None)

    def push(self, english: str, original: str, final: bool, utterance=None) -> bool:
        english = " ".join(english.split())
        if not english:
            return False
        if self.partial is None:
            self.serial += 1
        caption = Caption(
            english, " ".join(original.split()), final, self.serial, monotonic(), utterance
        )
        if final:
            self.partial = None
            self._finals.append(caption)
        else:
            self.partial = caption
        return True

    def refine(self, utterance, english, original):
        """Replace only the originating preview, even after it moved into history."""
        english = " ".join(english.split())
        original = " ".join(original.split())
        if not english:
            return False
        for i, caption in enumerate(self._finals):
            if caption.utterance == utterance:
                if caption.english == english and caption.original == original:
                    return False
                self._finals[i] = Caption(
                    english, original, True, caption.serial, caption.touched, utterance
                )
                return True
        if self.partial is not None and self.partial.utterance == utterance:
            caption = self.partial
            if caption.english == english and caption.original == original:
                return False
            self.partial = Caption(
                english, original, False, caption.serial, caption.touched, utterance
            )
            return True
        return False

    def stack(self, limit: int) -> list[Caption]:
        recent = list(self._finals)
        if self.partial:
            recent.append(self.partial)
        return recent[::-1][:limit]

    def expire(self, cutoff: float) -> bool:
        changed = False
        while self._finals and self._finals[0].touched <= cutoff:
            self._finals.popleft()
            changed = True
        if self.partial and self.partial.touched <= cutoff:
            self.partial = None
            changed = True
        return changed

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
