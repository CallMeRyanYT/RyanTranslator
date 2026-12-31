"""Latest-only audio mailbox and timestamp-based LocalAgreement-2."""

import re
from dataclasses import dataclass
from threading import Condition

from ryantranslator.audio.signal import RATE

TICK = 0.384
OVERLAP = 0.6


class SpeechQueue:
    """The reader takes one fresh snapshot, never a queue of old decodes."""

    def __init__(self):
        self.ready = Condition()
        self.latest = None
        self.key = None
        self.end = 0.0

    def put(self, generation, item):
        with self.ready:
            self.latest = (generation, item)
            if self._due():
                self.ready.notify()

    def _due(self):
        if self.latest is None:
            return False
        generation, item = self.latest
        return item.final or (generation, item.id) != self.key or item.end - self.end >= TICK - 1e-6

    def take(self):
        with self.ready:
            if not self.ready.wait_for(self._due, 0.1):
                return None
            generation, item = self.latest
            self.key = (generation, item.id)
            self.end = item.end
            self.latest = None
            return generation, item

    def clear(self):
        with self.ready:
            self.key = self.latest = None
            self.ready.notify_all()


@dataclass(frozen=True, slots=True)
class Word:
    text: str
    start: float
    end: float

    @property
    def key(self):
        return re.sub(r"[^\w]", "", self.text.casefold().replace("ё", "е"))


@dataclass(frozen=True, slots=True)
class Line:
    serial: int
    text: str
    final: bool
    confirmed: str


def join(words):
    return " ".join(w.text.strip() for w in words).strip()


class Agreement:
    """All timestamps except Whisper's own word offsets are on the capture sample clock."""

    def __init__(self):
        self.serial = 1
        self.reset()

    def reset(self):
        self.previous = []
        self.stable = []
        self.recent = []
        self.boundary = 0.0
        self.last_preview = ""

    def window(self, item):
        # Keep enough context to recognize the join, even after a one-word tick.
        offset = max(
            0,
            min(
                len(item.audio) - round(0.8 * RATE), round((self.boundary - OVERLAP - item.start) * RATE)
            ),
        )
        return item.start + offset / RATE, item.audio[offset:]

    def _finish(self, lines):
        text = join(self.stable)
        if text or self.last_preview:
            lines.append(Line(self.serial, text, True, text))
            self.serial += 1
        self.last_preview = ""
        self.stable = []

    def finish(self):
        lines = []
        self.stable.extend(self.previous)
        self._finish(lines)
        self.reset()
        return lines

    def update(self, words, origin, end, final=False, drafts=True, rejected=False):
        lines = []
        if rejected:
            # Never promote a rejected draft. A prior confirmed prefix is still valid.
            self._finish(lines)
            self.reset()
            self.boundary = end
            return lines
        current = [
            Word(w.text.strip(), origin + w.start, min(end, origin + w.end))
            for w in words
            if w.text.strip() and origin + w.start < end and origin + w.end > self.boundary + 0.025
        ]
        if final and not current and not words:
            return self.finish()
        # Re-decoding the overlap can move a word end by a few frames.
        for n in range(min(len(self.recent), len(current)), 0, -1):
            if current[n - 1].end <= self.boundary + 0.18 and [w.key for w in current[:n]] == [
                w.key for w in self.recent[-n:]
            ]:
                current = current[n:]
                break
        count = 0
        for old, new in zip(self.previous, current, strict=False):
            if old.key != new.key or abs(old.start - new.start) > 0.65:
                break
            count += 1
        if final:
            count = len(current)
        elif end - origin >= 5.5:
            # In sustained disagreement seal the oldest words before they fall off the ring.
            count = max(count, sum(w.end < end - 3.5 for w in current))
            self.boundary = max(self.boundary, end - 3.5)
        for word in current[:count]:
            self.boundary = max(self.boundary, word.end)
            self.recent = (self.recent + [word])[-8:]
            self.stable.append(word)
            if (
                len(self.stable) >= 9
                or word.end - self.stable[0].start >= 3.2
                or word.text.endswith((".", "!", "?", "…"))
            ):
                self._finish(lines)
        self.previous = current[count:]
        if final:
            self._finish(lines)
            self.reset()
        else:
            confirmed = join(self.stable)
            preview = join(self.stable + self.previous) if drafts else confirmed
            if preview and preview != self.last_preview:
                lines.append(Line(self.serial, preview, False, confirmed))
                self.last_preview = preview
        return lines
