"""Word-level animation in logical pixels. A new update starts at the painted pose."""

from dataclasses import dataclass, replace
from difflib import SequenceMatcher

SLOTS = ((1.0, 1.0), (0.78, 0.70), (0.62, 0.42), (0.54, 0.0))
SLIDE = 250
REVEAL = 50


def ease(value):
    return 1 - (1 - max(0, min(value, 1))) ** 3


@dataclass(frozen=True)
class Word:
    serial: int
    token: str
    x: float
    y: float
    scale: float
    opacity: float
    order: int
    source: bool = False


@dataclass
class Track:
    start: Word
    end: Word
    delay: int = 0
    duration: int = SLIDE
    retiring: bool = False

    def at(self, ms):
        if ms >= self.delay + self.duration:
            return self.end
        t = ease((ms - self.delay) / self.duration)
        a, b = self.start, self.end
        return replace(
            b,
            x=a.x + (b.x - a.x) * t,
            y=a.y + (b.y - a.y) * t,
            scale=a.scale + (b.scale - a.scale) * t,
            opacity=a.opacity + (b.opacity - a.opacity) * t,
        )


def transition(previous: list[Word], current: list[Word], active: int, advancing: bool) -> list[Track]:
    """Match by utterance and word order. Repeated words keep distinct identities."""
    tracks = []
    for serial in dict.fromkeys(w.serial for w in current + previous):
        old = [w for w in previous if w.serial == serial]
        new = [w for w in current if w.serial == serial]

        def keys(words):
            return [(w.token, w.source) for w in words]

        diff = SequenceMatcher(None, keys(old), keys(new), autojunk=False)
        fresh = 0
        for op, i, j, a, b in diff.get_opcodes():
            if op == "equal":
                tracks.extend(Track(x, y) for x, y in zip(old[i:j], new[a:b], strict=True))
                continue
            for word in old[i:j]:
                fly = advancing and not new
                end = replace(
                    word,
                    opacity=0,
                    y=word.y - (18 if fly else 1),
                    scale=word.scale * (0.90 if fly else 1),
                )
                tracks.append(Track(word, end, duration=SLIDE if fly else 95, retiring=True))
            for word in new[a:b]:
                stagger = serial == active and not word.source
                delay = fresh * 40 if stagger else 0
                # Very long bursts catch up before the next interim.
                if stagger:
                    fresh += 1
                tracks.append(
                    Track(
                        replace(word, opacity=0, y=word.y + 4), word, delay, REVEAL if stagger else SLIDE
                    )
                )
        if fresh > 19:
            for track in tracks:
                if track.end.serial == serial:
                    track.delay = round(track.delay * 19 / fresh)
    return tracks
