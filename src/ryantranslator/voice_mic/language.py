"""Pronunciation and display helpers shared by both translation directions."""

import json
import re
from pathlib import Path

from ryantranslator.config import data_dir


class Names:
    def __init__(self, path=None):
        self.path = path or data_dir() / "nicknames.json"
        try:
            data = json.loads(self.path.read_text(encoding="utf-8-sig"))
            if not isinstance(data, dict) or not all(
                isinstance(v, str) and k and v for k, v in data.items()
            ):
                raise ValueError
        except (OSError, ValueError):
            data = json.loads(
                (Path(__file__).resolve().parents[1] / "config/nicknames.json").read_text(
                    encoding="utf-8-sig"
                )
            )
        self.words = data

    def edit(self, term, meaning):
        term = term.strip()
        if not term or (meaning is not None and not meaning.strip()):
            raise ValueError("Enter a name and its pronunciation.")
        words = {k: v for k, v in self.words.items() if k.casefold() != term.casefold()}
        if meaning:
            if meaning.strip().casefold() in {v.casefold() for v in words.values()}:
                raise ValueError("That pronunciation already belongs to another friend.")
            words[term] = meaning.strip()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(words, ensure_ascii=False, indent=2), encoding="utf8")
        tmp.replace(self.path)
        self.words = words

    def replace(self, text, outgoing=True):
        pairs = self.words.items()
        lookup = {(a if outgoing else b).casefold(): b if outgoing else a for a, b in pairs}
        if not lookup:
            return text
        keys = "|".join(map(re.escape, sorted(lookup, key=len, reverse=True)))
        return re.sub(
            r"(?<!\w)(?:" + keys + r")(?!\w)", lambda m: lookup[m.group().casefold()], text, flags=re.I
        )


_letters = dict(
    zip(
        "абвгдеёжзийклмнопрстуфхцчшщъыьэюя",
        [
            "a",
            "b",
            "v",
            "g",
            "d",
            "e",
            "yo",
            "zh",
            "z",
            "i",
            "y",
            "k",
            "l",
            "m",
            "n",
            "o",
            "p",
            "r",
            "s",
            "t",
            "u",
            "f",
            "kh",
            "ts",
            "ch",
            "sh",
            "shch",
            "",
            "y",
            "",
            "e",
            "yu",
            "ya",
        ],
        strict=True,
    )
)


def phonetic(text):
    split = re.sub(
        r"([аеёиоуыэюя][бвгджзклмнпрстфхцчшщйь]*?)(?=[бвгджзклмнпрстфхцчшщ][аеёиоуыэюя])",
        r"\1-",
        text,
        flags=re.I,
    )
    return "".join(
        _letters.get(c.lower(), c).capitalize() if c.isupper() else _letters.get(c, c) for c in split
    )
