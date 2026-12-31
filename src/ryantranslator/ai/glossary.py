import json
import re
from pathlib import Path
from threading import RLock

from ryantranslator.config import data_dir

BUILTIN = Path(__file__).resolve().parents[1] / "config" / "slang_glossary.json"
_PLACEHOLDER_RE = re.compile(r"\bQZX\s*(\d+)\s*Q\b", re.IGNORECASE)


class Glossary:
    def __init__(self, path=None):
        from ryantranslator.voice_mic.language import Names

        self.names = Names(path.with_name("nicknames.json") if path else None)
        self.path = path or data_dir() / "slang_glossary.json"
        self.lock = RLock()
        self.base = json.loads(BUILTIN.read_text(encoding="utf8"))
        self.edits = {}
        try:
            changes = json.loads(self.path.read_text(encoding="utf8"))
            if isinstance(changes, dict):
                self.edits = {k: v for k, v in changes.items() if isinstance(v, str) or v is None}
        except (OSError, ValueError):
            pass
        self._compile()

    def _compile(self):
        self.words = {k: v for k, v in (self.base | self.edits).items() if v}
        keys = sorted(self.words, key=len, reverse=True)
        self.pattern = (
            re.compile(r"(?<!\w)(?:" + "|".join(map(re.escape, keys)) + r")(?!\w)", re.I)
            if keys
            else None
        )

    def edit(self, term, meaning):
        key = " ".join(term.casefold().split())
        if not key or len(key) > 80 or (meaning and len(meaning) > 200):
            raise ValueError("Enter a term up to 80 characters and a meaning up to 200 characters.")
        with self.lock:
            edits = {**self.edits, key: meaning.strip() if meaning else None}
            self.path.parent.mkdir(exist_ok=True, parents=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(edits, ensure_ascii=False, indent=2), encoding="utf8")
            tmp.replace(self.path)
            self.edits = edits
            self._compile()

    def matches(self, text):
        with self.lock:
            if not self.pattern:
                return {}
            keys = dict.fromkeys(m.group().casefold() for m in self.pattern.finditer(text))
            return {key: self.words[key] for key in keys if key in self.words}

    def exact(self, text):
        key = text.casefold().strip(" .!?…,-")
        with self.lock:
            return self.words.get(key)

    def prepare_slang(self, text: str) -> tuple[str, dict[str, str]]:
        """Replace known Russian slang/mat spans with opaque tokens before fast web translation."""
        with self.lock:
            if not self.pattern or not text:
                return text, {}
            tokens: dict[str, str] = {}

            def _sub(match: re.Match) -> str:
                raw = match.group(0)
                meaning = self.words.get(raw.casefold(), "")
                if not meaning:
                    return raw
                english = meaning.split(" / ")[0].strip()
                if match.start() == 0 and english and english[0].islower():
                    english = english[0].upper() + english[1:]
                idx = str(len(tokens))
                tokens[idx] = english
                return f"QZX{idx}Q"

            return self.pattern.sub(_sub, text), tokens

    @staticmethod
    def restore_slang(translated: str, tokens: dict[str, str]) -> tuple[str, bool]:
        """Restore slang placeholders after web translation. Returns `(text, all_restored)`."""
        if not tokens:
            return translated, True
        restored: set[str] = set()

        def _repl(match: re.Match) -> str:
            idx = match.group(1)
            if idx in tokens:
                restored.add(idx)
                return tokens[idx]
            return ""

        text = _PLACEHOLDER_RE.sub(_repl, translated)
        text = re.sub(r"\s+([,.!?…])", r"\1", " ".join(text.split()))
        all_ok = len(restored) == len(tokens) and not _PLACEHOLDER_RE.search(text)
        return text.strip(), all_ok
