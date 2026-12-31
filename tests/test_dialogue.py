import hashlib
import json
from threading import Event

import numpy as np
import pytest

from ryantranslator.ai import memory, models
from ryantranslator.ai.glossary import Glossary
from ryantranslator.ai.stt import is_junk, russian_speech
from ryantranslator.ai.translator import OPTIONS, clean, messages, prompt_for
from ryantranslator.audio.processor import SpeechProcessor
from ryantranslator.config import Config


def test_matched_terms_only_and_live_persistent_edits(tmp_path):
    path = tmp_path / "glossary.json"
    g = Glossary(path)
    assert len(g.words) >= 120
    g.edit("Жёлтый мост", "the yellow spawn")
    assert g.matches("На ЖЁЛТЫЙ МОСТ, бро!")["жёлтый мост"] == "the yellow spawn"
    assert not g.matches("забейтека")
    chat = messages("Забей, бро!", [[str(n)] for n in range(10)], g)
    payload = json.loads(chat[1]["content"])
    assert set(payload["hints"]) == {"забей", "бро"}
    assert payload["previous"] == [[str(n)] for n in range(6, 10)]
    assert "/no_think" in chat[0]["content"]
    assert prompt_for(chat).endswith("<think>\n\n</think>\n\n")
    assert OPTIONS == dict(temperature=0.2, top_p=0.85, presence_penalty=1.0, max_tokens=64)
    assert Glossary(path).exact("Жёлтый мост!") == "the yellow spawn"
    g.edit("Жёлтый мост", None)
    assert not Glossary(path).exact("Жёлтый мост!")
    assert clean("<think>zzz</think>English: Cover me.") == "Cover me."
    assert clean("<think>Oops") == clean("Cover me.", True) == ""
    assert clean("Прикрой меня", True) == "Прикрой меня"


def test_mixed_speech_and_hallucinations():
    assert (
        russian_speech("Yeah, what's up? Бро, чекни Discord. I'm Goose, bro!") == "Бро, чекни Discord."
    )
    assert not russian_speech("Hey man! Whats up?")
    assert is_junk("Редактор субтитров Игорь")
    assert is_junk("Субтитры сделал Иван")
    assert is_junk("Всем пока", 0.66)
    assert is_junk("Погнали", compression_ratio=2.21)
    assert is_junk("Раз два три раз два три раз два три!")


def test_preconditioning_reduces_rumble_boosts_quiet_speech_and_limits_peaks():
    t = np.arange(512, dtype=np.float32) / 16000

    def levels(freq, amplitude):
        p = SpeechProcessor()
        for i in range(35):
            frame = p.process(amplitude * np.sin(2 * np.pi * freq * (t + i * 512 / 16000)))
        return float(np.sqrt(np.mean(frame**2))), np.max(np.abs(frame))

    assert levels(10, 0.004)[0] < levels(250, 0.004)[0] / 5
    assert levels(250, 0.01)[0] > 0.03
    assert levels(400, 9)[1] <= 1


def test_low_vram_preserves_headroom_and_uses_all_layers_when_possible():
    assert memory.layers(450) == 0
    assert 0 < memory.layers(2048) < 36
    assert memory.layers(5500) == 36
    assert memory.layers(2000, 1800) == 0
    assert memory.speech_precision(3200, "large-v3-russian") == "int8_float16"
    assert memory.speech_precision(5500, "large-v3-russian") == "int8_float16"


def test_nested_voice_files_have_independent_hashes(monkeypatch, tmp_path):
    files = {
        "config.json": b"main",
        "speech_tokenizer/config.json": b"nested",
        "model.safetensors": b"weights",
        "speech_tokenizer/model.safetensors": b"tokens",
    }
    snapshot = models.Snapshot(
        "test", "1", {k: (len(b), hashlib.sha256(b).hexdigest()) for k, b in files.items()}
    )
    monkeypatch.setitem(models.SNAPSHOTS, "nested-test", snapshot)
    for k, b in files.items():
        f = tmp_path / "nested-test" / k
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b)
    monkeypatch.setattr(models, "_fetch", lambda *_: pytest.fail("unexpected download"))
    models.prepare_models(tmp_path, "nested-test", True, lambda *_: None, Event())


def test_endpoint_token_is_not_serialized(tmp_path):
    cfg = Config()
    cfg.api_key = "fake-api-key"
    cfg.save(tmp_path / "config.json")
    assert "fake-api-key" not in (tmp_path / "config.json").read_text(encoding="utf8")
