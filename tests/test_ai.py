import hashlib
import io
import time
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from ryantranslator.ai import Engine, is_junk, models, stt, translation, translator
from ryantranslator.ai import engine as inference
from ryantranslator.ai.translation import Translator
from ryantranslator.config import Config


@pytest.mark.parametrize(
    "text",
    [
        "…",
        "Thank YOU for watching!",
        "SUBTITLES BY Ivan",
        "Продолжение следует…",
        "Субтитры делал Ваня",
        "Да, да, да!",
        "Сюда, сюда, сюда, сюда, друзья!",
        "всё ещё, всё ещё, всё ещё",
    ],
)
def test_filters_junk(text):
    assert is_junk(text)


def test_filter_thresholds_preserve_short_callouts():
    assert not is_junk("Да!", 0.60, 2.2)
    assert not is_junk("Go, go!")
    assert is_junk("Нет", 0.601)
    assert is_junk("Left", compression_ratio=2.21)


@pytest.mark.parametrize("failure", [OSError("no internet"), RuntimeError("429"), "", None])
def test_web_failure_falls_back_and_backs_off(monkeypatch, failure):
    web = Mock(side_effect=[failure])
    monkeypatch.setattr(translation, "_google", web)
    service = Translator(lambda text: "Left", True, Event())
    assert service.translate("Лево", "ru", True) == ("Left", True)
    assert service.translate("Лево", "ru", True) == ("Left", True)
    assert web.call_count == 1


def test_web_timeout_includes_a_blocked_dns_lookup(monkeypatch):
    release = Event()
    monkeypatch.setattr(translation, "_google", lambda *_: release.wait(3) and "late")
    monkeypatch.setattr(translation, "WEB_TIMEOUT", 0.05)
    service = Translator(lambda text: "Left", True, Event())
    start = time.monotonic()
    try:
        assert service.translate("Лево", "ru", True) == ("Left", True)
        assert time.monotonic() - start < 1.0
    finally:
        release.set()
        assert translation._request_lock.acquire(timeout=2)
        translation._request_lock.release()


def test_only_completed_russian_phrases_go_online(monkeypatch):
    web = Mock(return_value="What's up?")
    monkeypatch.setattr(translation, "_google", web)
    service = Translator(lambda text: "How are you?", True, Event())
    assert service.translate("Как дела?", "ru", False) == ("How are you?", True)
    assert service.translate("How are you?", "en", True) == ("How are you?", True)
    web.assert_not_called()
    assert service.translate("Как дела?", "ru", True) == ("What's up?", False)
    web.assert_called_once_with("Как дела?", "ru")
    service.web = False
    assert service.translate("Как дела?", "ru", True) == ("How are you?", True)
    assert service.translate("Salut", "fr", True) == ("", True)
    assert web.call_count == 1


def test_marian_adds_eos_to_each_sentence():
    service = translation.OpusTranslator.__new__(translation.OpusTranslator)
    service.source = Mock()
    service.target = Mock()
    service.model = Mock()
    pieces = [["▁При", "вет", "!", "</s>"], ["▁Как", "▁дела", "?", "</s>"]]
    service.source.encode.return_value = pieces
    service.model.translate_batch.return_value = [
        SimpleNamespace(hypotheses=[["▁Hey", "!"]]),
        SimpleNamespace(hypotheses=[["▁How", "▁are", "▁you", "?"]]),
    ]
    service.target.decode.side_effect = ["Hey!", "How are you?"]
    assert service("Привет! Как дела?") == "Hey! How are you?"
    service.source.encode.assert_called_once_with(["Привет!", "Как дела?"], out_type=str, add_eos=True)
    assert service.model.translate_batch.call_args.args == (pieces,)


def _mock_engine(monkeypatch, tmp_path, preset, language="ru", gpu_error=False):
    calls = []

    def load(path, device):
        def transcribe(audio, **options):
            calls.append((device, options))
            if device != "CPU" and gpu_error:
                raise RuntimeError("Not enough VRAM")
            segments = [SimpleNamespace(text="Прикрой меня!", no_speech_prob=0.3, compression_ratio=0.8)]
            return iter(segments), SimpleNamespace(
                language=language,
                language_probability=0.99,
                all_language_probs=[("en", 0.01 if language == "ru" else 0.99)],
            )

        return SimpleNamespace(transcribe=transcribe)

    monkeypatch.setenv("APPDATA", str(tmp_path))
    monkeypatch.setattr(stt, "_load", load)
    monkeypatch.setattr(stt, "detect_device", lambda: "CUDA: RTX")
    monkeypatch.setattr(inference, "prepare_models", lambda *_: None)
    monkeypatch.setattr("ryantranslator.core.runtime.prepare_runtime", lambda *_: None)
    monkeypatch.setattr(translator, "OpusTranslator", lambda path: lambda text: "Cover me!")
    engine = Engine(Config(preset=preset, translator="offline"), Mock(), Event())
    return engine, calls


@pytest.mark.parametrize("preset", ["large-v3-russian", "large-v3", "large-v3-turbo"])
def test_accuracy_presets_preserve_original_and_language_detection(monkeypatch, tmp_path, preset):
    engine, calls = _mock_engine(monkeypatch, tmp_path, preset)
    result = engine.recognize([], True, Event())
    assert result.original == "Прикрой меня!"
    assert result.english == "Cover me!"
    options = calls[0][1]
    assert options["task"] == "transcribe" and options["language"] is None
    assert options["beam_size"] == options["best_of"] == 1
    assert options["temperature"] == 0.0 and options["condition_on_previous_text"] is False
    assert options["without_timestamps"] is True and "пиздец" in options["hotwords"]
    engine.recognize([], False, Event())
    assert result.original in calls[-1][1]["initial_prompt"]
    engine.speech.last_speech -= 9
    engine.recognize([], False, Event())
    assert result.original not in calls[-1][1]["initial_prompt"]
    engine.speech.decode([], Event(), mic=True)
    assert calls[-1][1]["language"] == "en" and not calls[-1][1]["hotwords"]


@pytest.mark.parametrize("mode", ["ru", "auto"])
def test_skip_english_after_auto_detect(monkeypatch, tmp_path, mode):
    engine, calls = _mock_engine(monkeypatch, tmp_path, "large-v3-russian", language="en")
    engine.config.source = mode
    assert engine.recognize([], True, Event()) is None
    assert calls[0][1]["language"] is None


def test_retry_same_audio_on_cpu_if_gpu_fails_during_decode(monkeypatch, tmp_path):
    engine, calls = _mock_engine(monkeypatch, tmp_path, "large-v3", gpu_error=True)
    stop = Event()
    assert engine.recognize([], False, stop).english == "Cover me!"
    assert [device for device, _ in calls] == ["CUDA: RTX", "CPU"]
    assert engine.device == "CPU"
    stop.set()
    with pytest.raises(InterruptedError):
        engine.recognize([], False, stop)
    engine.close()
    assert engine.speech.model is None


def test_resume_interrupted_model_then_load_offline(tmp_path, monkeypatch):
    digest = hashlib.sha256(b"weights").hexdigest()
    model = models.Snapshot("models/test", "v1", {"model.bin": (7, digest)})
    monkeypatch.setitem(models.SNAPSHOTS, "medium", model)
    folder = tmp_path / "medium"
    folder.mkdir()
    (folder / "model.bin.part").write_bytes(b"wei")
    (folder / "model.bin").write_bytes(b"damaged")
    response = io.BytesIO(b"ghts")
    response.status = 206
    response.headers = {"Content-Range": "bytes 3-6/7"}
    request = Mock(return_value=response)
    monkeypatch.setattr(models.urllib.request, "urlopen", request)
    models.prepare_models(tmp_path, "medium", True, Mock(), Event())
    assert request.call_args.args[0].get_header("Range") == "bytes=3-"
    assert (folder / "model.bin").read_bytes() == b"weights"
    assert not (folder / "model.bin.part").exists()
    models.prepare_models(tmp_path, "medium", True, Mock(), Event())
    assert request.call_count == 1


def test_cancel_model_before_network_access(tmp_path, monkeypatch):
    request = Mock()
    monkeypatch.setattr(models.urllib.request, "urlopen", request)
    stop = Event()
    stop.set()
    with pytest.raises(InterruptedError):
        models.prepare_models(tmp_path, "small", False, Mock(), stop)
    request.assert_not_called()


def test_independent_language_check_blocks_english_rendered_as_cyrillic(monkeypatch, tmp_path):
    engine, _ = _mock_engine(monkeypatch, tmp_path, "large-v3-russian")
    gate = Mock()
    gate.detect_language.return_value = ("en", 0.7, [])
    engine.speech.language_check = gate
    assert engine.recognize([0] * 22000, False, Event()) is None
    gate.detect_language.return_value = ("en", 0.13, [])
    assert engine.recognize([0] * 22000, False, Event()).original == "Прикрой меня!"
    assert gate.detect_language.call_count == 2
