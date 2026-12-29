import hashlib
import io
import time
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from ryantranslator.ai import Engine, is_junk, models, translation
from ryantranslator.ai import engine as inference
from ryantranslator.ai.translation import Translator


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
    assert not is_junk("Да!", 0.65, 2.4)
    assert not is_junk("Go, go!")
    assert is_junk("Нет", 0.651)
    assert is_junk("Left", compression_ratio=2.41)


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


def _mock_engine(monkeypatch, tmp_path, preset, language="ru", direct=False, gpu_error=False):
    calls = []

    def load(path, device):
        def transcribe(audio, **options):
            calls.append((device, options))
            if device != "CPU" and gpu_error:
                raise RuntimeError("Not enough VRAM")
            text = "Left!" if options["task"] == "translate" else "Слева!"
            segments = [SimpleNamespace(text=text, no_speech_prob=0.3, compression_ratio=0.8)]
            return iter(segments), SimpleNamespace(language=language)

        return SimpleNamespace(transcribe=transcribe)

    monkeypatch.setattr(inference, "_load", load)
    monkeypatch.setattr(inference, "detect_device", lambda: "CUDA: RTX")
    monkeypatch.setattr(inference, "prepare_models", lambda *_: None)
    monkeypatch.setattr(inference, "OpusTranslator", lambda path: lambda text: "On the left!")
    engine = Engine(tmp_path, preset, "offline", "auto", True, direct, Mock(), Event())
    return engine, calls


@pytest.mark.parametrize("preset", ["large-v3-turbo", "small"])
def test_direct_setting_never_applies_to_turbo_or_small(monkeypatch, tmp_path, preset):
    engine, calls = _mock_engine(monkeypatch, tmp_path, preset, direct=True)
    result = engine.recognize([], final=True)
    assert result.original == "Слева!"
    assert result.english == "On the left!"
    assert [args["task"] for _, args in calls] == ["transcribe"]


def test_medium_direct_still_preserves_original_for_history(monkeypatch, tmp_path):
    engine, calls = _mock_engine(monkeypatch, tmp_path, "medium", direct=True)
    result = engine.recognize([], final=True)
    assert result.original == "Слева!"
    assert result.english == "Left!"
    assert [args["task"] for _, args in calls] == ["translate", "transcribe"]


def test_skip_english_after_auto_detect(monkeypatch, tmp_path):
    engine, calls = _mock_engine(monkeypatch, tmp_path, "small", language="en")
    assert engine.recognize([], final=True) is None
    assert calls[0][1]["language"] is None


def test_retry_same_audio_on_cpu_if_gpu_fails_during_decode(monkeypatch, tmp_path):
    engine, calls = _mock_engine(monkeypatch, tmp_path, "small", gpu_error=True)
    assert engine.recognize([], final=False).english == "On the left!"
    assert [device for device, _ in calls] == ["CUDA: RTX", "CPU"]
    assert engine.device == "CPU"
    engine.stop.set()
    with pytest.raises(InterruptedError):
        engine.recognize([], final=False)
    engine.close()
    assert engine.model is engine.translator is None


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
