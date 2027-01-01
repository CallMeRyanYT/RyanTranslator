from threading import Event, RLock
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import requests

from ryantranslator.ai import EnginePool, engine, translation
from ryantranslator.ai.gigaam_stt import GigaSpeech, GigaStream, language_for
from ryantranslator.ai.glossary import Glossary
from ryantranslator.ai.stream_stt import Agreement, Line, Word
from ryantranslator.ai.stt import DecodeMetrics
from ryantranslator.ai.translator import Job, PhraseCache, TranslationQueue
from ryantranslator.audio import Segmenter, Utterance, vad
from ryantranslator.audio.processor import SpeechProcessor
from ryantranslator.config import Config


@pytest.mark.parametrize(
    "text", ["deadass", "I'm Goose, bro!", "It is accurate.", "я guess bro", "12345", "okay yeah да"]
)
def test_native_filter_discards_latin(text):
    assert not language_for(text)
    assert language_for(text, True) == "en"


@pytest.mark.parametrize(
    "text", ["пушим mid", "пушим mid, там лоу хп", "Ёж", "Пон", "ёёёёёёёabcdefghijklm"]
)
def test_native_filter_russian_and_runglish(text):
    assert language_for(text) == "ru"


def packet(final=False, quiet=0):
    return Utterance(1, np.zeros(2560, np.float32), final, quiet_ms=quiet)


def stream(*responses):
    speech = SimpleNamespace(lock=RLock(), request=Mock(side_effect=responses))
    return GigaStream(speech)


def test_fragments_duplicate_guard_and_final_suffix():
    s = stream(" При", "вет", "", ", дру", "г!", "Да.", "", "")

    def step(item):
        return s.feed(item, Event(), False, True)[0]

    assert step(packet()).text == "При"
    assert step(packet()).text == "Привет"
    assert step(packet()) is None
    assert step(packet(True)) == Line(1, "Привет, друг!", True, "Привет, друг!")
    assert step(packet()).serial == 2
    assert step(packet(quiet=160)) == Line(2, "Да.", True, "Да.")
    assert [c.args[0] for c in s.speech.request.call_args_list].count("flush") == 2


def test_english_dropped_before_translation_and_history():
    s = stream("Hey", " bro", "!", "Yo", "!")
    assert s.feed(packet(), Event(), False, True)[0] is None
    final, lang, metrics = s.feed(packet(True), Event(), False, True)
    assert not final and not lang and metrics.rejected_reason
    shown, lang, _ = s.feed(packet(True), Event(), True, True)
    assert shown.text == "Yo!" and lang == "en"


def test_native_nonstop_voice_rollover_sends_only_fresh_frames(monkeypatch):
    monkeypatch.setattr(vad, "Silero", lambda: Mock(return_value=1.0))
    detector = Segmenter()
    detector.native = True
    s = stream()
    s.speech.request.side_effect = (
        lambda action, *args: f" номер{int(args[-1][0])}" if action == "step" else "."
    )
    commits = []
    chunks = []
    for i in range(425):
        for item in detector.feed(np.full(512, i, np.float32)):
            chunks.append(item.audio)
            line, _, _ = s.feed(item, Event(), False, True)
            if line and line.final:
                commits.append(line.serial)
            assert s.samples < 104000
    assert commits == [1, 2]
    np.testing.assert_array_equal(np.concatenate(chunks), np.repeat(np.arange(425), 512))


def test_mic_uses_existing_worker_without_sending_stream_commands():
    speech = GigaSpeech.__new__(GigaSpeech)
    speech.request = Mock(return_value="One guy on the left.")
    samples = np.ones(4000, np.float32)
    stop = Event()
    assert speech.decode(samples, stop, mic=True) == ("One guy on the left.", "en")
    speech.request.assert_called_once_with("mic", stop, samples)


def test_switch_releases_before_loading_and_ptt_shares(monkeypatch, tmp_path):
    monkeypatch.setenv("APPDATA", str(tmp_path))
    actions = []

    def giga(*args):
        actions.append("load giga")
        return SimpleNamespace(device="CUDA", close=lambda: actions.append("free giga"))

    def legacy(*args):
        actions.append("load whisper")
        return SimpleNamespace(device="CPU", model=object(), language_check=None)

    monkeypatch.setattr(engine, "GigaSpeech", giga)
    monkeypatch.setattr(engine.Engine, "_whisper", staticmethod(legacy))
    monkeypatch.setattr(engine, "prepare_models", Mock())
    monkeypatch.setattr(engine, "Dialogue", Mock())
    pool = EnginePool()
    cfg = Config()
    first = pool.acquire(cfg, Mock(), Event())
    assert first is pool.acquire(cfg, Mock(), Event())
    pool.release()
    cfg.preset = "large-v3-turbo"
    with pytest.raises(RuntimeError):
        pool.acquire(cfg, Mock(), Event())
    pool.release()
    old = pool.acquire(cfg, Mock(), Event())
    assert actions == ["load giga", "free giga", "load whisper"]
    pool.release()
    pool.acquire(Config(), Mock(), Event())
    assert old.speech.model is None
    pool.release(unload=True)
    assert actions[-2:] == ["load giga", "free giga"]


def test_stable_prefix_trim_and_no_duplicate_on_overlap():
    s = Agreement()
    first = Word("Привет", 0.2, 1.3)
    assert s.update([first, Word("там", 1.4, 1.6)], 0, 1.6)[0].confirmed == ""
    second = s.update([first, Word("как", 1.4, 1.6)], 0, 2)[0]
    assert second.confirmed == "Привет" and second.text == "Привет как"
    origin, clip = s.window(Utterance(1, np.zeros(40000), False, 0, 2.5))
    assert origin == pytest.approx(0.7) and len(clip) == 28800
    final = s.update(
        [Word("Привет", 0.01, 0.68), Word("как", 0.7, 0.9), Word("дела?", 1, 1.7)], origin, 2.5, True
    )
    assert [line.text for line in final] == ["Привет как дела?"]


def test_ten_minutes_without_silence_is_bounded():
    s = Agreement()
    commits = 0
    for i in range(1, 1564):
        end = 0.8 + i * 0.384
        start = max(0.0, end - 6)
        origin, audio = s.window(Utterance(1, np.zeros(round((end - start) * 16000)), False, start, end))
        assert len(audio) <= 96000
        words = [
            Word(str(j), j * 0.384 - origin, j * 0.384 + 0.3 - origin)
            for j in range(max(0, i - 14), i + 1)
            if j * 0.384 >= origin
        ]
        commits += sum(line.final for line in s.update(words, origin, end))
        assert len(s.recent) <= 8 and len(s.stable) < 9
        if i > 10:
            assert len(audio) < 16000 * 3
    assert commits > 150


def test_commits_ordered_even_when_preview_becomes_stale():
    q = TranslationQueue()

    def job(i, final):
        return Job(1, Line(i, str(i), final, ""), "ru", DecodeMetrics(), 0, 0)

    q.put(job(1, False))
    inflight = q.take()
    for i in range(1, 30):
        q.put(job(i, False))
        q.put(job(i, True))
    q.put(job(30, False))
    assert q.stale(inflight)
    assert [q.take().line.serial for _ in range(30)] == list(range(1, 31))


def test_phrase_lru_and_edited_slang(tmp_path):
    glossary = Glossary(tmp_path / "slang.json")
    cache = PhraseCache(glossary)
    assert cache.get(("seed", "да"))
    glossary.edit("да", "Absolutely")
    cache.refresh()
    assert cache.get(("seed", "да")) == ("Absolutely", True)
    for i in range(2000):
        cache.put(i, i)
    cache.get(0)
    cache.put(2000, True)
    assert len(cache.entries) == 2000 and cache.get(0) == 0 and cache.get(1) is None


def test_http_pool_reused_and_fallbacks_recover_from_429(monkeypatch):
    client = translation._session
    assert isinstance(client, requests.Session)

    def fake_response(status, payload):
        return SimpleNamespace(status_code=status, json=lambda: payload)

    # 1. Primary gtx endpoint reuses the same keep-alive Session.
    get = Mock(return_value=fake_response(200, [[["Go!"]]]))
    monkeypatch.setattr(client, "get", get)
    for _ in range(2):
        assert translation._google("Иди!", "ru") == "Go!"
    assert get.call_count == 2 and translation._session is client

    # 2. If gtx returns 429, clients5 recovers seamlessly (both list and nested shapes).
    get = Mock(
        side_effect=[
            fake_response(429, {}),
            fake_response(200, ["Привет, как дела?"]),
            fake_response(429, {}),
            fake_response(200, [["Wait, I'm coming.", "ru"]]),
        ]
    )
    monkeypatch.setattr(client, "get", get)
    assert translation._google("Hello, how are you?", "en", "ru") == "Привет, как дела?"
    assert translation._google("Подожди, я иду.", "auto", "en") == "Wait, I'm coming."

    # 3. If both Google endpoints return 429, MyMemory recovers cleanly and unescapes HTML.
    get = Mock(
        side_effect=[
            fake_response(429, {}),
            fake_response(429, {}),
            fake_response(
                200,
                {
                    "responseStatus": 200,
                    "quotaFinished": False,
                    "responseData": {"translatedText": "Подожди &amp; не пикай!"},
                },
            ),
        ]
    )
    monkeypatch.setattr(client, "get", get)
    assert translation._google("Wait & don't peek!", "en", "ru") == "Подожди & не пикай!"


def test_reverse_translation_not_blocked_by_inflight_subtitle(monkeypatch):
    gate = Event()
    entered = Event()

    def slow_forward_fast_reverse(text, language, target="en"):
        if target == "en":
            entered.set()
            gate.wait(2)
            return "Hello"
        return "Привет"

    monkeypatch.setattr(translation, "_google", slow_forward_fast_reverse)
    from threading import Thread

    forward_result = []
    t = Thread(
        target=lambda: forward_result.append(translation._online("Привет", "ru", Event(), target="en")),
        daemon=True,
    )
    t.start()
    assert entered.wait(1)
    try:
        assert translation._online("Hello", "en", Event(), target="ru") == "Привет"
    finally:
        gate.set()
        t.join(timeout=2)
    assert forward_result == ["Hello"]


@pytest.mark.parametrize("clean", [True, False])
def test_agc_recovers_quiet_speaker_after_shout(clean):
    processor = SpeechProcessor(clean)
    t = np.arange(512, dtype=np.float32) / 16000
    quiet = 0.009 * np.sin(2 * np.pi * 900 * t)
    for i in range(38):
        frame = quiet + 2 * np.sin(2 * np.pi * 250 * t) if i == 12 else quiet
        output = processor.process(frame)
        assert np.isfinite(output).all() and np.max(abs(output)) <= 1
    assert np.std(output) > np.std(quiet) * 2
