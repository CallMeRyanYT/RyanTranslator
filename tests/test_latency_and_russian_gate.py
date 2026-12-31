import io
import logging
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import av
import numpy as np
import pytest

from ryantranslator.ai import Engine, memory, stt, translation, translator
from ryantranslator.ai import engine as inference
from ryantranslator.ai.glossary import Glossary
from ryantranslator.ai.stt import (
    check_cyrillic_ratio,
    check_language_gate,
    is_english_echo,
    normalized_levenshtein_similarity,
)
from ryantranslator.config import Config
from ryantranslator.voice_mic import service, tts


def test_english_gate_keeps_heavy_cis_accents():
    scores = [("ru", 0.38), ("uk", 0.25), ("kk", 0.18), ("en", 0.05)]
    ok, ru, en, reason = check_language_gate("ru", 0.38, scores)
    assert ok and (ru, en, reason) == (0.38, 0.05, "")
    assert not check_language_gate("en", 0.82)[0]
    assert not check_language_gate("en", 0.42, [("en", 0.42), ("ru", 0.2)])[0]
    assert check_language_gate("en", 0.42, [("en", 0.42), ("ru", 0.2), ("uk", 0.22)])[0]


def test_layer2_cyrillic_ratio_and_layer3_english_echo_gates():
    assert not check_cyrillic_ratio("Hey bro push mid right now")[0]
    assert not check_cyrillic_ratio("а right now")[0]
    assert check_cyrillic_ratio("бро чекни discord mid")[0]
    assert check_cyrillic_ratio("Прикрой меня!")[1] == pytest.approx(1)
    # Layer 3: English echo / already-English safety check
    assert normalized_levenshtein_similarity("Push mid right now", "Push mid right now!") == 1.0
    assert is_english_echo("Push mid right now", "Push mid right now!")
    assert not is_english_echo("Идем пушить мид", "Let's push mid")
    assert not is_english_echo("Discord", "Let's go to Discord right now")


def test_pre_transcription_detect_language_blocks_english_without_decoding(
    monkeypatch, tmp_path, caplog
):
    transcribe_calls = []

    def fake_load(_path, _device):
        cleared = []

        def detect_language(audio):
            if audio == "en_clip":
                return "en", 0.85, [("en", 0.85), ("ru", 0.05)]
            if audio == "ambiguous_clip":
                return "ru", 0.68, [("ru", 0.68), ("en", 0.28)]
            if audio == "latin_hallucination":
                return "ru", 0.91, [("ru", 0.91), ("en", 0.02)]
            return "ru", 0.95, [("ru", 0.95), ("en", 0.02)]

        def transcribe(audio, **options):
            transcribe_calls.append((audio, options))
            if audio == "latin_hallucination":
                seg = SimpleNamespace(
                    text="hello guys push mid", no_speech_prob=0.1, compression_ratio=0.9
                )
            else:
                seg = SimpleNamespace(text="Идем пушить mid!", no_speech_prob=0.1, compression_ratio=0.9)
            return iter([seg]), SimpleNamespace(
                language="ru", language_probability=0.95, all_language_probs=[("ru", 0.95), ("en", 0.02)]
            )

        return SimpleNamespace(
            detect_language=detect_language,
            transcribe=transcribe,
            clear_encoded=lambda: cleared.append(True),
        )

    monkeypatch.setenv("APPDATA", str(tmp_path))
    monkeypatch.setattr(stt, "_load", fake_load)
    monkeypatch.setattr(stt, "detect_device", lambda: "CUDA: RTX 4050")
    monkeypatch.setattr(inference, "prepare_models", lambda *_: None)
    monkeypatch.setattr("ryantranslator.core.runtime.prepare_runtime", lambda *_: None)
    monkeypatch.setattr(translator, "OpusTranslator", lambda _p: lambda _t: "Let's push mid!")

    eng = Engine(Config(preset="large-v3-turbo", translator="offline"), Mock(), Event())
    with caplog.at_level(logging.INFO):
        assert eng.recognize("en_clip", True, Event()) is None
        assert not transcribe_calls
        assert eng.recognize("ambiguous_clip", True, Event()).original == "Идем пушить mid!"
        assert len(transcribe_calls) == 1
        transcribe_calls.clear()
        # Latin-only transcript after RU detection is rejected at Layer 2!
        assert eng.recognize("latin_hallucination", True, Event()) is None
        assert len(transcribe_calls) == 1
        assert transcribe_calls[0][1]["language"] == "ru"

        # Genuine Russian with 1 gaming callout passes all 3 layers and logs stage timings!
        result = eng.recognize("ru_clip", True, Event())
        assert result is not None
        assert result.original == "Идем пушить mid!"
        assert result.english == "Let's push mid!"
        assert (
            result.stt_ms >= 0 and result.tr_ms >= 0 and result.total_ms == result.stt_ms + result.tr_ms
        )
        assert any("[timing] Subtitle:" in rec.message for rec in caplog.records)


def test_turbo_slang_pre_post_processor_and_fast_gpu_memory_budget(monkeypatch, tmp_path):
    glossary = Glossary(tmp_path / "glossary.json")
    prepared, tokens = glossary.prepare_slang("Чел, не пушь мид, пиздец!")
    assert "QZX0Q" in prepared and len(tokens) >= 2
    restored, ok = glossary.restore_slang(f"{prepared} mid!", tokens)
    assert ok and "Dude" in restored and "don't push" in restored and "QZX" not in restored

    # Translator integrates slang pre/post-processing around _google().
    monkeypatch.setattr(
        translation,
        "_google",
        lambda q, lang, target="en": q.replace("мид", "mid"),
    )
    svc = translation.Translator(lambda t: "offline", web=True, stop=Event(), glossary=glossary)
    out, offline = svc.translate("Чел, не пушь мид!", "ru", True)
    assert not offline and "Dude" in out and "don't push" in out and "mid" in out

    # Memory helpers enforce int8_float16 on large-v3-turbo and full GPU (-1) for fast 1.5B LLM.
    assert memory.speech_precision(6000, "large-v3-turbo") == "int8_float16"
    assert memory.fast_llm_layers(3000) == -1
    assert memory.fast_llm_layers(400) == 0


def test_in_memory_mp3_decode_and_edge_tts_fallback_to_silero(monkeypatch, tmp_path):
    # Encode a short valid MP3 completely in memory using PyAV, then verify decode_mp3_bytes().
    mp3_buf = io.BytesIO()
    with av.open(mp3_buf, mode="w", format="mp3") as out:
        stream = out.add_stream("mp3", rate=24000)
        stream.layout = "mono"
        pcm = (np.sin(np.arange(12000, dtype=np.float32) * 0.1) * 0.4).reshape(1, -1)
        frame = av.AudioFrame.from_ndarray(pcm, format="fltp", layout="mono")
        frame.sample_rate = 24000
        for pkt in stream.encode(frame):
            out.mux(pkt)
        for pkt in stream.encode(None):
            out.mux(pkt)
    raw_mp3 = mp3_buf.getvalue()
    assert len(raw_mp3) > 100

    decoded = tts.decode_mp3_bytes(raw_mp3, rate=48000)
    assert decoded.dtype == np.float32 and decoded.ndim == 1
    assert 20000 <= len(decoded) <= 26000 and np.max(np.abs(decoded)) > 0.1

    # Primary edge-tts uses in-memory decode (zero disk writes).
    monkeypatch.setenv("APPDATA", str(tmp_path))
    voices = tts.Voices()

    async def fake_edge_stream(text, voice_id, rate, stop):
        assert voice_id == "ru-RU-DmitryNeural" and rate == "+8%"
        return raw_mp3

    monkeypatch.setattr(tts, "_edge_stream_bytes", fake_edge_stream)
    audio = voices.synthesize("Привет, бро!", Config(voice="dmitry"), lambda *_: None, Event())
    assert audio.dtype == np.float32 and len(audio) > 10000 and voices.backend == "ru-RU-DmitryNeural"

    # When edge-tts times out, instantly fall back to inline 48 kHz Silero with circuit-breaker backoff.
    async def failing_edge(*_args):
        raise TimeoutError("edge timed out")

    silero_calls = []
    monkeypatch.setattr(tts, "_edge_stream_bytes", failing_edge)
    monkeypatch.setattr(
        voices,
        "_local",
        lambda action, text, *a, **kw: (
            silero_calls.append((action, kw.get("speaker"))),
            np.full(4800, 0.2, dtype=np.float32),
        )[1],
    )
    fallback_audio = voices.synthesize("Привет!", Config(voice="dmitry"), lambda *_: None, Event())
    assert fallback_audio.dtype == np.float32 and 0 < len(fallback_audio) <= 4800
    assert silero_calls == [("silero", "aidar")]
    assert voices._edge_retry_at > 0


def test_voice_service_emits_stage_timings(monkeypatch):
    class _FakePool:
        def acquire(self, cfg, progress, token):
            return SimpleNamespace(
                speech=SimpleNamespace(decode=lambda *a, **kw: ("Cover me bro", "en")),
                translator=SimpleNamespace(translate=lambda *a, **kw: ("Прикрой меня, бро", False)),
            )

        def release(self, unload=False):
            pass

    v = service.VoiceService(_FakePool())
    v.voices = SimpleNamespace(
        backend="ru-RU-DmitryNeural",
        synthesize=lambda *a, **kw: np.full(4800, 0.1, dtype=np.float32),
    )
    emitted = []
    v.timing.connect(emitted.append)
    samples, ru, en = v.translate(Config(), Event(), np.full(24000, 0.05, dtype=np.float32), "")
    assert len(samples) == 4800 and ru == "Прикрой меня, бро" and en == "Cover me bro"
    assert set(v.last_timings) == {"stt_ms", "tr_ms", "tts_ms", "rvc_ms", "total_ms"}
    assert (
        emitted
        and "STT:" in emitted[0]
        and "TR:" in emitted[0]
        and "TTS:" in emitted[0]
        and "Total:" in emitted[0]
    )
