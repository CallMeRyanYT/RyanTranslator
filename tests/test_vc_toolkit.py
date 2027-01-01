"""Voice Studio regressions that require no GPU, microphone, network or model weights."""

import json
import wave
import zipfile
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest

from ryantranslator.config import Config, data_dir
from ryantranslator.voice_mic import dataset, profiles, router, service, soundboard, tts
from ryantranslator.voice_mic.language import Names, phonetic

RETIRED = ["qwen3" + "_" + "tts", "xt" + "ts", "chatter" + "box"]
ROOT = Path(__file__).resolve().parents[1]


def quiet(*_):
    pass


def tone(freq=200, seconds=1):
    return (0.15 * np.sin(np.arange(48000 * seconds) * freq * 2 * np.pi / 48000)).astype("f")


def test_runtime_dependencies_and_ui_are_clean():
    terms = RETIRED + ["qwen" + "-tts", "qwen3" + "-tts", "co" + "qui-tts"]
    paths = [
        ROOT / p
        for p in (
            "requirements.txt",
            "setup.bat",
            "RyanTranslator.spec",
            "README.md",
            "CHANGELOG.md",
            "THIRD_PARTY.md",
        )
    ]
    paths.extend(p for p in (ROOT / "src").rglob("*") if p.suffix in (".json", ".py"))
    for path in paths:
        text = path.read_text("utf8").lower()
        assert not any(term in text for term in terms), path


@pytest.mark.parametrize("old", RETIRED)
@pytest.mark.parametrize("valid", [True, False])
def test_config_migration(tmp_path, monkeypatch, old, valid):
    monkeypatch.setenv("APPDATA", str(tmp_path))
    path = tmp_path / "settings.json"
    if valid:
        folder = data_dir() / "voice_profiles/ryan_profile"
        folder.mkdir(parents=True)
        (folder / "ryan.pth").write_bytes(b"model")
        (folder / "validated").write_text("model")
    path.write_text(
        json.dumps(dict(voice=old, voice_engine=old, ptt_key="F11", phrases=["bad"], pitch_shift=100))
    )
    cfg = Config.load(path)
    assert cfg.voice == "dmitry" and cfg.voice_mode == ("ryan_rvc" if valid else "default_voices")
    assert cfg.ptt_key == "F11" and len(cfg.phrases) == 6 and cfg.pitch_shift == 0
    cfg.protect = 0.21
    cfg.save(path)
    assert old not in path.read_text("utf8") and Config.load(path).protect == 0.21


@pytest.mark.parametrize("name", ["G_100.pth", "D_200.pth", "g_2.PTH"])
def test_reject_training_files(tmp_path, name):
    with pytest.raises(ValueError, match="Applio"):
        profiles.install(tmp_path / name, None, tmp_path / "profile", quiet)


def test_profile_install_and_failed_replacement(tmp_path):
    pth = tmp_path / "ryan_voice_200e_3600s.pth"
    pth.write_bytes(b"test")
    idx = tmp_path / "added.index"
    idx.write_bytes(b"index")
    folder = tmp_path / "dest"
    assert profiles.read_meta(folder) == {}
    meta = profiles.install(pth, idx, folder, quiet)
    assert meta["model_name"] == "ryan_voice_200e_3600s.pth"
    assert meta["index_name"] == "added.index"
    assert profiles.read_meta(folder)["model_name"] == "ryan_voice_200e_3600s.pth"
    assert profiles.read_meta(folder)["index_name"] == "added.index"
    assert (folder / "ryan.index").read_bytes() == b"index"
    first = (folder / "validated").read_text()
    archive = tmp_path / "Ryan.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("../../escape.pth", b"second")
        z.writestr("nested/train.index", b"old")
        z.writestr("nested/added.index", b"new")

    def fail(_):
        raise ValueError("Invalid model")

    with pytest.raises(ValueError, match="Invalid"):
        profiles.install(archive, None, folder, fail)
    assert (folder / "ryan.pth").read_bytes() == b"test"
    assert profiles.read_meta(folder)["model_name"] == "ryan_voice_200e_3600s.pth"
    profiles.install(archive, None, folder, quiet)
    assert not (tmp_path / "escape.pth").exists()
    assert (folder / "ryan.pth").read_bytes() == b"second"
    assert (folder / "ryan.index").read_bytes() == b"new" and first != (folder / "validated").read_text()
    assert profiles.read_meta(folder)["model_name"] == "escape.pth"
    assert profiles.read_meta(folder)["index_name"] == "added.index"


def test_studio_displays_selected_rvc_profile_name(tmp_path, monkeypatch):
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication

    from ryantranslator.ui.dashboard import Dashboard

    monkeypatch.setenv("APPDATA", str(tmp_path))
    app = QApplication.instance() or QApplication([])
    window = Dashboard(Config(visible=False), interactive=False)
    window.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
    window.overlay.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
    studio = window.studio
    try:
        assert "None" in studio.selected_profile.text()
        assert studio.mode.itemText(studio.mode.findData("ryan_rvc")) == "Ryan Profile (RVC)"

        pth = tmp_path / "ryan_voice_200e_3600s.pth"
        idx = tmp_path / "ryan_voice.index"
        pth.write_bytes(b"weights")
        idx.write_bytes(b"index")
        profiles.install(pth, idx, studio.voices.folder, quiet)
        studio._profile_status()
        assert (
            studio.selected_profile.text()
            == "Selected model: ryan_voice_200e_3600s.pth  •  Index: ryan_voice.index"
        )
        assert (
            studio.mode.itemText(studio.mode.findData("ryan_rvc"))
            == "Ryan Profile (RVC · ryan_voice_200e_3600s)"
        )

        # Switching to another checkpoint updates both the label and Voice mode dropdown.
        pth2 = tmp_path / "ryan_voice_250e_4500s.pth"
        pth2.write_bytes(b"weights2")
        profiles.install(pth2, None, studio.voices.folder, quiet)
        studio._profile_status()
        assert studio.selected_profile.text() == "Selected model: ryan_voice_250e_4500s.pth  •  No index"
        assert (
            studio.mode.itemText(studio.mode.findData("ryan_rvc"))
            == "Ryan Profile (RVC · ryan_voice_250e_4500s)"
        )
    finally:
        window.overlay.hide()
        window.save_timer.stop()
        studio.close()
        window.deleteLater()
        app.processEvents()


def test_auto_pitch_and_clean_dataset(tmp_path):
    assert profiles.pitch_shift(profiles.median_pitch(tone(200)), profiles.median_pitch(tone(100))) == 12
    assert profiles.pitch_shift(80, 440) == -12 and profiles.pitch_shift(180, 200) == -2
    with pytest.raises(ValueError):
        profiles.pitch_shift(0, 180)
    audio = dataset.clean(np.r_[tone(), np.zeros(96000), tone()])
    assert 96000 < len(audio) < 120000
    assert np.abs(audio).max() == pytest.approx(10 ** (-1 / 20), abs=0.0001)
    filtered = dataset.clean(np.r_[tone(20), tone(500)])
    assert np.std(filtered[:47000]) < 0.35 * np.std(filtered[-47000:])
    path = tmp_path / "dataset.wav"
    dataset.save(path, audio)
    with wave.open(str(path)) as f:
        assert f.getparams()[:3] == (1, 2, 48000)


@pytest.mark.parametrize("speaker", ["aidar", "baya", "kseniya", "xenia", "eugene"])
def test_offline_presets_and_delivery(monkeypatch, speaker):
    v = tts.Voices()
    calls = []

    def local(*args, **kwargs):
        calls.append(kwargs["speaker"])
        return tone()

    monkeypatch.setattr(v, "_local", local)
    lengths = [
        len(v.synthesize("Погнали!", Config(voice=speaker, delivery=d), quiet, Event()))
        for d in ("Chill", "Normal", "Hyped")
    ]
    assert calls == [speaker] * 3 and lengths[0] > lengths[1] > lengths[2]


def test_voice_speed_slider_scales_tempo_and_persists(tmp_path, monkeypatch):
    v = tts.Voices()
    monkeypatch.setattr(v, "_local", lambda *args, **kwargs: tone(seconds=2))
    slow = len(v.synthesize("Погнали!", Config(voice="eugene", voice_speed=0.75), quiet, Event()))
    normal = len(v.synthesize("Погнали!", Config(voice="eugene", voice_speed=1.0), quiet, Event()))
    fast = len(v.synthesize("Погнали!", Config(voice="eugene", voice_speed=1.4), quiet, Event()))
    assert slow > normal > fast
    assert slow / normal == pytest.approx(1.0 / 0.75, rel=0.06)
    assert normal / fast == pytest.approx(1.4, rel=0.06)

    edge_calls = []

    def fake_edge(text, voice_key, speed, stop, *, pitch=None):
        edge_calls.append((tts._format_rate(speed), pitch))
        return tone()

    monkeypatch.setattr(v, "_edge_synthesize", fake_edge)
    v.base_voice("Да", Config(voice="dmitry", delivery="Hyped", voice_speed=1.2), quiet, Event())
    assert edge_calls == [("+42%", "+5Hz")]

    path = tmp_path / "cfg.json"
    cfg = Config(voice_speed=1.25)
    cfg.save(path)
    assert Config.load(path).voice_speed == pytest.approx(1.25)


def test_preloaded_pipeline_and_preset_fallback(tmp_path, monkeypatch):
    import base64

    v = tts.Voices()
    v.folder = tmp_path
    cfg = Config(voice_mode="ryan_rvc", pitch_shift=-3)
    monkeypatch.setattr(v, "base_voice", lambda *_: tone())
    x = v.synthesize("Да", cfg, quiet, Event())
    assert "No Ryan RVC" in v.hint
    (tmp_path / "ryan.pth").touch()
    monkeypatch.setattr(tts, "prepare_models", quiet)
    monkeypatch.setattr(tts.runtime, "prepare_rvc", quiet)
    v.python = "python"
    calls = []

    def request(_, p, stop):
        calls.append(p["action"])
        if p["action"] == "convert":
            assert p["pitch_shift"] == -3 and p["protect"] == 0.33 and p["f0_method"] == "rmvpe"
            assert np.allclose(np.frombuffer(base64.b64decode(p["pcm"]), dtype="<f4"), tone())
            return {"pcm": base64.b64encode(tone(300).tobytes())}
        return {"ok": "Loaded — CUDA fp16"}

    monkeypatch.setattr(v, "_request", request)
    for _ in range(2):
        out = v.synthesize("Да", cfg, quiet, Event())
        assert not np.allclose(x, out) and out[0] == out[-1] == 0 and not v.hint
    v.synthesize("Да", Config(), quiet, Event())
    assert calls == ["load", "convert", "convert", "unload"]

    def failed(*_):
        raise RuntimeError("Bad export")

    monkeypatch.setattr(v, "convert", failed)
    assert np.allclose(v.synthesize("Да", cfg, quiet, Event()), x) and "Bad export" in v.hint


def test_names_and_phonetics(tmp_path):
    names = Names(tmp_path / "names.json")
    assert names.replace("RYAN! Tactical, Otto. Bryant") == "Райан! Тактикал, Отто. Bryant"
    names.edit("NoScope", "Ноускап")
    assert Names(names.path).replace("Привет, ноускап!", False) == "Привет, NoScope!"
    assert phonetic("Да ладно") == "Da lad-no"
    names.edit("noscope", None)
    assert names.replace("NoScope") == "NoScope"


def test_typed_routing_and_no_mic_output(tmp_path, monkeypatch):
    monkeypatch.setenv("APPDATA", str(tmp_path))
    seen = []

    def translate(text, *args, **kw):
        assert kw["reverse"]
        seen.append(text)
        return "Привет, Ryan", False

    pool = SimpleNamespace(
        acquire=lambda *_: SimpleNamespace(translator=SimpleNamespace(translate=translate)),
        release=quiet,
    )
    svc = service.VoiceService(pool)
    monkeypatch.setattr(svc.voices, "synthesize", lambda *_: tone())
    assert svc.translate(Config(), Event(), None, "/ru За мной!")[1] == "За мной!"
    assert not seen
    assert svc.translate(Config(translator="local"), Event(), None, "Hi Ryan")[1] == "Привет, Райан"
    assert seen == ["Hi Райан"]
    from ryantranslator.ai import translator

    monkeypatch.setattr(translator, "_online", lambda text, *a, **kw: "Привет, Райан")
    assert svc.translate(Config(), Event(), None, "Hi Ryan")[1] == "Привет, Райан"
    assert len(seen) == 1
    with pytest.raises(ValueError):
        svc.translate(Config(), Event(), None, "/ru ")
    monkeypatch.setattr(service, "background", lambda fn, *args: fn(*args))
    sent = []
    monkeypatch.setattr(router, "cable_only", lambda audio, *args: sent.append(audio))
    svc.typed("/ru Да", Config())
    assert len(sent) == 1 and np.array_equal(sent[0], tone()) and not svc.enabled


def test_board_disk_ram_and_live_gate(tmp_path, monkeypatch):
    monkeypatch.setenv("APPDATA", str(tmp_path))
    svc = service.VoiceService(None)
    cfg = Config()
    calls = []
    monkeypatch.setattr(svc.voices, "synthesize", lambda text, *_: (calls.append(text), tone())[1])

    def render(**kwargs):
        assert svc.board.render(cfg, svc.voices, svc.names, Event(), quiet, **kwargs) == 6

    render()
    assert len(calls) == 6 and len(list(svc.board.folder.glob("*.wav"))) == 6
    svc.board = soundboard.Board()
    render(restore=True)
    svc.enabled = True
    svc.play_slot(2, cfg)
    assert svc.gate.voice is svc.board.slots[2] and len(calls) == 6
    svc.gate.cancel()
    cfg.phrases[0][1] = "Доброе утро"
    render()
    assert len(calls) == 12 and calls[6] == "Доброе утро"
    cfg.voice_mode = "ryan_rvc"
    svc.voices.folder.mkdir(parents=True)
    marker = svc.voices.folder / "validated"
    marker.write_text("first")
    render()
    marker.write_text("second")
    render()
    assert len(calls) == 24


def test_release_tail_and_passthrough_noise_gate():
    gate = router.Gate(noise_gate=-30)
    out = np.empty((480, 1), np.float32)

    def run(amp):
        gate.callback(np.full((480, 1), amp, np.float32), out, 480, None, None)

    for _ in range(70):
        run(0.001)
    assert out.max() < 0.00001
    run(0.2)
    assert out[-1, 0] == pytest.approx(0.2)
    token = gate.hold()
    assert gate.released(1, Config().tail_ms) is None
    run(0.001)
    assert not out.any() and gate.released(1.149, 150) is None
    job, tail = gate.released(1.15, 150)
    assert token is job and np.allclose(tail, 0.001)
    gate.cancel()
    gate.hold()
    assert gate.released(2, 0) is not None


def test_voice_shortcuts_type_cancel_copy_replay_and_toggles(tmp_path, monkeypatch):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication

    from ryantranslator.ui.dashboard import Dashboard

    monkeypatch.setenv("APPDATA", str(tmp_path))
    app = QApplication.instance() or QApplication([])
    window = Dashboard(Config(), interactive=False)
    studio = window.studio
    calls = {}
    sent = []

    def bind(identifier, key, callback):
        calls[identifier] = (key, callback)
        return True

    monkeypatch.setattr(window, "hotkeys", SimpleNamespace(bind=bind))
    monkeypatch.setattr(studio.service, "typed", lambda text, cfg: sent.append(text))
    monkeypatch.setattr(window.toast, "present", quiet)
    clipboard = []
    monkeypatch.setattr(QApplication, "clipboard", lambda: SimpleNamespace(setText=clipboard.append))
    studio.bar.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
    window.overlay.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
    studio.bind_keys()
    assert calls[110][0] == "F8" and all(not calls[i][0] for i in range(121, 127))
    calls[110][1]()
    assert studio.service.typing.is_set()
    studio.bar.setText("do not send")
    QTest.keyClick(studio.bar, Qt.Key.Key_Escape)
    assert not sent and not studio.service.typing.is_set()
    calls[110][1]()
    studio.bar.setText("/ru Привет")
    QTest.keyClick(studio.bar, Qt.Key.Key_Return)
    assert sent == ["/ru Привет"] and not studio.bar.isVisible()
    studio.shortcuts.click()
    assert [calls[i][0] for i in range(121, 127)] == [f"Alt+{i}" for i in range(1, 7)]
    studio.debounce.stop()
    studio.shortcuts.click()
    assert not calls[121][0]
    for i in range(4):
        window.history.add(f"English {i}", f"Привет {i}")
    calls[111][1]()
    assert clipboard == ["English 3\nПривет 3"]
    calls[112][1]()
    assert len(window.overlay._queue.stack(3)) == 3
    studio._restore()
    assert window.overlay._config.max_lines == 2
    window.overlay.hide()
    window.save_timer.stop()
    studio.close()
    window.deleteLater()
    app.processEvents()


def test_rvc_dataset_recorder_works_while_virtual_mic_is_live(tmp_path, monkeypatch):
    import time

    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication

    from ryantranslator.ui.dashboard import Dashboard

    monkeypatch.setenv("APPDATA", str(tmp_path))
    app = QApplication.instance() or QApplication([])
    window = Dashboard(Config(visible=False), interactive=False)
    window.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
    window.overlay.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
    studio = window.studio
    try:
        # Simulate Virtual Mic already ON (default auto-start behavior).
        studio.service.enabled = True
        studio.service.gate.set_muted(False)
        studio._sync()
        app.processEvents()

        assert studio.record.isEnabled()
        assert studio.auto.isEnabled()

        muted_during_record = []
        previewed_audio = []

        def fake_record(
            mic,
            progress,
            stop,
            *,
            seconds=None,
            paused=None,
            finish=None,
            manager=None,
            buffer=None,
            on_level=None,
        ):
            assert seconds is None  # No 7-minute cap; counts up freely.
            muted_during_record.append(studio.service.gate.muted)
            part1 = tone(220, 0.5)
            if buffer is not None:
                buffer.append(part1)
            progress("Recording", 5)
            # Wait until UI pauses and previews mid-take, then resumes and stops.
            deadline = time.monotonic() + 3.0
            while not (finish and finish.is_set()) and not stop.is_set():
                assert time.monotonic() < deadline
                time.sleep(0.01)
            part2 = tone(330, 0.5)
            if buffer is not None:
                buffer.append(part2)
            return buffer.snapshot() if buffer is not None else np.concatenate([part1, part2])

        def fake_monitor(audio, token, volume=1, *, manager=None):
            previewed_audio.append(len(audio))

        monkeypatch.setattr(router, "record", fake_record)
        monkeypatch.setattr(router, "monitor", fake_monitor)

        assert studio.elapsed.text() == "0:00"
        assert "/" not in studio.elapsed.text()

        studio.record.click()
        deadline = time.monotonic() + 3.0
        while studio.record_buffer.sample_count == 0:
            app.processEvents()
            assert time.monotonic() < deadline
            time.sleep(0.01)
        app.processEvents()

        # Pause -> Play lets user hear recorded progress mid-take without ending recording!
        assert not studio.preview_record.isEnabled()
        studio.pause.click()
        app.processEvents()
        assert studio.pause.text() == "Resume"
        assert studio.preview_record.isEnabled()

        studio.preview_record.click()
        deadline = time.monotonic() + 3.0
        while not previewed_audio or studio._previewing:
            app.processEvents()
            assert time.monotonic() < deadline
            time.sleep(0.01)
        assert previewed_audio[0] == 24000  # 0.5s recorded so far

        # Resume -> Stop saves the full combined take, and Play works on the saved WAV too.
        studio.pause.click()
        app.processEvents()
        assert studio.pause.text() == "Pause"
        studio.stop_record.click()

        deadline = time.monotonic() + 3.0
        while studio.busy is not None:
            app.processEvents()
            assert time.monotonic() < deadline
            time.sleep(0.01)
        app.processEvents()

        assert muted_during_record == [True]
        assert not studio.service.gate.muted
        assert studio.dataset.is_file()
        assert studio.export.isEnabled()
        assert studio.preview_record.isEnabled()

        # Play saved take after Stop
        studio.preview_record.click()
        deadline = time.monotonic() + 3.0
        while len(previewed_audio) < 2 or studio._previewing:
            app.processEvents()
            assert time.monotonic() < deadline
            time.sleep(0.01)
        assert previewed_audio[1] == 48000  # full 1.0s combined take
    finally:
        studio.service.enabled = False
        window.overlay.hide()
        window.save_timer.stop()
        studio.close()
        window.deleteLater()
        app.processEvents()
