import json
from types import SimpleNamespace

import pytest

from ryantranslator.config import Config
from ryantranslator.core.pipeline import SpeechQueue
from ryantranslator.core.updates import check_release, is_newer


def test_config_round_trip(tmp_path):
    path = tmp_path / "custom" / "data.json"
    cfg = Config.load(path)
    assert cfg.preset == "large-v3-turbo" and cfg.source == "ru"
    assert cfg.translator == "web" and cfg.voice == "dmitry"
    assert cfg.silence_ms == 325 and cfg.strictness == "strict" and cfg.overlay.fade_seconds == 7
    cfg.overlay.x = -1200
    cfg.overlay.y = -42
    cfg.overlay.width = 1012
    cfg.device_name = "Наушники"
    cfg.save(path)
    assert Config.load(path) == cfg
    cfg.save(path)
    assert list(path.parent.iterdir()) == [path]


@pytest.mark.parametrize("broken", ["[", "null", "[]", "false", '{"preset":[],"overlay":null}'])
def test_corrupt_config(broken, tmp_path):
    path = tmp_path / "bad.json"
    path.write_text(broken)
    assert Config.load(path) == Config()


def test_bad_values_do_not_clobber_valid_preferences(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(
        json.dumps(
            {
                "threshold": 9,
                "direct": True,
                "source": "auto",
                "overlay": {
                    "x": False,
                    "locked": "yes",
                    "opacity": 96,
                    "text_color": "invalid",
                    "font_size": 26,
                },
            }
        )
    )
    cfg = Config.load(path)
    assert cfg.threshold == 0.5 and cfg.source == "auto"
    assert cfg.overlay.locked and cfg.overlay.x is None and cfg.overlay.opacity == 55
    assert cfg.overlay.text_color == "#FFFFFF" and cfg.overlay.font_size == 26
    assert cfg.preset == "large-v3-turbo"
    assert cfg.translator == "web" and cfg.hide_english
    assert cfg.master_key == "F9"


def test_versions():
    assert is_newer("v1.10.0", "1.9.0")
    assert is_newer("2.1.4") and not is_newer("2.1.3")
    for tag in ("v1.0.0", "0.9.0", "v9.0.0-rc1", "garbage", "v1.2.3 <img>"):
        assert not is_newer(tag)


def test_update_offline(monkeypatch):
    import requests

    def offline(*args, **kwargs):
        raise requests.Timeout

    monkeypatch.setattr(requests, "get", offline)
    assert not check_release()[1]


def test_queue_replaces_interims_before_dropping_finals():
    q = SpeechQueue(2)
    for i, final in [(1, False), (1, False), (1, True), (2, False), (2, True), (3, False)]:
        q.put(4, SimpleNamespace(id=i, final=final))
    for i in (1, 2):
        generation, item = q.take()
        assert generation == 4 and item.id == i and item.final
    q.put(5, SimpleNamespace(id=3, final=True))
    q.clear()
    assert q.take() is None
