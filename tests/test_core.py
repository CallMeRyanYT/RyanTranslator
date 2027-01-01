import json
from types import SimpleNamespace

import pytest

from ryantranslator.config import Config
from ryantranslator.core.pipeline import SpeechQueue
from ryantranslator.core.updates import check_release, is_newer


def test_config_round_trip(tmp_path):
    path = tmp_path / "custom" / "data.json"
    cfg = Config.load(path)
    assert cfg.preset == "gigaam_rnnt" and not cfg.all_russian
    assert cfg.translator == "web" and cfg.voice == "dmitry"
    assert cfg.silence_ms == 450 and cfg.future_context_ms == 320 and cfg.overlay.fade_seconds == 7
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
    assert cfg.threshold == 0.5 and not cfg.all_russian
    assert cfg.overlay.locked and cfg.overlay.x is None and cfg.overlay.opacity == 55
    assert cfg.overlay.text_color == "#FFFFFF" and cfg.overlay.font_size == 26
    assert cfg.preset == "gigaam_rnnt"
    assert cfg.translator == "web" and not cfg.all_russian
    assert cfg.master_key == "F9"


def test_versions():
    assert is_newer("v1.10.0", "1.9.0")
    assert is_newer("2.3.7") and not is_newer("2.3.6")
    for tag in ("v1.0.0", "0.9.0", "v9.0.0-rc1", "garbage", "v1.2.3 <img>"):
        assert not is_newer(tag)


def test_update_offline(monkeypatch):
    import requests

    def offline(*args, **kwargs):
        raise requests.Timeout

    monkeypatch.setattr(requests, "get", offline)
    assert not check_release()[1]


def test_queue_always_takes_the_latest_snapshot():
    q = SpeechQueue()
    for i in range(100):
        q.put(4, SimpleNamespace(id=1, final=False, end=i * 0.032))
    generation, item = q.take()
    assert generation == 4 and item.end == 99 * 0.032
    q.put(4, SimpleNamespace(id=1, final=False, end=3.2))
    assert not q.take()
    q.put(4, SimpleNamespace(id=1, final=True, end=3.232))
    assert q.take()[1].final
    q.clear()
    assert q.take() is None
