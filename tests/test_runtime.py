import hashlib
from threading import Event
from zipfile import ZipFile

import pytest
import requests

from ryantranslator.core import runtime


def test_only_verified_dll_installed(tmp_path):
    wheel = tmp_path / "test.whl"
    with ZipFile(wheel, "w") as package:
        package.writestr("nvidia/cublas/bin/example.dll", b"library")
        package.writestr("nvidia/cublas/bin/../../other.dll", b"no")
        package.writestr("nvidia/cublas/bin/run.exe", b"no")
    target = tmp_path / "runtime"
    with pytest.raises(ValueError, match="digest"):
        runtime._extract(wheel, target, "cublas", "wrong", Event())
    assert not target.exists()
    digest = hashlib.sha256(wheel.read_bytes()).hexdigest()
    runtime._extract(wheel, target, "cublas", digest, Event())
    manifest = (target / digest).read_text()
    assert manifest == "nvidia/cublas/bin/example.dll"
    assert (target / manifest).read_bytes() == b"library"
    assert len([f for f in target.rglob("*") if f.is_file()]) == 2


def test_download_failures_dont_disable_cpu(monkeypatch, tmp_path):
    monkeypatch.setattr(runtime.sys, "frozen", True, raising=False)
    monkeypatch.setattr(runtime, "has_gpu", lambda: True)
    monkeypatch.setattr(runtime, "data_dir", lambda: tmp_path)
    messages = []

    def unavailable(*args, **kwargs):
        raise requests.Timeout

    monkeypatch.setattr(requests, "get", unavailable)
    runtime.prepare_runtime(lambda text, value: messages.append(text), Event())
    assert "CPU" in messages[-1]
    stop = Event()
    stop.set()
    with pytest.raises(InterruptedError):
        runtime.prepare_runtime(lambda *args: None, stop)
