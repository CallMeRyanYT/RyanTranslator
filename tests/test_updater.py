import hashlib
import time
from pathlib import Path
from threading import Event

import pytest
import requests
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from ryantranslator.config import Config
from ryantranslator.core import updates
from ryantranslator.ui import preferences as prefs_mod
from ryantranslator.ui.dashboard import Dashboard


class _FakeResponse:
    def __init__(
        self,
        *,
        json_data=None,
        body: bytes = b"",
        status_code: int = 200,
        headers: dict[str, str] | None = None,
    ):
        self._json = json_data
        self._body = body
        self.status_code = status_code
        self.headers = {"Content-Length": str(len(body))}
        if headers:
            self.headers.update(headers)

    @property
    def text(self) -> str:
        return self._body.decode("utf-8", errors="replace")

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")

    def json(self):
        return self._json

    def iter_content(self, chunk_size=65536):
        for i in range(0, len(self._body), chunk_size):
            yield self._body[i : i + chunk_size]


def test_parse_sha256_sums_and_trusted_urls():
    digest = "a" * 64
    sums = (
        "# comment\n"
        f"{digest}  RyanTranslator-v2.2.0-Setup.exe\n"
        f"{'b' * 64} *dist/RyanTranslator-v2.2.0-win64.zip\n"
    )
    assert updates.parse_sha256_sums(sums, "RyanTranslator-v2.2.0-Setup.exe") == digest
    assert updates.parse_sha256_sums(sums, "RyanTranslator-v2.2.0-win64.zip") == "b" * 64
    assert updates.parse_sha256_sums(sums, "other.exe") is None

    untrusted = updates.ReleaseInfo(
        tag="v2.2.0",
        version="2.2.0",
        installer_name="RyanTranslator-v2.2.0-Setup.exe",
        installer_url="https://evil.example/RyanTranslator-v2.2.0-Setup.exe",
        checksums_url=f"https://github.com/{updates.REPO}/releases/download/v2.2.0/SHA256SUMS.txt",
    )
    assert not untrusted.can_auto_update


def test_fetch_latest_release_extracts_verified_setup_and_checksums(monkeypatch):
    base = f"https://github.com/{updates.REPO}/releases/download/v2.2.0"
    payload = {
        "tag_name": "v2.2.0",
        "html_url": f"https://github.com/{updates.REPO}/releases/tag/v2.2.0",
        "body": "Bug fixes",
        "assets": [
            {
                "name": "RyanTranslator-v2.2.0-Setup.exe",
                "browser_download_url": f"{base}/RyanTranslator-v2.2.0-Setup.exe",
            },
            {
                "name": "SHA256SUMS.txt",
                "browser_download_url": f"{base}/SHA256SUMS.txt",
            },
            {
                "name": "RyanTranslator-v2.2.0-win64.zip",
                "browser_download_url": f"{base}/RyanTranslator-v2.2.0-win64.zip",
            },
        ],
    }
    monkeypatch.setattr(requests, "get", lambda *a, **kw: _FakeResponse(json_data=payload))

    msg, info = updates.fetch_latest_release(current="2.1.0")
    assert msg == "Version v2.2.0 is available"
    assert info is not None and info.can_auto_update
    assert info.installer_name == "RyanTranslator-v2.2.0-Setup.exe"
    assert info.checksums_url == f"{base}/SHA256SUMS.txt"

    up_to_date_msg, none_info = updates.fetch_latest_release(current="2.2.0")
    assert up_to_date_msg == "You’re up to date" and none_info is None


def test_fetch_latest_release_defeats_stale_api_cache_and_rate_limit(monkeypatch):
    seen_headers = []
    sha = "c" * 64
    sums_body = f"{sha}  RyanTranslator-v2.1.1-Setup.exe\n".encode("ascii")

    # 1) API returns stale cached v2.1.0, while web redirect already points to v2.1.1.
    def stale_api_get(url, **kwargs):
        seen_headers.append(kwargs.get("headers") or {})
        if "api.github.com" in url:
            return _FakeResponse(json_data={"tag_name": "v2.1.0", "assets": []})
        if url == updates.LATEST:
            return _FakeResponse(
                status_code=302,
                headers={"Location": f"https://github.com/{updates.REPO}/releases/tag/v2.1.1"},
            )
        if url.endswith("SHA256SUMS.txt"):
            return _FakeResponse(body=sums_body)
        raise AssertionError(f"Unexpected URL {url}")

    monkeypatch.setattr(requests, "get", stale_api_get)
    msg, info = updates.fetch_latest_release(current="2.1.0")
    assert msg == "Version v2.1.1 is available"
    assert info is not None and info.can_auto_update
    assert info.installer_name == "RyanTranslator-v2.1.1-Setup.exe"
    assert any(h.get("Cache-Control") == "no-cache" for h in seen_headers)

    # 2) API returns HTTP 403 (rate-limited), while web redirect still resolves v2.1.1.
    def rate_limited_get(url, **kwargs):
        if "api.github.com" in url:
            return _FakeResponse(status_code=403)
        if url == updates.LATEST:
            return _FakeResponse(
                status_code=302,
                headers={"Location": f"https://github.com/{updates.REPO}/releases/tag/v2.1.1"},
            )
        if url.endswith("SHA256SUMS.txt"):
            return _FakeResponse(body=sums_body)
        raise AssertionError(f"Unexpected URL {url}")

    monkeypatch.setattr(requests, "get", rate_limited_get)
    msg2, info2 = updates.fetch_latest_release(current="2.1.0")
    assert msg2 == "Version v2.1.1 is available"
    assert info2 is not None and info2.can_auto_update

    # 3) Under 403 rate limit when already up-to-date, redirect confirms up-to-date cleanly.
    msg3, info3 = updates.fetch_latest_release(current="2.1.1")
    assert msg3 == "You’re up to date" and info3 is None


def test_download_update_verifies_sha256_rejects_mismatch_and_caches(monkeypatch, tmp_path):
    base = f"https://github.com/{updates.REPO}/releases/download/v2.2.0"
    installer_bytes = b"MZ" + b"\x00\x01\x02\x03" * 2048
    good_sha = hashlib.sha256(installer_bytes).hexdigest()
    release = updates.ReleaseInfo(
        tag="v2.2.0",
        version="2.2.0",
        installer_name="RyanTranslator-v2.2.0-Setup.exe",
        installer_url=f"{base}/RyanTranslator-v2.2.0-Setup.exe",
        checksums_url=f"{base}/SHA256SUMS.txt",
    )

    sums_body = f"{good_sha}  RyanTranslator-v2.2.0-Setup.exe\n".encode("ascii")
    calls = []

    def fake_get(url, **kwargs):
        calls.append(url)
        if url.endswith("SHA256SUMS.txt"):
            return _FakeResponse(body=sums_body)
        return _FakeResponse(body=installer_bytes)

    monkeypatch.setattr(requests, "get", fake_get)
    progress_events = []
    dest = updates.download_update(
        release, lambda m, p: progress_events.append((m, p)), Event(), dest_dir=tmp_path
    )
    assert dest == tmp_path / "RyanTranslator-v2.2.0-Setup.exe"
    assert dest.read_bytes() == installer_bytes
    assert progress_events[-1][1] == 100
    assert not (tmp_path / "RyanTranslator-v2.2.0-Setup.exe.part").exists()

    # Second call reuses the verified cached file without re-downloading the binary.
    calls.clear()
    dest2 = updates.download_update(release, None, Event(), dest_dir=tmp_path)
    assert dest2 == dest and len(calls) == 1 and calls[0].endswith("SHA256SUMS.txt")

    # Tampered download is rejected and cleaned up immediately.
    dest.unlink()
    bad_sums = f"{'0' * 64}  RyanTranslator-v2.2.0-Setup.exe\n".encode("ascii")
    monkeypatch.setattr(
        requests,
        "get",
        lambda url, **kw: _FakeResponse(body=bad_sums if url.endswith("SHA256SUMS.txt") else installer_bytes),
    )
    with pytest.raises(ValueError, match="SHA-256"):
        updates.download_update(release, None, Event(), dest_dir=tmp_path)
    assert not dest.exists() and not (tmp_path / "RyanTranslator-v2.2.0-Setup.exe.part").exists()


def test_installer_command_and_dashboard_update_banner(monkeypatch, tmp_path):
    exe = tmp_path / "RyanTranslator-v2.2.0-Setup.exe"
    exe.write_bytes(b"MZ")
    cmd = updates.installer_command(exe, silent=True, install_dir=Path(r"C:\Apps\RyanTranslator"))
    assert cmd[0] == str(exe)
    assert "/SILENT" in cmd and "/CLOSEAPPLICATIONS" in cmd and "/RESTARTAPPLICATIONS" in cmd
    assert "/DIR=C:\\Apps\\RyanTranslator" in cmd

    monkeypatch.setenv("APPDATA", str(tmp_path))
    app = QApplication.instance() or QApplication([])
    window = Dashboard(Config(visible=False), interactive=False)
    window.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
    window.show()
    app.processEvents()
    try:
        base = f"https://github.com/{updates.REPO}/releases/download/v2.2.0"
        rel = updates.ReleaseInfo(
            tag="v2.2.0",
            version="2.2.0",
            installer_name="RyanTranslator-v2.2.0-Setup.exe",
            installer_url=f"{base}/RyanTranslator-v2.2.0-Setup.exe",
            checksums_url=f"{base}/SHA256SUMS.txt",
        )
        window.prefs._update("Version v2.2.0 is available", rel)
        app.processEvents()
        assert window.update_banner.isVisible()
        assert not window.prefs.install_button.isHidden()
        assert "v2.2.0" in window.update_banner_text.text()

        launched = []
        quit_called = []
        monkeypatch.setattr(prefs_mod, "download_update", lambda *a, **kw: exe)
        monkeypatch.setattr(
            prefs_mod, "launch_installer", lambda path, **kw: launched.append((path, kw))
        )
        monkeypatch.setattr(window, "quit", lambda: quit_called.append(True))

        window.update_banner_install.click()
        deadline = time.monotonic() + 3.0
        while not launched:
            app.processEvents()
            assert time.monotonic() < deadline
            time.sleep(0.01)
        assert launched[0][0] == exe and launched[0][1]["silent"] is True
        assert quit_called == [True]
    finally:
        window.save_timer.stop()
        window._cleanup_audio_hooks()
        window.overlay.close()
        window.hide()
        window.deleteLater()
        app.processEvents()


def test_manual_check_reports_pending_source_version_without_offering_download(monkeypatch):
    def get(url, **kw):
        if "api.github.com" in url:
            return _FakeResponse(json_data={"tag_name": "v2.1.3"})
        if url == updates.LATEST:
            return _FakeResponse(status_code=302, headers={"Location": "/releases/tag/v2.1.3"})
        assert url.startswith("https://raw.githubusercontent.com/")
        return _FakeResponse(body=b'__version__ = "2.2.0"')

    monkeypatch.setattr(requests, "get", get)
    status, info = updates.fetch_latest_release("2.1.3", check_pending=True)
    assert info is None and "v2.2.0" in status and "No public installer" in status
    assert updates.fetch_latest_release("2.2.0", check_pending=True) == ("You’re up to date", None)


def test_release_never_installs_another_versions_binary(monkeypatch):
    def get(url, **kw):
        if "api.github.com" in url:
            base = f"https://github.com/{updates.REPO}/releases/download/v2.2.0"
            names = ["RyanTranslator-v2.1.3-Setup.exe", "SHA256SUMS.txt"]
            assets = [dict(name=n, browser_download_url=f"{base}/{n}") for n in names]
            return _FakeResponse(json_data={"tag_name": "v2.2.0", "assets": assets})
        if url == updates.LATEST:
            return _FakeResponse(status_code=302, headers={"Location": "/releases/tag/v2.2.0"})
        return _FakeResponse(body=b"0" * 64 + b"  RyanTranslator-v2.1.3-Setup.exe")

    monkeypatch.setattr(requests, "get", get)
    _, info = updates.fetch_latest_release("2.1.3")
    assert info and not info.can_auto_update
