"""GitHub release checks and SHA-256 verified auto-updater."""

from __future__ import annotations

import hashlib
import os
import re
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from threading import Event

import requests
from packaging.version import InvalidVersion, Version

from ryantranslator import __version__
from ryantranslator.config import data_dir

REPO = "CallMeRyanYT/RyanTranslator"
LATEST = f"https://github.com/{REPO}/releases/latest"
_TRUSTED_DOWNLOAD_PREFIX = f"https://github.com/{REPO}/releases/download/"
_TRUSTED_RELEASE_PREFIX = f"https://github.com/{REPO}/releases/"
_TAG_RE = re.compile(r"v?\d+\.\d+\.\d+")
_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_INSTALLER_RE = re.compile(r"^RyanTranslator-v\d+\.\d+\.\d+-Setup\.exe$", re.IGNORECASE)
_MAX_CHECKSUMS_BYTES = 1024 * 1024
_MAX_INSTALLER_BYTES = 700 * 1024 * 1024
_DETACHED_FLAGS = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(
    subprocess, "CREATE_NEW_PROCESS_GROUP", 0
)


@dataclass(frozen=True)
class ReleaseInfo:
    """Validated GitHub release metadata for in-app updates."""

    tag: str
    version: str
    html_url: str = LATEST
    installer_name: str = ""
    installer_url: str = ""
    checksums_url: str = ""
    notes: str = ""

    @property
    def can_auto_update(self) -> bool:
        return bool(
            self.installer_name
            and _is_trusted_download_url(self.installer_url)
            and _is_trusted_download_url(self.checksums_url)
        )


def is_newer(tag: str, current: str = __version__) -> bool:
    if not _TAG_RE.fullmatch(tag):
        return False
    try:
        return Version(tag) > Version(current)
    except InvalidVersion:
        return False


def _is_trusted_download_url(url: str) -> bool:
    return isinstance(url, str) and url.startswith(_TRUSTED_DOWNLOAD_PREFIX)


def _is_trusted_release_url(url: str) -> bool:
    return isinstance(url, str) and url.startswith(_TRUSTED_RELEASE_PREFIX)


def parse_sha256_sums(text: str, filename: str) -> str | None:
    """Extract the expected SHA-256 hex digest for `filename` from SHA256SUMS.txt."""
    target = Path(filename).name.casefold()
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            continue
        digest, name = parts[0].strip(), parts[1].strip().lstrip("*")
        if _SHA256_RE.fullmatch(digest) and Path(name).name.casefold() == target:
            return digest.lower()
    return None


def fetch_latest_release(current: str = __version__) -> tuple[str, ReleaseInfo | None]:
    """Query GitHub Releases and return `(status_message, ReleaseInfo | None)`."""
    try:
        with requests.get(
            f"https://api.github.com/repos/{REPO}/releases/latest",
            headers={"Accept": "application/vnd.github+json"},
            timeout=(3, 6),
        ) as response:
            if response.status_code == 404:
                return "No public release yet", None
            response.raise_for_status()
            data = response.json()
            if not isinstance(data, dict):
                raise ValueError("Invalid release response")
            tag = str(data["tag_name"]).strip()
        if not is_newer(tag, current):
            return "You’re up to date", None

        raw_html = str(data.get("html_url") or "")
        html_url = raw_html if _is_trusted_release_url(raw_html) else LATEST
        installer_name = ""
        installer_url = ""
        checksums_url = ""
        assets = data.get("assets")
        if isinstance(assets, list):
            for asset in assets:
                if not isinstance(asset, dict):
                    continue
                name = str(asset.get("name") or "").strip()
                url = str(asset.get("browser_download_url") or "").strip()
                if not _is_trusted_download_url(url):
                    continue
                if _INSTALLER_RE.fullmatch(name):
                    installer_name = name
                    installer_url = url
                elif name.casefold() == "sha256sums.txt":
                    checksums_url = url

        info = ReleaseInfo(
            tag=tag,
            version=tag.lstrip("v"),
            html_url=html_url,
            installer_name=installer_name,
            installer_url=installer_url,
            checksums_url=checksums_url,
            notes=str(data.get("body") or "").strip(),
        )
        return f"Version {tag} is available", info
    except (requests.RequestException, ValueError, KeyError, TypeError):
        return "Can’t reach GitHub. Check your connection and retry.", None


def check_release() -> tuple[str, bool]:
    """Backwards-compatible release check returning `(message, newer_available)`."""
    message, info = fetch_latest_release()
    return message, info is not None


def _check_stop(stop: Event | None) -> None:
    if stop is not None and stop.is_set():
        raise InterruptedError("Update cancelled")


def download_update(
    release: ReleaseInfo,
    progress: Callable[[str, int], None] | None = None,
    stop: Event | None = None,
    *,
    dest_dir: Path | None = None,
    max_bytes: int = _MAX_INSTALLER_BYTES,
) -> Path:
    """Download `release`'s Setup.exe and verify its SHA-256 against SHA256SUMS.txt."""
    if not release.can_auto_update:
        raise ValueError("This release does not include a verifiable Setup.exe installer.")
    report = progress or (lambda _msg, _pct: None)
    _check_stop(stop)

    report("Fetching release checksums…", 0)
    with requests.get(release.checksums_url, timeout=(5, 15), stream=True) as resp:
        resp.raise_for_status()
        raw = bytearray()
        for chunk in resp.iter_content(65536):
            _check_stop(stop)
            raw.extend(chunk)
            if len(raw) > _MAX_CHECKSUMS_BYTES:
                raise ValueError("Release checksum file is unexpectedly large.")
    expected_sha256 = parse_sha256_sums(raw.decode("utf-8", errors="replace"), release.installer_name)
    if not expected_sha256:
        raise ValueError(f"SHA256SUMS.txt does not contain a checksum for {release.installer_name}.")

    target_dir = dest_dir or (data_dir() / "updates")
    target_dir.mkdir(parents=True, exist_ok=True)
    safe_name = Path(release.installer_name).name
    final_path = target_dir / safe_name
    part_path = target_dir / f"{safe_name}.part"

    # Reuse already-verified installer if it is already on disk.
    if final_path.is_file():
        with final_path.open("rb") as existing:
            if hashlib.file_digest(existing, "sha256").hexdigest().lower() == expected_sha256:
                report("Update installer verified", 100)
                return final_path

    hasher = hashlib.sha256()
    downloaded = 0
    last_percent = -1
    report(f"Downloading {release.tag}…", 0)
    try:
        with requests.get(release.installer_url, timeout=(8, 30), stream=True) as resp:
            resp.raise_for_status()
            total = int(resp.headers.get("Content-Length") or 0)
            with part_path.open("wb") as out:
                for chunk in resp.iter_content(262144):
                    _check_stop(stop)
                    if not chunk:
                        continue
                    downloaded += len(chunk)
                    if downloaded > max_bytes:
                        raise ValueError("Downloaded update exceeds maximum allowed size.")
                    out.write(chunk)
                    hasher.update(chunk)
                    if total > 0:
                        pct = min(99, downloaded * 100 // total)
                        if pct != last_percent:
                            last_percent = pct
                            report(f"Downloading {release.tag}…", pct)
        report("Verifying SHA-256 signature…", 99)
        actual_sha256 = hasher.hexdigest().lower()
        if actual_sha256 != expected_sha256:
            raise ValueError("Downloaded installer failed SHA-256 verification.")
        os.replace(part_path, final_path)
    except Exception:
        part_path.unlink(missing_ok=True)
        raise

    report("Update verified • launching installer…", 100)
    return final_path


def detect_install_dir() -> Path | None:
    """Return the current installed app folder when running as a frozen Inno Setup install."""
    if not getattr(sys, "frozen", False):
        return None
    exe_dir = Path(sys.executable).resolve().parent
    if (exe_dir / "unins000.exe").is_file():
        return exe_dir
    return None


def installer_command(
    installer_path: Path,
    *,
    silent: bool = True,
    install_dir: Path | None = None,
) -> list[str]:
    """Construct safe Inno Setup CLI arguments for silent or interactive upgrade."""
    cmd = [str(installer_path)]
    if silent:
        cmd.extend(
            [
                "/SILENT",
                "/SUPPRESSMSGBOXES",
                "/NORESTART",
                "/SP-",
                "/CLOSEAPPLICATIONS",
                "/RESTARTAPPLICATIONS",
            ]
        )
    else:
        cmd.append("/CLOSEAPPLICATIONS")
    if install_dir is not None:
        cmd.append(f"/DIR={install_dir}")
    return cmd


def launch_installer(
    installer_path: Path,
    *,
    silent: bool = True,
    install_dir: Path | None = None,
) -> subprocess.Popen:
    """Launch a verified Setup.exe detached so the app can exit and upgrade cleanly."""
    path = Path(installer_path)
    if not path.is_file() or path.suffix.lower() != ".exe":
        raise ValueError("Installer executable not found.")
    cmd = installer_command(path, silent=silent, install_dir=install_dir)
    return subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        close_fds=True,
        creationflags=_DETACHED_FLAGS,
    )
