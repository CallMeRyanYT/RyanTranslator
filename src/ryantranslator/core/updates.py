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
_REDIRECT_TAG_RE = re.compile(r"/releases/tag/(v?\d+\.\d+\.\d+)(?:[/?#]|$)")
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


def _request_headers(current: str, *, accept: str | None = None) -> dict[str, str]:
    headers = {
        "Cache-Control": "no-cache",
        "Pragma": "no-cache",
        "User-Agent": f"RyanTranslator/{current}",
    }
    if accept:
        headers["Accept"] = accept
    return headers


def _installer_name(tag: str) -> str:
    return f"RyanTranslator-v{tag.removeprefix('v')}-Setup.exe"


def _parse_installer_from_checksums(text: str) -> str:
    """Return the verified Setup.exe filename listed inside SHA256SUMS.txt, if present."""
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            continue
        digest, name = parts[0].strip(), parts[1].strip().lstrip("*")
        filename = Path(name).name
        if _SHA256_RE.fullmatch(digest) and _INSTALLER_RE.fullmatch(filename):
            return filename
    return ""


def _fetch_latest_via_web_redirect(current: str) -> tuple[bool, ReleaseInfo | None]:
    """Resolve the newest GitHub release via the non-rate-limited web redirect.

    Defeats GitHub API's 60-second CDN cache (`s-maxage=60`) and unauthenticated
    60 req/hr API rate limits by reading the 302 `Location` of `/releases/latest`.
    """
    try:
        with requests.get(
            LATEST,
            headers=_request_headers(current),
            allow_redirects=False,
            timeout=(3, 6),
        ) as resp:
            if resp.status_code not in (301, 302, 303, 307, 308):
                return False, None
            location = str(resp.headers.get("Location") or "").strip()
        match = _REDIRECT_TAG_RE.search(location)
        if not match:
            return False, None
        tag = match.group(1)
        if not is_newer(tag, current):
            return True, None

        html_url = f"https://github.com/{REPO}/releases/tag/{tag}"
        base = f"https://github.com/{REPO}/releases/download/{tag}"
        checksums_candidate = f"{base}/SHA256SUMS.txt"
        installer_name = ""
        installer_url = ""
        checksums_url = ""
        try:
            with requests.get(
                checksums_candidate,
                headers=_request_headers(current),
                timeout=(3, 6),
            ) as sums_resp:
                if sums_resp.status_code == 200:
                    parsed = _parse_installer_from_checksums(sums_resp.text)
                    if parsed == _installer_name(tag):
                        installer_name = parsed
                        installer_url = f"{base}/{parsed}"
                        checksums_url = checksums_candidate
        except requests.RequestException:
            pass

        return (
            True,
            ReleaseInfo(
                tag=tag,
                version=tag.lstrip("v"),
                html_url=html_url,
                installer_name=installer_name,
                installer_url=installer_url,
                checksums_url=checksums_url,
            ),
        )
    except (requests.RequestException, ValueError, KeyError, TypeError):
        return False, None


def _pending_version(current: str) -> str | None:
    """A source version is informational only. Never execute source or download a build from main."""
    try:
        with requests.get(
            f"https://raw.githubusercontent.com/{REPO}/main/src/ryantranslator/__init__.py",
            headers=_request_headers(current),
            timeout=(2, 4),
        ) as response:
            response.raise_for_status()
            match = re.search(r"""^__version__\s*=\s*["'](\d+\.\d+\.\d+)["']\s*$""", response.text, re.M)
            if match and is_newer(match[1], current):
                return "v" + match[1]
    except requests.RequestException:
        pass
    return None


def fetch_latest_release(
    current: str = __version__, *, check_pending: bool = False
) -> tuple[str, ReleaseInfo | None]:
    """Query GitHub Releases and return `(status_message, ReleaseInfo | None)`."""
    api_failed = False
    api_not_found = False
    api_info: ReleaseInfo | None = None
    try:
        with requests.get(
            f"https://api.github.com/repos/{REPO}/releases/latest",
            headers=_request_headers(current, accept="application/vnd.github+json"),
            timeout=(3, 6),
        ) as response:
            if response.status_code == 404:
                api_not_found = True
            else:
                response.raise_for_status()
                data = response.json()
                if not isinstance(data, dict):
                    raise ValueError("Invalid release response")
                tag = str(data["tag_name"]).strip()
                if not _TAG_RE.fullmatch(tag) or data.get("draft") or data.get("prerelease"):
                    raise ValueError("Invalid stable release")
                if is_newer(tag, current):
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
                            if url != f"{_TRUSTED_DOWNLOAD_PREFIX}{tag}/{name}":
                                continue
                            if name == _installer_name(tag):
                                installer_name = name
                                installer_url = url
                            elif name == "SHA256SUMS.txt":
                                checksums_url = url

                    api_info = ReleaseInfo(
                        tag=tag,
                        version=tag.lstrip("v"),
                        html_url=html_url,
                        installer_name=installer_name,
                        installer_url=installer_url,
                        checksums_url=checksums_url,
                        notes=str(data.get("body") or "").strip(),
                    )
                    if api_info.can_auto_update:
                        return f"Version {tag} is available", api_info
    except (requests.RequestException, ValueError, KeyError, TypeError):
        api_failed = True

    # Cross-check the non-cached, non-rate-limited web redirect whenever the API
    # returned up-to-date (could be 60s CDN cache), incomplete assets, or an error.
    web_ok, web_info = _fetch_latest_via_web_redirect(current)
    if web_info is not None:
        if api_info is not None and not web_info.can_auto_update:
            return f"Version {api_info.tag} is available", api_info
        return f"Version {web_info.tag} is available", web_info
    if api_info is not None:
        return f"Version {api_info.tag} is available", api_info

    if api_failed and not web_ok:
        return "Can’t reach GitHub. Check your connection and retry.", None
    if check_pending and (pending := _pending_version(current)):
        return f"{pending} is in the source code. No public installer yet.", None
    if api_not_found and not web_ok:
        return "No public release yet", None
    return "You’re up to date", None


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
