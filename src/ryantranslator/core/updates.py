"""Version checks only. NEVER execute a downloaded release or trust remote HTML."""

import re

import requests
from packaging.version import InvalidVersion, Version

from ryantranslator import __version__

REPO = "CallMeRyanYT/RyanTranslator"
LATEST = f"https://github.com/{REPO}/releases/latest"


def is_newer(tag: str, current: str = __version__) -> bool:
    if not re.fullmatch(r"v?\d+\.\d+\.\d+", tag):
        return False
    try:
        return Version(tag) > Version(current)
    except InvalidVersion:
        return False


def check_release() -> tuple[str, bool]:
    try:
        with requests.get(
            f"https://api.github.com/repos/{REPO}/releases/latest",
            headers={"Accept": "application/vnd.github+json"},
            timeout=(3, 5),
        ) as response:
            if response.status_code == 404:
                return "No public release yet", False
            response.raise_for_status()
            tag = response.json()["tag_name"]
        if is_newer(tag):
            return f"Version {tag} is available", True
        return "You’re up to date", False
    except (requests.RequestException, ValueError, KeyError, TypeError):
        return "Can’t reach GitHub. Check your connection and retry.", False
