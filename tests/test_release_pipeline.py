"""Release decisions, draft validation and client behavior during publishing."""

import hashlib
import runpy
from pathlib import Path

import pytest

release = runpy.run_path(str(Path(__file__).resolve().parents[1] / "tools/release.py"))


def test_main_bump_publishes_once_and_never_downgrades():
    should_publish = release["needs_release"]
    assert should_publish("v2.2.0", "v2.1.3", "refs/heads/main")
    assert should_publish("v2.10.0", "v2.9.9", "refs/tags/v2.10.0")
    assert not should_publish("v2.2.0", "v2.2.0", "refs/heads/main")
    assert not should_publish("v2.1.3", "v2.2.0", "refs/heads/main")
    for ref in ("refs/heads/feature", "refs/tags/v2.2.1"):
        with pytest.raises(ValueError):
            should_publish("v2.2.0", "v2.1.3", ref)


def test_only_publish_matching_draft_with_both_verified_packages(tmp_path):
    tag = "v2.2.0"
    lines = []
    for suffix in ("Setup.exe", "win64.zip"):
        file = tmp_path / f"RyanTranslator-{tag}-{suffix}"
        file.write_bytes(suffix.encode())
        lines.append(hashlib.sha256(file.read_bytes()).hexdigest() + "  " + file.name)
    sums = tmp_path / "SHA256SUMS.txt"
    sums.write_text("\n".join(lines), encoding="ascii")
    expected = release["checksums"](tmp_path, tag)
    assets = [
        dict(name=name, digest="sha256:" + sha, state="uploaded") for name, sha in expected.items()
    ]
    draft = dict(draft=True, tag_name=tag, target_commitish="commit", assets=assets)
    verify = release["verify_upload"]
    verify(draft, tag, "commit", expected)
    for change in (
        {"draft": False},
        {"assets": assets[1:]},
        {"target_commitish": "other"},
        {"tag_name": "v2.1.3"},
    ):
        with pytest.raises(ValueError):
            verify(draft | change, tag, "commit", expected)
    assets[0]["digest"] = "sha256:" + "0" * 64
    with pytest.raises(ValueError):
        verify(draft, tag, "commit", expected)
    sums.write_text(lines[1], encoding="ascii")
    with pytest.raises(ValueError):
        release["checksums"](tmp_path, tag)
