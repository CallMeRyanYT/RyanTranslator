"""Plan stable Windows releases and publish only verified, complete drafts."""

import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from runpy import run_path

TAG = "v" + run_path("src/ryantranslator/__init__.py")["__version__"]
DIST = Path("dist")


def version(tag):
    if not re.fullmatch(r"v\d+\.\d+\.\d+", tag):
        raise ValueError(f"Expected a stable release tag, got {tag!r}")
    return tuple(map(int, tag[1:].split(".")))


def needs_release(tag, latest, ref):
    if ref not in ("refs/heads/main", "refs/tags/" + tag):
        raise ValueError(f"Use main or the matching {tag} tag")
    return version(tag) > version(latest)


def api(path, method="GET", **fields):
    url = f"repos/{os.environ['GITHUB_REPOSITORY']}/releases{path}"
    args = ["gh", "api", url, "--method", method]
    if fields:
        args.extend(["--input", "-"])
    return json.loads(
        subprocess.check_output(args, input=json.dumps(fields).encode() if fields else None)
    )


def plan():
    latest = api("/latest")["tag_name"]
    if not needs_release(TAG, latest, os.environ["GITHUB_REF"]):
        print(f"Skipping {TAG}. Latest public release is {latest}.")
        return
    if subprocess.check_output(["git", "tag", "--list", TAG]).strip():
        sha = subprocess.check_output(["git", "rev-list", "-n", "1", TAG], text=True).strip()
        if sha != os.environ["GITHUB_SHA"]:
            raise ValueError(f"{TAG} already points to another commit")
    print(f"Planning Windows upgrade from {latest} to {TAG}")
    with Path(os.environ["GITHUB_OUTPUT"]).open("a", encoding="utf8") as out:
        print(f"tag={TAG}", file=out)
        print(f"previous={latest}", file=out)


def checksums(folder, tag):
    expected = {}
    for suffix in ("Setup.exe", "win64.zip", ""):
        name = f"RyanTranslator-{tag}-{suffix}" if suffix else "SHA256SUMS.txt"
        path = folder / name
        if not path.stat().st_size:
            raise ValueError(f"Empty release asset {name}")
        with path.open("rb") as f:
            expected[name] = hashlib.file_digest(f, "sha256").hexdigest()
    sums = (folder / "SHA256SUMS.txt").read_text("ascii").splitlines()
    if sorted(sums) != sorted(
        f"{sha}  {name}" for name, sha in expected.items() if name != "SHA256SUMS.txt"
    ):
        raise ValueError("SHA256SUMS.txt must match both Windows packages")
    return expected


def verify_upload(release, tag, sha, expected):
    if not release["draft"] or release["tag_name"] != tag or release["target_commitish"] != sha:
        raise ValueError("Only a draft for this exact build may be published")
    assets = {a["name"]: a.get("digest") for a in release["assets"] if a["state"] == "uploaded"}
    if assets != {name: "sha256:" + digest for name, digest in expected.items()}:
        raise ValueError("Uploaded release assets differ from the tested files")


def publish():
    sha = os.environ["GITHUB_SHA"]
    if not needs_release(TAG, api("/latest")["tag_name"], os.environ["GITHUB_REF"]):
        raise ValueError("Release superseded")
    expected = checksums(DIST, TAG)
    notes = Path("CHANGELOG.md").read_text("utf8").split("\n## ")
    entry = next((s for s in notes if s.split()[0] == TAG), TAG)
    body = (
        f"Install **RyanTranslator-{TAG}-Setup.exe** or extract **RyanTranslator-{TAG}-win64.zip** "
        "for portable use.\n\n" + entry.partition("\n")[2].strip()
    )
    draft = next((r for r in api("?per_page=100") if r["tag_name"] == TAG), None)
    if draft is None:
        draft = api(
            "",
            "POST",
            tag_name=TAG,
            target_commitish=sha,
            draft=True,
            name=f"RyanTranslator {entry.splitlines()[0]}",
            body=body,
        )
    if not draft["draft"] or draft["target_commitish"] != sha:
        raise ValueError(f"Refusing to replace an existing release or unrelated draft for {TAG}")
    subprocess.run(
        ["gh", "release", "upload", TAG, "--clobber", *(str(DIST / name) for name in expected)],
        check=True,
    )
    path = f"/{draft['id']}"
    verify_upload(api(path), TAG, sha, expected)
    result = api(path, "PATCH", draft=False, prerelease=False, make_latest="true")
    print(result["html_url"])


if __name__ == "__main__":
    {"plan": plan, "publish": publish}[sys.argv[1]]()
