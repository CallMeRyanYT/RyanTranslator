"""Device metadata, normalization, matching, and snapshot diffing."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

DEFAULT_HOST_API = "Windows WASAPI"
_LOOPBACK_TAG = re.compile(r"\s*\[loopback\]\s*$", re.IGNORECASE)
_LOOPBACK_WORD = re.compile(r"\bloopback\b", re.IGNORECASE)
_LEADING_INDEX = re.compile(r"^\d+\s*-\s*")
_PAREN_INDEX = re.compile(r"\(\s*\d+\s*-\s*")
_WHITESPACE = re.compile(r"\s+")
_ROLE_PREFIX = re.compile(
    r"^(?:microphone(?:\s+array)?|headset\s+microphone|line\s+in|speakers|headphones|"
    r"headset\s+earphone|digital\s+audio(?:\s*\([^)]*\))?)\s*\((.+)\)$",
    re.IGNORECASE,
)


@dataclass
class DeviceSpec:
    """Persistent audio endpoint reference. Never stores ephemeral PortAudio indices."""

    device_name: str = ""
    host_api_name: str = DEFAULT_HOST_API
    direction: str = ""


@dataclass(frozen=True)
class DeviceInfo:
    """Live audio endpoint discovered from PortAudio."""

    index: int
    name: str
    host_api_name: str = DEFAULT_HOST_API
    direction: str = ""
    max_input_channels: int = 0
    max_output_channels: int = 0
    default_sample_rate: float = 48000.0
    is_default: bool = False
    is_loopback: bool = False

    @property
    def spec(self) -> DeviceSpec:
        return DeviceSpec(
            device_name=self.name,
            host_api_name=self.host_api_name,
            direction=self.direction,
        )


def is_cable_input(name: str) -> bool:
    folded = name.casefold()
    return folded.startswith("cable input") and ("vb-audio" in folded or "vb audio" in folded)


def is_virtual_playback_endpoint(name: str) -> bool:
    """Return True if a playback/loopback endpoint is a virtual bridge rather than real speakers."""
    folded = name.strip().casefold()
    if not folded:
        return False
    return any(
        marker in folded
        for marker in (
            "vb-audio",
            "vb audio",
            "cable input",
            "cable in ",
            "steam streaming",
            "virtual desktop",
            "voicemeeter",
        )
    )


def is_loopback_endpoint(name: str, info: dict | None = None) -> bool:
    """Return True if an input endpoint is a virtual loopback rather than a physical mic."""
    if info and info.get("isLoopbackDevice"):
        return True
    folded = name.strip().casefold()
    if not folded:
        return False
    if "[loopback]" in folded or _LOOPBACK_WORD.search(folded):
        return True
    return folded.startswith(("cable output", "stereo mix", "what u hear", "wave out mix"))


def normalize_device_name(name: str) -> str:
    """Normalize a Windows audio endpoint name across USB re-enumeration prefixes."""
    text = _LOOPBACK_TAG.sub("", name.strip())
    text = _LEADING_INDEX.sub("", text)
    text = _PAREN_INDEX.sub("(", text)
    return _WHITESPACE.sub(" ", text).strip().casefold()


def extract_hardware_name(name: str) -> str:
    """Extract the inner hardware device name (e.g. 'Razer Seiren Mini') when wrapped by role."""
    cleaned = _LOOPBACK_TAG.sub("", name.strip())
    match = _ROLE_PREFIX.match(cleaned)
    inner = match.group(1).strip() if match else cleaned
    inner = _LEADING_INDEX.sub("", inner)
    return _WHITESPACE.sub(" ", inner).strip()


def friendly_device_label(name: str) -> str:
    """Human-friendly short label for status messages (e.g. 'Razer Seiren Mini')."""
    label = extract_hardware_name(name)
    return label or _LOOPBACK_TAG.sub("", name.strip()) or name.strip()


def match_device(
    candidates: Sequence[DeviceInfo],
    target: DeviceSpec | str | None,
    *,
    host_api_name: str = "",
    direction: str = "",
) -> DeviceInfo | None:
    """Resolve a persisted device specification against live devices.

    Priority order:
      1. Exact name + matching host API
      2. Exact name (case-insensitive)
      3. Normalized name (ignoring Windows '2- ' USB re-enumeration prefixes & [Loopback] tags)
      4. Substring / hardware-name containment fallback
    """
    if isinstance(target, DeviceSpec):
        target_name = target.device_name.strip()
        target_api = (host_api_name or target.host_api_name).strip()
        target_dir = (direction or target.direction).strip()
    else:
        target_name = (target or "").strip()
        target_api = host_api_name.strip()
        target_dir = direction.strip()

    if not target_name:
        return None

    pool = [c for c in candidates if not target_dir or not c.direction or c.direction == target_dir]
    if not pool:
        return None

    def api_rank(cand: DeviceInfo) -> int:
        if not target_api:
            return 0
        return 0 if cand.host_api_name.casefold() == target_api.casefold() else 1

    # Tier 1: Exact name
    exact = [c for c in pool if c.name == target_name]
    if exact:
        return min(exact, key=lambda c: (api_rank(c), not c.is_default, c.index))

    # Tier 2: Case-insensitive exact name
    folded_target = target_name.casefold()
    folded = [c for c in pool if c.name.casefold() == folded_target]
    if folded:
        return min(folded, key=lambda c: (api_rank(c), not c.is_default, c.index))

    # Tier 3: Normalized exact match (handles '2- Razer Seiren Mini', 'Microphone (2- ...)', etc.)
    norm_target = normalize_device_name(target_name)
    if norm_target:
        normalized = [c for c in pool if normalize_device_name(c.name) == norm_target]
        if normalized:
            return min(normalized, key=lambda c: (api_rank(c), not c.is_default, c.index))

    # Tier 4: Hardware-name / substring fallback
    core_target = extract_hardware_name(target_name).casefold()
    scored: list[tuple[tuple[int, int, int, int], DeviceInfo]] = []
    for cand in pool:
        norm_cand = normalize_device_name(cand.name)
        core_cand = extract_hardware_name(cand.name).casefold()

        # Strong core hardware match (e.g. 'Razer Seiren Mini' <-> 'Microphone (2- Razer Seiren Mini)')
        if core_target and core_cand and core_target == core_cand:
            scored.append(((0, api_rank(cand), abs(len(norm_cand) - len(norm_target)), cand.index), cand))
            continue

        # Substring fallback on sufficiently specific names (length >= 4 avoids trivial false matches)
        shorter = min(len(norm_target), len(norm_cand))
        if shorter >= 4 and (norm_target in norm_cand or norm_cand in norm_target):
            scored.append(((1, api_rank(cand), abs(len(norm_cand) - len(norm_target)), cand.index), cand))
            continue

        core_shorter = min(len(core_target), len(core_cand))
        if core_shorter >= 4 and (core_target in core_cand or core_cand in core_target):
            scored.append(((2, api_rank(cand), abs(len(core_cand) - len(core_target)), cand.index), cand))

    if scored:
        scored.sort(key=lambda item: item[0])
        return scored[0][1]
    return None


@dataclass(frozen=True)
class DeviceSnapshot:
    """Point-in-time view of all audio devices across both PortAudio backends."""

    mics: tuple[DeviceInfo, ...] = ()
    cables: tuple[DeviceInfo, ...] = ()
    loopbacks: tuple[DeviceInfo, ...] = ()
    monitor_output: DeviceInfo | None = None
    default_mic_name: str = ""
    default_loopback_name: str = ""
    revision: int = 0
    sd_error: str = ""
    pa_error: str = ""

    def mic_map(self) -> dict[str, int]:
        return {dev.name: dev.index for dev in self.mics}

    def cable_map(self) -> dict[str, int]:
        return {dev.name: dev.index for dev in self.cables}

    def loopback_pairs(self) -> list[tuple[int, str]]:
        return [(dev.index, dev.name) for dev in self.loopbacks]


@dataclass(frozen=True)
class DeviceDiff:
    """Summary of device arrivals, removals, and default changes between two snapshots."""

    added_mics: tuple[DeviceInfo, ...] = ()
    removed_mics: tuple[DeviceInfo, ...] = ()
    added_cables: tuple[DeviceInfo, ...] = ()
    removed_cables: tuple[DeviceInfo, ...] = ()
    added_loopbacks: tuple[DeviceInfo, ...] = ()
    removed_loopbacks: tuple[DeviceInfo, ...] = ()
    default_changed: bool = False

    @property
    def has_changes(self) -> bool:
        return bool(
            self.added_mics
            or self.removed_mics
            or self.added_cables
            or self.removed_cables
            or self.added_loopbacks
            or self.removed_loopbacks
            or self.default_changed
        )

    def format_status(self) -> str:
        """Build a concise, non-intrusive status message describing device updates."""
        added = _unique_labels((*self.added_mics, *self.added_cables, *self.added_loopbacks))
        removed = _unique_labels(
            (*self.removed_mics, *self.removed_cables, *self.removed_loopbacks)
        )
        parts: list[str] = []
        if added:
            parts.append(f"{_join_labels(added)} connected")
        if removed:
            parts.append(f"{_join_labels(removed)} disconnected")
        if parts:
            return f"Audio devices updated: {'; '.join(parts)}"
        if self.default_changed:
            return "Audio devices updated: default audio device changed"
        return ""


def _unique_labels(devices: Sequence[DeviceInfo]) -> list[str]:
    seen: set[str] = set()
    labels: list[str] = []
    for dev in devices:
        label = friendly_device_label(dev.name)
        key = label.casefold()
        if label and key not in seen:
            seen.add(key)
            labels.append(label)
    return labels


def _join_labels(labels: Sequence[str]) -> str:
    if len(labels) <= 2:
        return ", ".join(labels)
    return f"{labels[0]}, {labels[1]} (+{len(labels) - 2} more)"


def compute_diff(previous: DeviceSnapshot | None, current: DeviceSnapshot) -> DeviceDiff:
    """Compare two snapshots by normalized device identity (ignoring index shifts)."""
    if previous is None:
        return DeviceDiff()

    def delta(
        old_items: Sequence[DeviceInfo], new_items: Sequence[DeviceInfo]
    ) -> tuple[tuple[DeviceInfo, ...], tuple[DeviceInfo, ...]]:
        old_by_key = {normalize_device_name(d.name): d for d in old_items}
        new_by_key = {normalize_device_name(d.name): d for d in new_items}
        added = tuple(d for k, d in new_by_key.items() if k not in old_by_key)
        removed = tuple(d for k, d in old_by_key.items() if k not in new_by_key)
        return added, removed

    added_mics, removed_mics = delta(previous.mics, current.mics)
    added_cables, removed_cables = delta(previous.cables, current.cables)
    added_loopbacks, removed_loopbacks = delta(previous.loopbacks, current.loopbacks)
    default_changed = (
        normalize_device_name(previous.default_mic_name)
        != normalize_device_name(current.default_mic_name)
        or normalize_device_name(previous.default_loopback_name)
        != normalize_device_name(current.default_loopback_name)
    )
    return DeviceDiff(
        added_mics=added_mics,
        removed_mics=removed_mics,
        added_cables=added_cables,
        removed_cables=removed_cables,
        added_loopbacks=added_loopbacks,
        removed_loopbacks=removed_loopbacks,
        default_changed=default_changed,
    )
