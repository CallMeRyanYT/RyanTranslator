# Changelog

## v2.0.0 — Full-Power Cinema & Voice Edition

- Animated word reveals and local corrections. The newest line sits below two smaller captions and a fading fourth slot. The renderer measures line height and outlines at display scale.
- Added F9, tray click, an optional floating switch, separate subtitle and mic controls, and warm idle or unload on pause.
- Added Russian-only filtering with an independent short-clip language check, a (Russian) label, audio leveling, 352 ms of pre-roll and three Large v3 presets.
- Added offline Qwen3-4B translation, six turns of context, fast OPUS previews, customizable endpoint support and 235 editable glossary entries.
- Added Voice Studio with English push-to-translate, a 48 kHz VB-Cable route, cancel and local monitoring, a local Qwen3-TTS profile, Russian Silero and optional Edge voices.
- Model files, CUDA libraries and the isolated voice runtime download on demand. Existing v1 defaults migrate to the Russian model and local translation. The former small, medium and direct-translation options are retired.

### Known limitations

Recognition can miss short, simultaneous or code-switched speech. Local translation and voice cloning may take several seconds, especially during startup or with limited VRAM. VB-Cable setup and a Discord input change are required for outgoing calls. A third-party web voice or translation provider can be unavailable.

## v1.0.0

Initial Windows x64 release.

- Added WASAPI output capture, optional per-process loopback, output metering and automatic fallback to desktop audio.
- Added streaming Silero speech detection, partial captions, silence finalization and common hallucination filters.
- Added Balanced, Gaming and Max accuracy Whisper presets with automatic CUDA selection and CPU int8 fallback.
- Added text-only web translation, local OPUS-MT fallback, offline mode and optional direct translation for medium.
- Added a movable click-through overlay, adjustable cinema styling, bilingual transcript history and text export.
- Added system tray controls, global hotkeys, persistent preferences and GitHub update checks.
- Added Windows CI and a portable release build with checksum and frozen executable tests.

### Known limitations

Free web translation may be rate-limited. Offline two-stage translation covers Russian to English. Translations can lose context or mishandle names. CPU mode can fall behind live speech. Games in exclusive fullscreen can hide the overlay. The portable executable is unsigned.
