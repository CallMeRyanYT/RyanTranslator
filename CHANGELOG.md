# Changelog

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
