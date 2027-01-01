# Changelog

## v2.3.6 — Selected RVC Profile Display & Voice Speed Slider

- Saved the imported RVC `.pth` and `.index` filenames in profile metadata (`meta.json`) when importing checkpoints or ZIP exports.
- Displayed the active model and index right inside the **Ryan RVC Profile** card (`Selected model: ryan_voice_250e_4500s.pth • Index: ryan_voice.index`) and in the **Voice mode** selector (`Ryan Profile (RVC · ryan_voice_250e_4500s)`), so you can always tell which checkpoint is loaded.
- Remembered the last import folder in the **Import .pth or .zip** file dialog so switching between checkpoints in your voice folder takes one click.
- Added a **Voice speed** slider (`0.65x` – `1.60x`) in Voice Studio to make all Russian voices (Online Neural, Offline Silero, and Ryan RVC) speak faster or slower without distorting vocal pitch, synced live and persisted across restarts.

## v2.3.5 — Cancel Current Speech With Assigned Hotkey + Del

- Added **`Del`** as an instant cancel key for Push-to-Translate (`recording`, `processing`, and `speaking`) alongside `Esc`—so if someone talks over you while holding your PTT hotkey (e.g. `F1`), translating, or playing Russian speech, tapping **`Del`** (or pressing **`<PTT hotkey> + Del`**) immediately cancels it and restores normal mic passthrough with a subtle headphone cue.
- Prevented cancelling while holding the PTT key from accidentally starting a new recording or sending audio when you let go of the hotkey, and fixed cancelled playback status messages from being overwritten immediately.

## v2.3.4 — Reliable Web & Reverse Translation (Fix 429 TooManyRequests)

- Fixed `Reverse translation unavailable. Check internet or choose Local LLM.` (and subtitle `Web translation unavailable: TooManyRequests`) caused by Google returning `HTTP 429` to the `httpx` HTTP/2 client introduced in `v2.3.0`.
- Switched web translation to a persistent IPv4 keep-alive `requests.Session` (eliminating both `HTTP 429` blocks and Windows IPv6 connect stalls—warm translations now complete in ~125 ms) with automatic fallbacks to `clients5.google.com` and MyMemory.
- Separated forward subtitle and reverse Voice Mic (`EN → RU`) translation locks and gave reverse requests a 3.0 s budget so Push-to-Translate (`F1`), Type-to-speak (`F8`), and Voice Studio tests never get blocked by live subtitles or cold TLS handshakes.

## v2.3.3 — Unlimited Count-Up RVC Recorder & Pause-to-Play Preview

- Removed the 7-minute cap and `/ 7:00` bar from the **RVC dataset recorder**—it now counts up freely (`0:00`, `1:23`, …) with a live microphone level meter so you can record for any duration.
- Added a **Play** preview button right next to **Pause** and **Stop**: press **Pause → Play** mid-recording to listen to your progress in your headphones without losing the take (then press **Resume** to keep recording or **Stop** to save), or press **Play** after **Stop** to review the saved take.

## v2.3.2 — Allow RVC Dataset Recording While Virtual Mic Is Active

- Fixed **RVC dataset recorder → Start** (and **Auto-Match Pitch**) being locked out whenever Virtual Mic is turned on (including auto-start on launch).
- Recording a dataset take or pitch sample now works directly while Virtual Mic is live—temporarily muting VC passthrough during the take so Discord doesn't hear your recording script, then automatically unmuting when you stop.
- Added distinct disabled styling for primary buttons so disabled actions no longer appear clickable, and immediately show `"Recording"` as soon as capture begins.

## v2.3.1 — Live Per-App Discord Isolation (Never Translate Game Audio)

- Switching **Capture mode** (`System loopback` ↔ `Per-app loopback`) or changing the selected **Application** (e.g. `Discord.exe`) now hot-switches live capture immediately without stopping/restarting subtitles or reloading the speech model.
- Fixed Per-app loopback silently falling back to **System loopback** (which translated game audio instead of Discord) if the target app restarted, hadn't launched yet, or wasn't selected yet; on Windows 10 21H2+/11 it now waits cleanly and auto-reattaches to the chosen app.
- Auto-selects running voice apps (`Discord.exe`, `DiscordPTB.exe`, `DiscordCanary.exe`, `Vesktop.exe`) when switching to **Per-app loopback** with no app selected.
- Upgraded process discovery (`list_processes`) to inspect Windows Core Audio sessions (`IAudioSessionManager2`) so the actual audio-producing `Discord.exe` root PID and active audio apps always rank first.

## v2.3.0 — Streaming subtitles and shared mic recognition

- GigaAM-v4 RNN-T is the default speech engine. Audio & AI also offers GigaAM-v4 CTC, Multilingual-v2, three streaming contexts and three Whisper fallbacks. First use downloads the verified model and PyTorch runtime.
- Live drafts now appear while people speak. Russian-only mode filters English before translation. Enable Show English for mixed captions.
- Push-to-Translate shares GigaAM with subtitles and transcribes the mic buffer in memory. Changing engines unloads the previous one first.
- Whisper now confirms matching words on rolling windows. Both engines use speech conditioning, optional noise reduction and a separate translation worker.
- Added a phrase cache, pooled HTTP/2 translation, optional local Qwen refinement and live latency diagnostics.

## v2.2.0 — Voice Studio and Discord shortcuts

- New versions on main now trigger a Windows release. Manual update checks flag newer versions that are still awaiting an installer.
- Choose two online or five offline Russian presets and three delivery styles. Older settings migrate automatically.
- Import a trained RVC profile with optional index. Preload and tune local conversion, match pitch, record a dataset and export a cleaned WAV.
- Added F8 typed replies, six cached Alt+number reactions, editable friend pronunciations, outgoing phonetics, Ctrl+Shift+C copy and Ctrl+Shift+R replay.
- Added a configurable release tail, soft passthrough gate and separate RVC stage timing. Typed and cached speech can use VB-Cable without opening the mic.

## v2.1.3 — Eliminate Double Voice During Discord Screen Share

- Fixed friends hearing your voice doubled/echoed while screen-sharing with Virtual Mic enabled:
  - Added native Windows Core Audio `WasapiRenderStream` and `play_render_audio` in `audio/_wasapi.py` tagged with `AudioCategory_GameChat` (with `AudioCategory_Communications` fallback).
  - Windows Core Audio excludes `AudioCategory_GameChat` render streams from `VAD\Process_Loopback` (used by Discord Screen Share and OBS application capture) without triggering Windows communications ducking.
  - Routed both Virtual Mic passthrough/TTS (`CABLE Input`) and local sidetone/PTT cues (`router.monitor`) through screenshare-isolated `AudioCategory_GameChat` streams with bounded drift-proof ring buffering and automatic PortAudio fallback.

## v2.1.2 — Permanent Output Volume Recovery & Cache-Proof Auto-Updater

- Fixed missing **OUTPUT LEVEL** / dead loopback capture permanently:
  - Blocked accidental mouse-wheel scrolling on all dropdowns and sliders inside scrollable settings tabs (**Audio & AI**, **Overlay**, **Voice Studio**) so scrolling never silently flips **Output device**, **Whisper model**, or sliders.
  - Sorted loopback endpoints so the Windows default playback device is always listed first, real speakers/headsets next, and virtual endpoints (`Steam Streaming`, `VB-Cable`) last, and labeled index 0 with the active default device name.
  - Added automatic `v5` config recovery for configs previously wheel-scrolled onto a virtual loopback endpoint (`Steam Streaming`, `VB-Cable`).
  - Added a Windows Core Audio (`IAudioMeterInformation`) silent-stall self-healing watchdog that automatically reopens wedged WASAPI loopback streams, plus live wrong-device detection with a one-click **Use default output** button on **Live Feed**.
  - Made **Output device** changes apply live without stopping subtitles or reloading Whisper, and fixed a `pause_requested` race condition during PortAudio refresh in both subtitle loopback and voice mic workers.
- Fixed false **"You're up to date"** update checks permanently:
  - Added `Cache-Control: no-cache`, `Pragma: no-cache`, and `User-Agent` headers to GitHub update requests.
  - Added a zero-rate-limit, non-cached web redirect fallback (`github.com/.../releases/latest` + `SHA256SUMS.txt`) to defeat GitHub API's 60-second CDN cache and 60 req/hr unauthenticated rate limits.
  - Added a 30-minute background update check timer, auto-check when enabling startup checks, and visible `checked HH:MM:SS` feedback in **Shortcuts → Updates**.

## v2.1.1 — Smooth Subtitles & Upper-Slot Fixes

- Made subtitles smooth and final-only by default (`overlay.live_drafts = False`) so each utterance appears cleanly once instead of visibly rewriting ~10 times per sentence; added an optional **"Show live draft previews while speaking"** checkbox in the **Overlay** tab.
- Cleaned up default overlay stack to 2 lines (`max_lines = 2`: active 100% line + 70% previous line, auto-migrated in config `v4`) so older lines don't sit half-invisible.
- Fixed upper-slot subtitle refinement so late final translations never drop or get swallowed by active fade/expiry timers.
- Fixed `"(Russian)"` prefix `x`-pinning so captions stay symmetrically centered instead of jumping horizontally when rolling upward.

## v2.1.0 — Ultra-Low Latency, Strict Russian-Only Gate, Hot-Plug & Auto-Updater

- Cut subtitle latency from ~9.4s to **~0.76s** and Voice PTT latency from ~50s to **~0.76s**:
  - Defaulted Whisper STT to `large-v3-turbo` (`int8_float16`, `beam_size=1`, `best_of=1`, `temperature=0.0`, `condition_on_previous_text=False`, `without_timestamps=True`) with tighter 325ms VAD silence / 5s max chunking.
  - Added **Turbo Slang Mode** default translator (persistent HTTP keep-alive + `slang_glossary.json` pre/post-processor with instant OPUS fallback) and upgraded Local LLM mode to fast GPU `Qwen2.5-1.5B-Instruct-Q4_K_M` (`n_ctx=512`, `max_tokens=64`, `n_gpu_layers=-1`).
  - Switched Voice Mic default to zero-disk in-memory `edge-tts` (`ru-RU-DmitryNeural` / `ru-RU-SvetlanaNeural`, adjustable speed `+10%`, 1.2s timeout) with JIT-warmed 48 kHz Silero `v4_ru` offline fallback (~70ms on CPU, 0 GB VRAM).
  - Added live per-stage millisecond timing telemetry (`STT`, `LangGate`, `TR`, `TTS`, `Total`) in logs, Dashboard header, and Voice Studio.
- Added a strict **3-Layer Russian-Only Subtitle Gate** (pre-transcription `detect_language` probability gate, post-STT Cyrillic script ratio gate, and English-echo Levenshtein safety filter) with a **Russian-Only gate** strictness toggle (`Strict Russian-Only` vs `Allow Mixed Runglish`).
- Added Windows `Setup.exe` installer (Inno Setup 6, zero-UAC per-user install, Start Menu & optional Desktop/Startup integration) and SHA-256 verified in-app auto-updater with one-click Dashboard update banner.
- Added centralized `AudioDeviceManager` with true PortAudio backend re-initialization (`sounddevice` + `pyaudiowpatch`), 600ms debounced Windows Core Audio / `WM_DEVICECHANGE` hot-plug detection, name-based device persistence, `CABLE Input` disconnect muting, and automatic reconnect.
- Persisted `mic_enabled` so Virtual Mic passthrough resumes automatically on startup, and fixed `float64` vs `float32` dtype mismatch in Voice Studio local monitor playback.

## v2.0.0 — Full-Power Cinema & Voice Edition

- Animated word reveals and local corrections. The newest line sits below two smaller captions and a fading fourth slot. The renderer measures line height and outlines at display scale.
- Added F9, tray click, an optional floating switch, separate subtitle and mic controls, and warm idle or unload on pause.
- Added Russian-only filtering with an independent short-clip language check, a (Russian) label, audio leveling, 352 ms of pre-roll and three Large v3 presets.
- Added offline Qwen3-4B translation, six turns of context, fast OPUS previews, customizable endpoint support and 235 editable glossary entries.
- Added Voice Studio with English push-to-translate, a 48 kHz VB-Cable route, cancel and local monitoring, Russian Silero and optional Edge voices.
- Model files, CUDA libraries and the isolated voice runtime download on demand. Existing v1 defaults migrate to the Russian model and local translation. The former small, medium and direct-translation options are retired.

### Known limitations

Recognition can miss short, simultaneous or code-switched speech. Local translation and speech synthesis may take several seconds, especially during startup or with limited VRAM. VB-Cable setup and a Discord input change are required for outgoing calls. A third-party web voice or translation provider can be unavailable.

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
