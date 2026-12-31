<p align="center"><img src="assets/mark.svg" alt="" width="72"></p>

# RyanTranslator

[![Release](https://img.shields.io/github/v/release/CallMeRyanYT/RyanTranslator?color=e11d48)](https://github.com/CallMeRyanYT/RyanTranslator/releases/latest)
[![Windows CI](https://github.com/CallMeRyanYT/RyanTranslator/actions/workflows/ci.yml/badge.svg)](https://github.com/CallMeRyanYT/RyanTranslator/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-MIT-202028)](LICENSE)
![Windows](https://img.shields.io/badge/Windows-10%20%7C%2011%20x64-0078d4)

**Read Russian voice chat in English and reply in Russian.** RyanTranslator puts animated subtitles over your game. Its independent virtual mic translates your English and speaks with a local voice profile or a stock Russian voice. Speech recognition runs locally. The default Web translator and Edge voice send text online.

[**Download for Windows**](https://github.com/CallMeRyanYT/RyanTranslator/releases/latest) · [Release notes](CHANGELOG.md) · [Report a bug](https://github.com/CallMeRyanYT/RyanTranslator/issues)

![Live Feed dashboard with illustrative Russian and English callouts](assets/dashboard.png)

*Dashboard preview with sample dialogue. Actual wording and processing times vary.*

## Start with subtitles

1. Download the **win64 ZIP** from [Releases](https://github.com/CallMeRyanYT/RyanTranslator/releases/latest). Compare `Get-FileHash .\RyanTranslator-*-win64.zip -Algorithm SHA256` in PowerShell with the published `SHA256SUMS.txt`. The executable is unsigned.
2. Quit any older copy from its tray menu. Extract the entire folder and open **RyanTranslator.exe**. Keep `_internal` beside it. Both master switches start off.
3. In **Audio & AI**, choose **System loopback** for playback through your selected output, or choose **Per-app loopback** and select Discord, Discord PTB, Discord Canary or Vesktop. Click **Refresh** after launching a new app. Per-app capture needs Windows build 20348 or later. If it fails, **System** in the live feed means the app is capturing the selected desktop output.
4. Press **F9** or click **Subtitles**. The first start verifies and downloads the selected speech model, OPUS and the local translator. Watch the progress indicator. For a dry run, use **Prepare model** or **Test subtitle**. Use borderless windowed games for overlay visibility.

![Example of the current line and two smaller, older lines](assets/captions.png)

Russian-only mode skips English speech and labels translations **(Russian)**. Spoken phrases get interim previews roughly once per second plus recognition time. The renderer reveals new words in a staggered sequence, cross-fades revisions, and moves older captions up at 78% and 62% scale. A fourth line fades away. Each line expires after seven seconds by default. Words follow incoming recognition updates, so they are not timed to individual syllables.

In **Overlay**, adjust the stack depth, outline, size, colors, background, original line, status indicator and expiry. Unlock to drag the frame or resize its sides. Lock it again for click-through. The latest 1,000 finished translations are kept in memory. Select a row and press Ctrl+C or use **Export .txt** to save the bilingual history before quitting.

## Game controls

| Control | Action |
| --- | --- |
| F8 (customizable) | Open Type-to-Speak. Enter sends English or direct Russian with `/ru `. Esc dismisses. |
| Alt+1 through Alt+6 | Play a cached Russian phrase into VC when soundboard shortcuts are enabled |
| Ctrl+Shift+C | Copy the latest English subtitle and its original text |
| Ctrl+Shift+R | Replay up to three recent subtitles for five seconds |
| F9 or left-click the tray icon | Toggle subtitles. A short HUD message confirms the change. |
| Ctrl+Shift+P | Alternate subtitle toggle |
| Ctrl+Shift+T | Show or hide captions without stopping recognition |
| Ctrl+Shift+L | Toggle click-through and positioning |
| Right Alt, held | Mute your cable feed and record English while the virtual mic is enabled |
| Release Right Alt | Translate and speak the Russian line |
| Esc or tap the hold key during playback | Cancel and return to normal microphone passthrough |

Use **Shortcuts** to change F9, check key registration, enable the draggable floating switch, unload models on pause or check for updates. The smaller dot on the floating switch is green when the mic is live. Closing the dashboard keeps the tray app running. Right-click its icon to reopen the dashboard, change either switch, lock the overlay or quit.

Turning subtitles off clears the overlay, stops capture and discards pending recognition. An in-flight native call can take a moment to return. Models stay warm by default. **Unload GPU on pause** releases idle shared models. Virtual Mic works independently and can still run inference while subtitles are off.

## Voice Studio

1. Install [VB-Cable from VB-Audio](https://vb-audio.com/Cable/) and restart Windows. Keep your headphones as the normal Windows playback device.
2. Select your real microphone and **CABLE Input** in **Voice Studio**. Match both devices to 48 kHz if Windows reports a format error.
3. In Discord → Voice & Video, choose **CABLE Output** as input. Try **Test locally** in headphones first. **Test to Discord VC**, Type-to-Speak and the soundboard send speech to the cable even with Virtual Mic off. These actions do not need microphone passthrough.
4. Enable **Virtual Mic** for live passthrough and push-to-translate. Hold Right Alt for the recording cue, speak English for up to 28 seconds and release. The mic stays muted during recording and, by default, during processing. The adjustable 150 ms release tail catches trailing syllables. The optional soft gate affects idle passthrough only. Use headphones for the local cue and sidetone.

### Choose a voice

- **Default Russian Voices** includes Dmitry (default) and Svetlana through Microsoft Edge. Edge decodes in memory and falls back to CPU Silero after 1.2 seconds or a connection failure. Choose Aidar, Eugene, Baya, Kseniya or Xenia directly to keep synthesis offline. Chill, Normal and Hyped apply −5%, +8% and +18% rates before conversion.
- **Ryan Profile (RVC)** converts the selected preset with your own trained model. Import a trusted Applio `.zip` or an exported inference `.pth`, then optionally choose a compatible FAISS `.index`. Pitch-guided v1 and v2 exports at 32, 40 and 48 kHz are supported. Training files beginning with G_ or D_ cannot be used. Use only voices you have permission to use. No personal model is bundled.
- First setup downloads the isolated Python 3.11 and PyTorch runtime, Silero and, for RVC, HuBERT and RMVPE. Allow several GB and wait for the loaded indicator. **Preload** runs a silent warm-up on CUDA fp16 or CPU fp32. **Unload** frees the converter until the next request. Missing or failed profiles fall back to your preset. Auto-Match Pitch compares the saved dataset or five seconds of microphone speech with the preset. Adjust pitch, index influence, consonant protection, RMS mix and pitch smoothing in Voice Studio.

### Reply without speaking

Press **F8** and type `Watch your left!` or `/ru Слева!`. Enter sends to the cable. Esc discards the draft. Direct Russian bypasses recognition and translation. For private offline typed Russian use a Silero voice. The Latin line under outgoing speech approximates pronunciation. Edit English names and Cyrillic pronunciations under **Slang & Names → Friend names**.

Use **Pre-Render All** to cache the six phrases. Editing a phrase or importing a profile refreshes the cache. Online voices send phrase text to Microsoft during rendering. **Play** and optional **Alt+1–6** use 48 kHz audio already in RAM, with zero synthesis work at keypress. Device startup, buffers and Discord still add playback latency. The live stage timer measures speech processing through PCM generation, excluding key release grace time and device playback.

### Record a training dataset

Turn Virtual Mic off. Choose your microphone and press **Start**. Speak naturally, pause as needed and **Stop** before seven minutes or let recording finish. Stop replaces the local dataset. **Export Clean Dataset WAV** removes long silences over 1.5 seconds, filters below 80 Hz and normalizes peaks to −1 dBFS in a mono 48 kHz PCM16 file. The [Applio notebook](https://colab.research.google.com/github/iahispano/applio/blob/main/assets/Applio.ipynb) opens separately. RyanTranslator never uploads the dataset.

## Speech and translation

| Preset | Model download | Use |
| --- | ---: | --- |
| Max Russian accent accuracy, default | 3.09 GB + 78 MB language check | Primarily Russian conversation and casual speech |
| Universal max accuracy | 3.09 GB | Mixed accents and Russian with English words |
| Ultra-fast Turbo | 1.62 GB | Faster previews and less GPU memory |

All three presets use the same full beam search. The capture path applies an 80 Hz high-pass filter, adaptive leveling, limiting and 352 ms of pre-roll before speech recognition. Silero finalizes after 450 ms of quiet by default, or around seven seconds of continuous speech. Adjust the VAD threshold and pause length in Audio & AI. Lowering the threshold can recover quiet speech and admit more noise. Very short speech, overlapping voices, slang, names and code-switching can still be missed or mistranslated.

- **Local Qwen3** uses the 4B Q4_K_M model (2.5 GB), six previous turns and matched slang hints. OPUS (310 MB) supplies fast Russian previews, including during downloads and heavy backlog. Completed phrases can be revised in place. On supported cards, Whisper uses CUDA float16 or int8_float16. llama.cpp uses Vulkan layers according to free GPU memory, with CPU fallback. The portable app may fetch another 1.28 GB of NVIDIA libraries.
- **Web** sends completed text to Google via deep-translator. Timeouts fall back to local Russian previews. The optional Google fallback for Qwen or a custom endpoint is off by default.
- **OpenAI-compatible endpoint** accepts an HTTPS base URL ending in `/v1`, or HTTP on localhost. Set your model name and optional session key, or use `RYANTRANSLATOR_API_KEY`. The endpoint receives recognized text, recent dialogue and matched dictionary hints. Confirm the endpoint before entering a key.
- **Offline OPUS** is a smaller Russian-to-English option. Pick another translator for the outgoing mic.
- **Slang & Names** lets you search and edit 235 built-in phrases or save custom jokes live. Other audio and AI settings apply after switching off and restarting the affected feature. Select **Auto-detect** for additional languages. **Hide English speech** defaults to on.

## Local data

Settings, downloaded models, optional voice libraries, dictionary edits and rotating diagnostics live under `%APPDATA%\RyanTranslator`. The app checks GitHub for updates. Recognition runs locally. Web, remote endpoint and Edge modes transmit text to the selected service. Tell participants how their speech is processed.

Live speech stays in memory. Explicit recordings live in `voice_profiles\dataset.wav`, imports in `voice_profiles\ryan_profile`, and rendered WAVs in `soundboard_cache`. Treat these as private. Older profile files are left untouched. Configuration never saves the endpoint key. Turning the app off does not uninstall VB-Cable.

## Run from source

Install [Python 3.11 x64](https://www.python.org/downloads/windows/) with the Windows launcher. In PowerShell, run the following in the repository directory.

```powershell
.\setup.bat
.\run.bat
```

Use `.\setup.bat --voice` to preinstall the optional speech synthesis environment. Setup tries CPU libraries if optional acceleration fails. Use `.\run_debug.bat` for console output.

### Test and build

```powershell
.\.venv\Scripts\ruff.exe check .
.\.venv\Scripts\pytest.exe -v
.\build_release.bat
```

The build smoke-tests the frozen app without recording audio or downloading models. Outputs are `dist\RyanTranslator\RyanTranslator.exe`, a versioned ZIP and `dist\SHA256SUMS.txt`. For an inference check, run the executable with `--self-test "path-to-russian.wav" --local` using 16 kHz mono PCM16. Add `--voice` to test Silero synthesis without playing audio. See `RyanTranslator.log` for results. On each push to `main`, GitHub Actions compares `src/ryantranslator/__init__.py` with the latest public version. Bump `__version__` and update `CHANGELOG.md` when a Windows release is ready. A newer stable version triggers tests, a packaged smoke test and a draft upload. The workflow checks the installer, ZIP and checksum file against GitHub’s asset digests before publishing as Latest. It then checks discovery from the previous version. Matching tags and manual runs are also supported. A manual in-app check distinguishes pending source changes from available Windows releases.

If a download fails, check disk space and access to Hugging Face, NVIDIA, PyPI and GitHub. Check `voice-install.log` for voice setup failures. For a disconnected device, turn off the affected switch, reconnect, refresh and select the device again.

## Credits

[MIT](LICENSE) © CallMeRyanYT. Powered by faster-whisper, CTranslate2, Silero VAD, PySide6 and [Helsinki-NLP OPUS-MT](https://huggingface.co/Helsinki-NLP/opus-mt-ru-en) via [Sams200's CTranslate2 conversion](https://huggingface.co/Sams200/opus-mt-ru-en). See [third-party notices](THIRD_PARTY.md).
