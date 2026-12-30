<p align="center"><img src="assets/mark.svg" alt="" width="72"></p>

# RyanTranslator

[![Release](https://img.shields.io/github/v/release/CallMeRyanYT/RyanTranslator?color=e11d48)](https://github.com/CallMeRyanYT/RyanTranslator/releases/latest)
[![Windows CI](https://github.com/CallMeRyanYT/RyanTranslator/actions/workflows/ci.yml/badge.svg)](https://github.com/CallMeRyanYT/RyanTranslator/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-MIT-202028)](LICENSE)
![Windows](https://img.shields.io/badge/Windows-10%20%7C%2011%20x64-0078d4)

**Read Russian voice chat in English and reply in Russian.** RyanTranslator puts animated subtitles over your game. Its independent virtual mic translates your English and speaks with a local voice profile or a stock Russian voice. The default translation runs on your PC without an API key.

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
3. In Discord → Voice & Video, choose **CABLE Output** for input. Turn on **Mic EN → RU** in RyanTranslator. Check the mic level. Idle passthrough now sends your natural voice to the cable. When the mic is off, Discord receives no voice from RyanTranslator. Switch Discord back to the real mic for normal use without the app.

**To build your voice**, leave Virtual Mic off. Click **Record my voice (10 s)** and read the guided line naturally. Alternatively, import 5–15 seconds of your own clean English or Russian speech in WAV format. Play the sample, check the exact words in the script field, then click **Build voice profile**. Rebuild after replacing the sample. Use only a voice you have permission to use.

**To test**, type an English sentence. Playback defaults to your headphones. Selecting **Send test to VC** while the mic is enabled sends it to the cable. A virtual cable is optional for local testing. Wear headphones to keep the cue and monitor out of the physical microphone. Set the local sidetone, normalization, idle voice offload and hold key in Voice Studio. Mouse 4 and Mouse 5 are available.

**To talk**, hold the key, wait for the recording cue, then speak a short English phrase. The recording limit is 28 seconds. Release to translate. With default settings Discord hears silence while recording and processing, then Russian speech with short edge fades and volume matching. Disable **Mute while translating** only if you want live mic audio to pass through during processing. Cancel immediately with Esc.

| Voice | Where it runs | Setup |
| --- | --- | --- |
| My voice | Local Qwen3-TTS 0.6B Base, CUDA or CPU | Build a profile. Until then it uses Silero. |
| Aidar | Local Silero v4, CPU | No profile required |
| Dmitry or Svetlana | Microsoft Edge online | Sends Russian text to Microsoft. Uses Silero if synthesis fails. |

The optional voice environment installs separately on first local voice use, with managed Python 3.11, PyTorch and qwen-tts. CUDA wheels alone can exceed 3 GB. Qwen3-TTS weights and tokenizer add about 2.5 GB. Allow several minutes for first setup and additional disk space for unpacking. Installed voices warm up when the mic turns on. Cloning can still take several seconds per line. A fast stock voice is useful for short callouts.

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
- **Dictionary** lets you search and edit 235 built-in phrases or save custom jokes live. Other audio and AI settings apply after switching off and restarting the affected feature. Select **Auto-detect** for additional languages. **Hide English speech** defaults to on.

## Local data

Settings, downloaded models, optional voice libraries, dictionary edits and rotating diagnostics live under `%APPDATA%\RyanTranslator`. The app checks GitHub for updates. Default recognition and translation keep call audio and transcripts local. Web, remote endpoint and Edge modes transmit text to the selected service. Tell participants how their speech is processed.

Call audio stays in memory. Voice enrollment saves `voice_profiles\reference.wav` and a private `qwen3-0.6b.pt` prompt that includes the reference text. Treat both as sensitive. Quit the app and remove that folder to erase the profile. Generated playback uses temporary audio files. Configuration never saves the endpoint key. Turning the app off does not uninstall VB-Cable.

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

The build smoke-tests the frozen app without recording audio or downloading models. Outputs are `dist\RyanTranslator\RyanTranslator.exe`, a versioned ZIP and `dist\SHA256SUMS.txt`. For an inference check, run the executable with `--self-test "path-to-russian.wav" --local` using 16 kHz mono PCM16. Add `--voice` to test Silero synthesis without playing audio. See `RyanTranslator.log` for results. GitHub Actions tests main and publishes the Windows archive for matching version tags.

If a download fails, check disk space and access to Hugging Face, NVIDIA, PyPI and GitHub. Check `voice-install.log` for voice setup failures. For a disconnected device, turn off the affected switch, reconnect, refresh and select the device again.

## Credits

[MIT](LICENSE) © CallMeRyanYT. Powered by faster-whisper, CTranslate2, Silero VAD, PySide6 and [Helsinki-NLP OPUS-MT](https://huggingface.co/Helsinki-NLP/opus-mt-ru-en) via [Sams200's CTranslate2 conversion](https://huggingface.co/Sams200/opus-mt-ru-en). See [third-party notices](THIRD_PARTY.md).
