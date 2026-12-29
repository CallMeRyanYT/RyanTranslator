<p align="center"><img src="assets/mark.svg" alt="" width="72"></p>

# RyanTranslator

[![Release](https://img.shields.io/github/v/release/CallMeRyanYT/RyanTranslator?color=e11d48)](https://github.com/CallMeRyanYT/RyanTranslator/releases/latest)
[![Windows CI](https://github.com/CallMeRyanYT/RyanTranslator/actions/workflows/ci.yml/badge.svg)](https://github.com/CallMeRyanYT/RyanTranslator/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-MIT-202028)](LICENSE)
![Windows](https://img.shields.io/badge/Windows-10%20%7C%2011%20x64-0078d4)

**Read Russian voice chat in English while you play.** RyanTranslator listens to Discord or your desktop output and draws live subtitles over your game. Speech recognition runs on your PC. No account, subscription or API key is required.

[**Download for Windows**](https://github.com/CallMeRyanYT/RyanTranslator/releases/latest) · [Release notes](CHANGELOG.md) · [Report a bug](https://github.com/CallMeRyanYT/RyanTranslator/issues)

![Live Feed dashboard with illustrative Russian and English callouts](assets/dashboard.png)

*Dashboard preview with sample dialogue. Actual wording and processing times vary.*

## Start in four steps

1. Download the **win64 ZIP** from [Releases](https://github.com/CallMeRyanYT/RyanTranslator/releases/latest). Extract the whole folder, keeping `_internal` beside `RyanTranslator.exe`. The portable app is unsigned. Verify the ZIP with the release's `SHA256SUMS.txt` using `Get-FileHash .\RyanTranslator-*-win64.zip -Algorithm SHA256` in PowerShell.
2. Run **RyanTranslator.exe**. The first launch downloads and verifies Balanced and the local translator, about **1.93 GB**. Compatible NVIDIA systems also download about **1.28 GB** of CUDA libraries. Allow several GB of free disk space for unpacking. Progress appears in Live Feed and Audio & AI. Capture waits for you to press Start.
3. In **Audio & AI**, choose **System loopback** for everything playing through an output device, or **Per-app loopback** and select Discord, Discord PTB or Vesktop. Click **Refresh** if you opened Discord after starting the app. For fully local translation choose **100% Local Offline** before starting.
4. Click **Test subtitle** to position the overlay, then **Start live translation**. Play some Russian speech and check the output meter. Use **Borderless Windowed** mode for games. Exclusive fullscreen can hide desktop overlays.

> **What gets captured?** The app opens playback loopback only. It never opens your microphone. Anything routed to your output, including microphone monitoring, can be heard. Per-app capture requires Windows build 20348 or later. If the app exits or activation fails, RyanTranslator switches to the selected system output. Check the source beside the listening indicator.

## Make it yours

- **Captions** appear as dimmed interim text about once per second while someone speaks. Silero VAD finalizes after 450 ms of quiet by default or after roughly seven seconds of continuous speech. Recognition time is additional. A filter removes common silence hallucinations and obvious repetition.
- **Overlay Style** lets you adjust the text, outline, background, fade delay and one to four English rows. Add a smaller original line or a status dot. Unlock the crimson frame, drag it across displays and resize it from either side. Lock it again so clicks pass through.
- **Live Feed** keeps the latest 1,000 finalized captions in memory. Click a row's copy icon or press Ctrl+C on a selected row for the English line. Export both languages and timestamps to UTF-8 text before quitting.
- **Audio & AI** changes apply on the next start. Keep Russian selected for Russian calls. Use Auto-detect and Hide English speech for mixed calls. Short clips, background music, overlapping voices, names and slang can cause mistakes.
- **Tray mode** keeps translation running when the dashboard closes. Open it again from the tray or launch the app again. Choose **Quit** in the tray menu to exit. **Hotkeys & Updates** checks GitHub at startup and on demand.

| Shortcut | Action |
| --- | --- |
| Ctrl+Shift+T | Show or hide the overlay |
| Ctrl+Shift+L | Lock click-through or unlock positioning |
| Ctrl+Shift+P | Pause or resume translation |

## Models and privacy

| Preset | Whisper | Approx. model download | Best for |
| --- | --- | ---: | --- |
| Balanced (default) | large-v3-turbo | 1.62 GB | Everyday Russian calls |
| Gaming | small | 486 MB | VRAM pressure or slower CPUs |
| Max accuracy | medium | 1.53 GB | Trying a different recognizer or direct translation |

Only the chosen preset is prepared. Switch presets and select **Prepare model** to cache another. The two-stage path also uses a 310 MB Russian-to-English OPUS-MT model. Whisper uses CTranslate2 with `int8_float16` on supported CUDA devices and `int8` on CPU. Stop live translation to unload the speech model. Performance varies with speech length, model, driver and other GPU workloads. The STT and TR values measure processing time, excluding the wait for speech and silence.

**Default web mode** sends recognized text to Google Translate through deep-translator. Audio stays local. Russian interim captions are translated locally. Completed Russian phrases get a web translation attempt with a 1.5-second deadline. If the service is slow, unavailable or rate-limited, OPUS-MT translates locally and web requests back off for 30 seconds. Free web translation has no availability guarantee.

**Local offline mode** keeps speech and text on the PC. It works without a connection after model setup. Automatic update checks still try to reach GitHub. The offline model translates Russian only. Auto-detected English can pass through or be hidden. Other languages need a working web translator or compatible direct translation. Only **medium** offers direct Whisper translation. Both **large-v3-turbo** and **small** always transcribe before translation.

Settings, model files, optional CUDA libraries and rotating diagnostics live under `%APPDATA%\RyanTranslator\`. Audio is processed in memory. Transcript history is saved only when you export it. Let people in your call know how their speech is being processed.

## Run from source

Install [Python 3.11 x64](https://www.python.org/downloads/windows/) with the Windows Python launcher. Run from PowerShell in the project directory.

```powershell
.\setup.bat
.\run.bat
```

Setup creates `.venv`, installs the pinned dependencies and NVIDIA wheels, reports the detected device and runs a startup check. Use `.\run_debug.bat` for console output. A CPU-only environment can instead install `requirements-dev.txt` without the optional `requirements-cuda.txt`.

### Test and build

```powershell
.\.venv\Scripts\ruff.exe check .
.\.venv\Scripts\pytest.exe -v
.\build_release.bat
```

The build smoke-tests the frozen executable without capturing audio or fetching models. Outputs are `dist\RyanTranslator\RyanTranslator.exe`, a versioned win64 ZIP and `dist\SHA256SUMS.txt`. The ZIP includes the small Silero detector. Speech and translation model weights are downloaded at runtime.

GitHub Actions runs the Windows suite on pushes and pull requests to main. A version tag matching `src/ryantranslator/__init__.py` builds, tests and publishes the ZIP and checksum. Manual runs use the version from the selected commit.

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| Meter stays flat | Play audio, verify Discord's output device and select the same device in Audio & AI. Refresh and restart translation after a change. |
| Game audio appears | Select the Discord process tree. If Live Feed says System, the app fell back to desktop capture. Restart Discord, refresh the list and select it again. |
| Captions arrive late | Try Gaming, choose local translation and reduce Pause to finalize. CPU recognition can take several seconds. |
| Speech is missed | Lower the VAD threshold. For false triggers, raise it or isolate the app. Direct translation may omit short utterances. Try two-stage mode. |
| CUDA is unavailable | Check the NVIDIA driver, free VRAM and restart. If a download failed, reconnect and prepare again. CPU fallback is automatic. |
| Nothing appears over the game | Press Ctrl+Shift+T, use Test subtitle and reset the position in Overlay Style. Use borderless mode. |
| Hotkey has no effect | Check its registration in Hotkeys & Updates. Another application may already own that shortcut. |
| Startup or download fails | Extract the entire ZIP, check free space and HTTPS access to Hugging Face, NVIDIA and PyPI, then inspect `%APPDATA%\RyanTranslator\RyanTranslator.log`. |

## Credits

[MIT](LICENSE) © CallMeRyanYT. Powered by faster-whisper, CTranslate2, Silero VAD, PySide6 and [Helsinki-NLP OPUS-MT](https://huggingface.co/Helsinki-NLP/opus-mt-ru-en) via [Sams200's CTranslate2 conversion](https://huggingface.co/Sams200/opus-mt-ru-en). See [third-party notices](THIRD_PARTY.md).
