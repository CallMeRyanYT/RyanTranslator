# Third-party components

RyanTranslator's MIT license covers the application code. Its dependencies, data and downloaded models retain their own licenses. Package metadata and available license notices accompany the portable build under `_internal`. Exact model revisions and integrity checks are in [models.py](src/ryantranslator/ai/models.py).

## Speech and translation

- [OpenAI Whisper](https://github.com/openai/whisper), [faster-whisper](https://github.com/SYSTRAN/faster-whisper), [CTranslate2](https://github.com/OpenNMT/CTranslate2) and [Silero VAD](https://github.com/snakers4/silero-vad). The packaged speech detector comes from faster-whisper. The Whisper weights download separately from [Mobius Labs](https://huggingface.co/mobiuslabsgmbh/faster-whisper-large-v3-turbo) and [SYSTRAN](https://huggingface.co/SYSTRAN/faster-whisper-small) ([medium](https://huggingface.co/SYSTRAN/faster-whisper-medium)).
- [Helsinki-NLP / OPUS-MT Russian to English](https://huggingface.co/Helsinki-NLP/opus-mt-ru-en), University of Helsinki, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). RyanTranslator uses the [Sams200 CTranslate2 conversion](https://huggingface.co/Sams200/opus-mt-ru-en) with [SentencePiece](https://github.com/google/sentencepiece) and int8 inference.
- [ONNX Runtime](https://github.com/microsoft/onnxruntime), [NumPy](https://numpy.org/), [Hugging Face Tokenizers](https://github.com/huggingface/tokenizers) and [deep-translator](https://github.com/nidhaloff/deep-translator). Google Translate is a third-party service used in web mode. No affiliation with Google or Discord is implied.
- NVIDIA CUDA 12 runtime, cuBLAS and cuDNN are obtained separately from NVIDIA or PyPI. See the [NVIDIA CUDA toolkit terms](https://docs.nvidia.com/cuda/eula/index.html) and [cuDNN license](https://docs.nvidia.com/deeplearning/cudnn/backend/latest/reference/eula.html).

## Windows distribution

The portable build includes [CPython](https://www.python.org/downloads/), [PyInstaller](https://pyinstaller.org/), [PyAudioWPatch](https://github.com/s0d3s/PyAudioWPatch), [PortAudio](https://www.portaudio.com/), [psutil](https://github.com/giampaolo/psutil), [Requests](https://github.com/psf/requests) and their runtime dependencies.

[Qt and PySide6](https://www.qt.io/qt-for-python) are dynamically linked, using the open-source LGPLv3 option. Sources are available for [Qt 6.9.3](https://download.qt.io/archive/qt/6.9/6.9.3/single/) and [Qt for Python](https://code.qt.io/cgit/pyside/pyside-setup.git/tree/?h=v6.9.3). Other native dependencies include [soxr](https://github.com/dofuuz/python-soxr), [PyAV](https://github.com/PyAV-Org/PyAV) and its [FFmpeg libraries](https://github.com/PyAV-Org/pyav-ffmpeg). Users may replace the shared libraries with compatible builds and debug modifications. See the accompanying [LGPLv3](licenses/LGPL-3.0-only.txt) and [GPLv3](licenses/GPL-3.0-only.txt) texts.
