# Third-party components

RyanTranslator's MIT license covers the application code. Its dependencies, data and downloaded models retain their own licenses. Package metadata and available license notices accompany the portable build under `_internal`. Exact model revisions and integrity checks are in [models.py](src/ryantranslator/ai/models.py) and the [model manifest](src/ryantranslator/config/model_manifest.json).

## Speech and translation

- [GigaAM-v4](https://huggingface.co/ai-sage/GigaAM-v4) RNN-T and CTC and [GigaAM-Multilingual-v2](https://huggingface.co/ai-sage/GigaAM-Multilingual-v2) by ai-sage are downloaded separately with their implementation and license files. The pinned snapshots use Transformers, PyTorch, torchaudio, SentencePiece, OmegaConf, SoundFile and tqdm. The web translator uses [HTTPX](https://www.python-httpx.org/) with HTTP/2 support.

- [OpenAI Whisper](https://github.com/openai/whisper), [faster-whisper](https://github.com/SYSTRAN/faster-whisper), [CTranslate2](https://github.com/OpenNMT/CTranslate2) and [Silero VAD](https://github.com/snakers4/silero-vad). The packaged speech detector comes from faster-whisper. The Whisper weights download separately from [Mobius Labs](https://huggingface.co/mobiuslabsgmbh/faster-whisper-large-v3-turbo) and [SYSTRAN](https://huggingface.co/Systran/faster-whisper-large-v3) with the [Russian fine-tune](https://huggingface.co/bzikst/faster-whisper-large-v3-russian) and a [small language detector](https://huggingface.co/Systran/faster-whisper-tiny).
- [Helsinki-NLP / OPUS-MT Russian to English](https://huggingface.co/Helsinki-NLP/opus-mt-ru-en), University of Helsinki, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). RyanTranslator uses the [Sams200 CTranslate2 conversion](https://huggingface.co/Sams200/opus-mt-ru-en) with [SentencePiece](https://github.com/google/sentencepiece) and int8 inference.
- [ONNX Runtime](https://github.com/microsoft/onnxruntime), [NumPy](https://numpy.org/), [Hugging Face Tokenizers](https://github.com/huggingface/tokenizers) and [deep-translator](https://github.com/nidhaloff/deep-translator). Google Translate is a third-party service used in web mode. No affiliation with Google or Discord is implied.
- NVIDIA CUDA 12 runtime, cuBLAS and cuDNN are obtained separately from NVIDIA or PyPI. See the [NVIDIA CUDA toolkit terms](https://docs.nvidia.com/cuda/eula/index.html) and [cuDNN license](https://docs.nvidia.com/deeplearning/cudnn/backend/latest/reference/eula.html).

## Local language and voice engines

- [Qwen3-4B GGUF](https://huggingface.co/Qwen/Qwen3-4B-GGUF) runs with [llama.cpp](https://github.com/ggml-org/llama.cpp) and [llama-cpp-python](https://github.com/abetlen/llama-cpp-python). The Windows package includes CPU and Vulkan backends from the same llama-cpp-python release. Model weights download separately.
- The optional speech runtime uses [uv](https://github.com/astral-sh/uv), [PyTorch](https://pytorch.org/), [Transformers](https://github.com/huggingface/transformers), [Silero v4 Russian](https://github.com/snakers4/silero-models), [RVC inference modules](https://pypi.org/project/rvc-python/0.1.5/), [HuBERT and RMVPE weights](https://huggingface.co/lj1995/VoiceConversionWebUI) and optional [FAISS](https://github.com/facebookresearch/faiss). Review upstream terms before using these models commercially.
- [python-sounddevice](https://github.com/spatialaudio/python-sounddevice) uses PortAudio. [edge-tts](https://github.com/rany2/edge-tts) communicates with Microsoft's speech service only when selected. [VB-Cable](https://vb-audio.com/Cable/) is a separate driver installed by the user.

## Windows distribution

The portable build includes [CPython](https://www.python.org/downloads/), [PyInstaller](https://pyinstaller.org/), [PyAudioWPatch](https://github.com/s0d3s/PyAudioWPatch), [PortAudio](https://www.portaudio.com/), [psutil](https://github.com/giampaolo/psutil), [Requests](https://github.com/psf/requests) and their runtime dependencies.

[Qt and PySide6](https://www.qt.io/qt-for-python) are dynamically linked, using the open-source LGPLv3 option. Sources are available for [Qt 6.9.3](https://download.qt.io/archive/qt/6.9/6.9.3/single/) and [Qt for Python](https://code.qt.io/cgit/pyside/pyside-setup.git/tree/?h=v6.9.3). Other native dependencies include [soxr](https://github.com/dofuuz/python-soxr), [PyAV](https://github.com/PyAV-Org/PyAV) and its [FFmpeg libraries](https://github.com/PyAV-Org/pyav-ffmpeg). Users may replace the shared libraries with compatible builds and debug modifications. See the accompanying [LGPLv3](licenses/LGPL-3.0-only.txt) and [GPLv3](licenses/GPL-3.0-only.txt) texts.
