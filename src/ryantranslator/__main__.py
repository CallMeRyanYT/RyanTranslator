"""Desktop entry point and packaged-build diagnostics."""

import logging
import os
import sys
from logging.handlers import RotatingFileHandler
from multiprocessing import freeze_support
from pathlib import Path

from ryantranslator import __version__
from ryantranslator.config import Config, data_dir


def configure_logging():
    root = data_dir()
    root.mkdir(parents=True, exist_ok=True)
    handlers = [
        RotatingFileHandler(
            root / "RyanTranslator.log", maxBytes=1_000_000, backupCount=2, encoding="utf-8"
        )
    ]
    if sys.stderr:
        handlers.append(logging.StreamHandler())
    logging.basicConfig(
        level=logging.INFO,
        handlers=handlers,
        format="%(asctime)s %(levelname)s [%(threadName)s] %(message)s",
    )

    if os.getenv("RYANTRANSLATOR_DEBUG"):
        logging.getLogger("ryantranslator.core.pipeline").setLevel(logging.DEBUG)

    def report(kind, value, tb):
        logging.error("Unhandled exception", exc_info=(kind, value, tb))

    sys.excepthook = report


def self_test(window, wav: Path | None):
    """Exercise frozen imports and native extensions without opening audio devices."""
    import edge_tts
    import numpy as np
    import sentencepiece
    import sounddevice
    from deep_translator import GoogleTranslator
    from faster_whisper import WhisperModel

    from ryantranslator.ai import detect_device
    from ryantranslator.ai.translator import cpu_backend
    from ryantranslator.audio import Segmenter
    from ryantranslator.audio.signal import Resampler
    from ryantranslator.ui.hud import tray_icon
    from ryantranslator.voice_mic import tts

    if getattr(sys, "frozen", False):
        cpu_backend()
        import llama_cpp

        os.environ.pop("LLAMA_CPP_LIB_PATH", None)
        os.environ.pop("MTMD_CPP_LIB", None)
        from ryantranslator.ai import gigaam_stt

        if not Path(gigaam_stt.__file__).with_name("gigaam_worker.py").is_file():
            raise RuntimeError("Missing GigaAM runtime worker")
        if not llama_cpp.Llama or not all(
            Path(tts.__file__).with_name(name).is_file() for name in ("worker.py", "rvc_engine.py")
        ):
            raise RuntimeError("Missing native model components")
    if tray_icon(True).isNull() or not (edge_tts.Communicate and sounddevice.Stream):
        raise RuntimeError("Missing voice or tray components")
    if not (WhisperModel and sentencepiece.SentencePieceProcessor and GoogleTranslator):
        raise RuntimeError("AI libraries missing")
    detector = Segmenter()
    detector.feed(np.zeros(512, dtype=np.float32))
    Resampler(48000, 2).convert(bytes(4800 * 4))
    window.preview()
    window.overlay.hide()
    if window.windowIcon().isNull() or window.stack.count() != 6:
        raise RuntimeError("Dashboard resources missing")
    device = detect_device()
    logging.info("Self-test passed on %s", device)
    if "--voice" in sys.argv:
        from threading import Event

        voices = tts.Voices()
        try:
            audio = voices.synthesize(
                "Проверка звука.",
                Config(voice="aidar"),
                lambda text, percent: logging.info("%s %d%%", text, percent),
                Event(),
            )
            if len(audio) < 4800 or not np.isfinite(audio).all() or not np.any(audio):
                raise RuntimeError("Voice engine returned empty audio")
            logging.info("Voice test passed on %s", voices.backend)
        finally:
            voices.close()
    if wav:
        import wave
        from threading import Event
        from time import perf_counter

        from ryantranslator.ai import Engine

        with wave.open(str(wav)) as reader:
            if (reader.getframerate(), reader.getnchannels(), reader.getsampwidth()) != (16000, 1, 2):
                raise ValueError("Supply 16 kHz mono PCM16 WAV for the speech test")
            audio = np.frombuffer(reader.readframes(16000 * 7), dtype="<i2").astype(np.float32) / 32768
        stop = Event()
        cfg = Config(translator="local" if "--local" in sys.argv else "offline")
        model = Engine(cfg, lambda text, percent: logging.info("%s %d%%", text, percent), stop)
        try:
            if cfg.translator == "local":
                qwen = model.translator.qwen
                while qwen.loading:
                    stop.wait(0.1)
                if not qwen.ready:
                    raise RuntimeError(qwen.status)
                logging.info("Local model loaded: %s", qwen.status)
            for _ in range(2):
                start = perf_counter()
                result = model.recognize(audio, True, stop)
                if not result or not result.original:
                    raise RuntimeError("No usable caption detected in test WAV")
                if cfg.translator == "local" and not result.backend.startswith(
                    ("Qwen2.5", "Qwen3", "Phrase cache")
                ):
                    raise RuntimeError("Local LLM test fell back to another provider")
                logging.info(
                    "Speech test passed on %s in %d ms (STT %d, TR %d)",
                    model.device,
                    (perf_counter() - start) * 1000,
                    result.stt_ms,
                    result.tr_ms,
                )
        finally:
            model.close()


def main() -> int:
    diagnostic = len(sys.argv) > 1 and sys.argv[1] == "--self-test"
    if diagnostic:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    configure_logging()
    from PySide6.QtGui import QIcon
    from PySide6.QtNetwork import QLocalServer, QLocalSocket
    from PySide6.QtWidgets import QApplication

    from ryantranslator.ai import setup_cuda
    from ryantranslator.ui.dashboard import Dashboard
    from ryantranslator.ui.style import ASSETS, STYLE

    setup_cuda()
    app = QApplication([sys.argv[0]])
    app.setApplicationName("RyanTranslator")
    app.setApplicationVersion(__version__)
    app.setWindowIcon(QIcon(str(ASSETS / "RyanTranslator.ico")))
    app.setQuitOnLastWindowClosed(False)
    app.setStyle("Fusion")
    app.setStyleSheet(STYLE)
    if diagnostic:
        self_test(
            Dashboard(Config(), interactive=False),
            Path(sys.argv[2]) if len(sys.argv) > 2 and not sys.argv[2].startswith("--") else None,
        )
        return 0

    # One app per user. A second launch reopens the hidden tray window.
    server = QLocalServer(app)
    server.setSocketOptions(QLocalServer.SocketOption.UserAccessOption)
    name = f"RyanTranslator-{os.environ.get('USERNAME', 'local')}"
    other = QLocalSocket()
    other.connectToServer(name)
    if other.waitForConnected(350):
        other.disconnectFromServer()
        return 0
    if not server.listen(name):
        logging.warning("Could not listen for second launch: %s", server.errorString())

    mutex = None
    if sys.platform == "win32":
        import ctypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        mutex = kernel32.CreateMutexW(None, False, "RyanTranslator-SingleInstance")

    window = Dashboard(Config.load())

    def restore():
        while server.hasPendingConnections():
            server.nextPendingConnection().deleteLater()
        window.restore()

    server.newConnection.connect(restore)
    window.show()
    try:
        return app.exec()
    finally:
        if mutex and sys.platform == "win32":
            ctypes.WinDLL("kernel32", use_last_error=True).CloseHandle(mutex)


if __name__ == "__main__":
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w", encoding="utf8")
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w", encoding="utf8")
    freeze_support()
    sys.exit(main())
