"""One coordinator owns the inference engine and the two upstream audio threads."""

import logging
import time
from collections import deque
from copy import deepcopy
from threading import Condition, Event, Lock, Thread

from PySide6.QtCore import QObject, Signal

from ryantranslator.config import Config, data_dir
from ryantranslator.core.runtime import prepare_runtime


class SpeechQueue:
    """Keep the latest interim for each utterance. Final captions take priority."""

    def __init__(self, capacity=4):
        self._items = deque(maxlen=capacity)
        self._ready = Condition()

    def put(self, generation, item):
        with self._ready:
            if self._items and self._items[-1][1].id == item.id:
                self._items.pop()
            if not item.final and len(self._items) == self._items.maxlen:
                return
            self._items.append((generation, item))
            self._ready.notify()

    def take(self):
        with self._ready:
            if not self._items:
                self._ready.wait(0.1)
            return self._items.popleft() if self._items else None

    def clear(self):
        with self._ready:
            self._items.clear()
            self._ready.notify_all()


class Session(QObject):
    progress = Signal(str, int)
    device = Signal(str)
    status = Signal(str)
    level = Signal(float)
    translating = Signal(bool)
    caption = Signal(int, object, bool)
    failed = Signal(str)
    finished = Signal()

    def __init__(self, config: Config, prepare_only: bool = False):
        super().__init__()
        self.config = deepcopy(config)
        self.prepare_only = prepare_only
        self.stop = Event()
        self.paused = Event()
        self.generation = 0
        self._queue = SpeechQueue()
        self._ring = None
        self._workers = []
        self._stream_lock = Lock()
        self.thread = Thread(target=self._run, name="inference", daemon=True)

    def set_paused(self, paused: bool):
        with self._stream_lock:
            self._reset_stream()
            if paused:
                self.paused.set()
            else:
                self.paused.clear()

    def _reset_stream(self):
        self.generation += 1
        if self._ring is not None:
            self._ring.clear()
        self._queue.clear()

    def cancel(self):
        self.stop.set()
        self._queue.clear()

    def _run(self):
        engine = None
        try:
            prepare_runtime(self.progress.emit, self.stop)
            from ryantranslator.ai import Engine, detect_device, setup_cuda
            from ryantranslator.ai.models import prepare_models

            setup_cuda()
            cfg = self.config
            if self.prepare_only:
                prepare_models(
                    data_dir() / "models", cfg.preset, cfg.use_direct, self.progress.emit, self.stop
                )
                self.device.emit(detect_device())
                self.progress.emit("Models ready", 100)
                return

            from ryantranslator import audio

            engine = Engine(
                data_dir() / "models",
                cfg.preset,
                cfg.translator,
                cfg.source,
                cfg.hide_english,
                cfg.use_direct,
                self.progress.emit,
                self.stop,
            )
            if self.stop.is_set():
                return
            self.device.emit(engine.device)
            self._ring = audio.AudioRing()
            for target in (self._segment, self._capture):
                worker = Thread(target=self._guarded, args=(target,), name=target.__name__, daemon=True)
                worker.start()
                self._workers.append(worker)
            while not self.stop.is_set():
                entry = self._queue.take()
                if not entry or self.paused.is_set():
                    continue
                generation, item = entry
                if generation != self.generation or self.stop.is_set():
                    continue
                self.translating.emit(True)
                result = engine.recognize(item.audio, item.final)
                self.translating.emit(False)
                if not self.stop.is_set() and generation == self.generation:
                    self.device.emit(engine.device)
                    self.caption.emit(generation, result, item.final)
        except Exception as exc:
            self._error(exc)
        finally:
            self.cancel()
            for worker in self._workers:
                worker.join()
            try:
                if engine is not None:
                    engine.close()
            except Exception:
                logging.exception("Failed to unload speech model")
            self.finished.emit()

    def _guarded(self, target):
        try:
            target()
        except Exception as exc:
            self._error(exc)

    def _error(self, exc):
        if not self.stop.is_set():
            logging.exception("Session stopped")
            self.failed.emit(str(exc) or type(exc).__name__)
            self.cancel()

    def _capture(self):
        from ryantranslator.audio import capture, meter

        last = 0.0

        def receive(chunk):
            nonlocal last
            with self._stream_lock:
                if self.paused.is_set() or self.stop.is_set():
                    return
                self._ring.write(chunk)
            now = time.monotonic()
            if now - last >= 0.04:
                self.level.emit(meter(chunk))
                last = now

        def route_changed(text):
            # A reconnect or app-to-system fallback starts a new speech context.
            with self._stream_lock:
                self._reset_stream()
            self.status.emit(text)

        cfg = self.config
        process = cfg.mode == "process"
        capture(
            cfg.device_index,
            cfg.process_id if process else None,
            self.stop,
            receive,
            route_changed,
            device_name=cfg.device_name,
            process_name=cfg.process_name if process else "",
        )
        if not self.stop.is_set():
            raise RuntimeError("The output stream closed. Refresh the devices and start again.")

    def _segment(self):
        from ryantranslator.audio import Segmenter

        detector = Segmenter(self.config.threshold, self.config.silence_ms)
        generation = self.generation
        while not self.stop.is_set():
            if generation != self.generation:
                generation = self.generation
                detector.reset()
            frame = self._ring.read(timeout=0.1)
            if generation != self.generation:
                continue
            if frame is not None and not self.paused.is_set():
                for item in detector.feed(frame):
                    self._queue.put(generation, item)
