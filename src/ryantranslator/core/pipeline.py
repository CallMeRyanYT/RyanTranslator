"""One coordinator owns the inference engine and the two upstream audio threads."""

import logging
import time
from collections import deque
from copy import deepcopy
from queue import Empty, Queue
from threading import Condition, Event, Lock, Thread

from PySide6.QtCore import QObject, Signal

from ryantranslator.ai import EnginePool
from ryantranslator.config import Config


class SpeechQueue:
    """Keep the latest interim for each utterance. Final captions take priority."""

    def __init__(self, capacity=4):
        self._items = deque(maxlen=capacity)
        self._ready = Condition()

    def put(self, generation, item):
        with self._ready:
            if self._items and self._items[-1][0] == generation:
                last = self._items[-1][1]
                if item.id < last.id or (item.id == last.id and last.final):
                    return
                if item.id == last.id:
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
    caption = Signal(int, int, object, str)
    failed = Signal(str)
    finished = Signal()

    def __init__(self, config: Config, prepare_only: bool = False, pool=None):
        super().__init__()
        self.config = deepcopy(config)
        self.prepare_only = prepare_only
        self.stop = Event()
        self.pool = pool or EnginePool()
        self._finals = Queue(maxsize=8)
        self.generation = 0
        self._queue = SpeechQueue()
        self._ring = None
        self._workers = []
        self._stream_lock = Lock()
        self._output_lock = Lock()
        self._output_reconfigure = Event()
        self.thread = Thread(target=self._run, name="inference", daemon=True)

    def _current_output_spec(self):
        with self._output_lock:
            return deepcopy(self.config.output_device)

    def switch_output_device(self, spec) -> None:
        from ryantranslator.audio import get_device_manager

        with self._output_lock:
            self.config.output_device = deepcopy(spec)
        self._output_reconfigure.set()
        get_device_manager().notify_device_change()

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
            from ryantranslator import audio

            engine = self.pool.acquire(self.config, self.progress.emit, self.stop)
            self.device.emit(engine.device)
            self.progress.emit("Speech ready", 100)
            if self.prepare_only or self.stop.is_set():
                return
            self._engine = engine
            engine.speech.reset()
            engine.translator.context.clear()
            self._ring = audio.AudioRing()
            for target in (self._segment, self._capture, self._translate):
                worker = Thread(target=self._guarded, args=(target,), name=target.__name__, daemon=True)
                worker.start()
                self._workers.append(worker)
            last_draft = (-1, "")
            while not self.stop.is_set():
                entry = self._queue.take()
                if not entry:
                    continue
                generation, item = entry
                if generation != self.generation or self.stop.is_set():
                    continue
                live_drafts = bool(getattr(self.config.overlay, "live_drafts", False))
                if not item.final and not live_drafts:
                    continue
                self.translating.emit(True)
                utterance = engine.decode(item.audio, item.final, self.stop)
                result = None
                # Only compute rough OPUS previews when live drafts are explicitly enabled.
                need_preview = live_drafts and (
                    not item.final or self.config.translator in ("local", "endpoint")
                )
                if utterance and utterance[1] in ("ru", "en") and need_preview:
                    result = engine.translate(utterance, False, self.stop)
                self.translating.emit(False)
                if self.stop.is_set() or generation != self.generation:
                    continue
                self.device.emit(engine.device)
                if item.final:
                    if need_preview:
                        self.caption.emit(generation, item.id, result, "pending")
                    elif not utterance:
                        self.caption.emit(generation, item.id, None, "pending")
                elif live_drafts:
                    draft_text = result.english if result else ""
                    if result is None or (item.id, draft_text) != last_draft:
                        last_draft = (item.id, draft_text)
                        self.caption.emit(generation, item.id, result, "interim")
                if utterance and item.final:
                    # A slow translator must never build an unbounded speech backlog.
                    from queue import Full

                    while not self.stop.is_set():
                        try:
                            self._finals.put((generation, item.id, utterance, result), timeout=0.1)
                            break
                        except Full:
                            pass
        except Exception as exc:
            self._error(exc)
        finally:
            self.cancel()
            for worker in self._workers:
                worker.join()
            try:
                if engine is not None:
                    self.pool.release(self.config.unload_on_pause and not self.prepare_only)
            except Exception:
                logging.exception("Failed to unload speech model")
            self.finished.emit()

    def _translate(self):
        while not self.stop.is_set():
            try:
                generation, serial, utterance, preview = self._finals.get(timeout=0.1)
            except Empty:
                continue
            if generation != self.generation:
                continue
            engine = self._engine
            if preview and (self.config.translator == "offline" or self._finals.qsize() > 4):
                result = preview
                engine.translator.remember(result.original, result.english)
            else:
                result = engine.translate(utterance, True, self.stop) or preview
            if not self.stop.is_set() and generation == self.generation:
                self.caption.emit(generation, serial, result, "final")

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
                if self.stop.is_set():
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
            self.level.emit(0.0)
            self.status.emit(text)

        cfg = self.config
        process = cfg.mode == "process"
        capture(
            None,
            cfg.process_id if process else None,
            self.stop,
            receive,
            route_changed,
            device_name=cfg.output_device.device_name,
            host_api_name=cfg.output_device.host_api_name,
            process_name=cfg.process_name if process else "",
            target_getter=self._current_output_spec,
            reconfigure=self._output_reconfigure,
        )
        if not self.stop.is_set():
            raise RuntimeError("The output stream closed. Refresh the devices and start again.")

    def _segment(self):
        from ryantranslator.audio import Segmenter
        from ryantranslator.audio.processor import SpeechProcessor

        processor = SpeechProcessor()
        detector = Segmenter(self.config.threshold, self.config.silence_ms)
        generation = self.generation
        while not self.stop.is_set():
            if generation != self.generation:
                generation = self.generation
                detector.reset()
                processor.reset()
            frame = self._ring.read(timeout=0.1)
            if generation != self.generation:
                continue
            if frame is not None:
                for item in detector.feed(processor.process(frame)):
                    self._queue.put(generation, item)
