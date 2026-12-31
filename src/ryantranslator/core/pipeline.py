"""One coordinator owns the inference engine and the two upstream audio threads."""

import logging
import time
from copy import deepcopy
from dataclasses import replace
from queue import Empty, Queue
from threading import Event, Lock, Thread

from PySide6.QtCore import QObject, Signal

from ryantranslator.ai import EnginePool
from ryantranslator.ai.gigaam_stt import GigaStream
from ryantranslator.ai.stream_stt import Agreement, SpeechQueue
from ryantranslator.ai.stt import is_junk, normalized_levenshtein_similarity
from ryantranslator.ai.translator import Job, TranslationQueue
from ryantranslator.config import Config


class Session(QObject):
    telemetry = Signal(str)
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
        self._translations = TranslationQueue()
        self._polishes = Queue(maxsize=1)
        self.native = config.preset.startswith("gigaam_")
        self._last_clock = 0.0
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

    def _current_capture_route(self):
        from ryantranslator.audio import CaptureTarget

        with self._output_lock:
            return CaptureTarget(
                mode=self.config.mode,
                output_device=deepcopy(self.config.output_device),
                process_id=self.config.process_id,
                process_name=self.config.process_name,
            )

    def switch_capture_route(self, mode: str, output_device, process_id: int | None, process_name: str) -> None:
        from ryantranslator.audio import get_device_manager

        with self._output_lock:
            self.config.mode = mode
            self.config.output_device = deepcopy(output_device)
            self.config.process_id = process_id
            self.config.process_name = process_name
        self._output_reconfigure.set()
        get_device_manager().notify_device_change()

    def switch_output_device(self, spec) -> None:
        with self._output_lock:
            mode = self.config.mode
            pid = self.config.process_id
            pname = self.config.process_name
        self.switch_capture_route(mode, spec, pid, pname)

    def _reset_stream(self):
        self.generation += 1
        if self._ring is not None:
            self._ring.clear()
        self._queue.clear()
        self._translations.clear()

    def cancel(self):
        self.stop.set()
        self._queue.clear()
        self._translations.clear()

    def _run(self):
        engine = None
        try:
            from ryantranslator import audio

            engine = self.pool.acquire(self.config, self.progress.emit, self.stop)
            self.device.emit(engine.device)
            if self.prepare_only or self.stop.is_set():
                return
            self._engine = engine
            if not self.native:
                self.progress.emit("Warming speech model", 98)
            engine.speech.warm(self.stop)
            engine.translator.context.clear()
            self.progress.emit("Listening", 100)
            self._ring = audio.AudioRing()
            targets = [self._translate, self._capture]
            if self.config.translator == "local" and self.config.smart_polish:
                targets.append(self._polish)
            if not self.native:
                targets.insert(0, self._segment)
            for target in targets:
                worker = Thread(target=self._guarded, args=(target,), name=target.__name__, daemon=True)
                worker.start()
                self._workers.append(worker)
            if self.native:
                self._segment()
            else:
                self._rolling()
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

    def _rolling(self):
        agreement = Agreement()
        previous = last = None
        while not self.stop.is_set():
            entry = self._queue.take()
            if not entry:
                continue
            generation, item = entry
            if generation != self.generation:
                continue
            if previous and previous != (generation, item.id):
                if previous[0] == generation:
                    for line in agreement.finish():
                        self._translations.put(replace(last, line=line))
                else:
                    agreement.reset()
            previous = (generation, item.id)
            origin, clip = agreement.window(item)
            words, metrics = self._engine.decode_window(
                clip, self.stop, previous, item.end, self.config.all_russian
            )
            if generation != self.generation:
                previous = None
                agreement.reset()
                continue
            lines = agreement.update(
                words,
                origin,
                item.end,
                item.final,
                self.config.overlay.live_drafts,
                rejected=metrics.rejected_reason in ("English", "Latin output"),
            )
            last = self._submit(generation, item, lines, "ru", metrics)

    def _submit(self, generation, item, lines, lang, metrics):
        tick = round(1000 * (item.end - self._last_clock)) if self._last_clock else 0
        self._last_clock = item.end
        job = Job(generation, None, lang, metrics, item.captured or time.perf_counter(), tick)
        if generation == self.generation and not self.stop.is_set():
            if not lines:
                self._report(job, 0)
            for line in lines:
                self._translations.put(replace(job, line=line))
        return job

    def _report(self, job, tr):
        m = job.metrics
        elapsed = round(1000 * (time.perf_counter() - job.captured))
        if self.native:
            name = {
                "gigaam_rnnt": "GigaAM-v4 RNN-T",
                "gigaam_ctc": "GigaAM-v4 CTC",
                "gigaam_multi": "GigaAM Multi",
            }[self.config.preset]
            engine = f"{name} ({self.config.future_context_ms}ms)"
            detail = f"VRAM: {self._engine.speech.reserved / 1e9:.2f} GB"
        else:
            engine = self.config.preset
            detail = (
                "RU locked"
                if self.config.all_russian
                else f"RU {m.p_ru:.2f} / CIS {m.cis:.2f} / EN {m.p_en:.2f}"
            )
        status = f" • {m.rejected_reason}" if m.rejected_reason else ""
        text = f"Engine: {engine} | Tick: {job.tick}ms | STT: {m.stt_ms}ms | TR: {tr}ms | Total: {elapsed}ms | {detail}{status}"
        logging.getLogger(__name__).debug("[live] %s", text)
        self.telemetry.emit(text)
        return elapsed

    def _translate(self):
        engine = self._engine
        while not self.stop.is_set():
            job = self._translations.take()
            if not job or job.generation != self.generation:
                continue
            line = job.line
            if not line.text:
                self.caption.emit(job.generation, line.serial, None, "pending")
                self._report(job, 0)
                continue
            fast = (
                line.final
                and self.config.translator == "local"
                and self.config.smart_polish
                and job.language == "ru"
            )
            self.translating.emit(True)
            result = engine.translate(
                (line.text, job.language, job.metrics.stt_ms), line.final and not fast, self.stop
            )
            self.translating.emit(False)
            if self.stop.is_set() or job.generation != self.generation or self._translations.stale(job):
                continue
            total = self._report(job, result.tr_ms if result else 0)
            if result:
                result = replace(result, total_ms=total, lang_gate_ms=job.metrics.lang_gate_ms)
            phase = "final" if line.final else "interim"
            self.caption.emit(job.generation, line.serial, result, phase if result else "pending")
            if fast and result:
                ctx = engine.translator.context.copy()
                engine.translator.remember(line.text, result.english)
                try:
                    self._polishes.get_nowait()
                except Empty:
                    pass
                self._polishes.put_nowait((job, result, ctx, time.monotonic() + 0.4))

    def _polish(self):
        while not self.stop.is_set():
            try:
                job, original, ctx, deadline = self._polishes.get(timeout=0.1)
            except Empty:
                continue
            if job.generation != self.generation or time.monotonic() >= deadline:
                continue
            refined = self._engine.translator.polish(original.original, ctx, self.stop)
            if (
                refined
                and time.monotonic() <= deadline
                and job.generation == self.generation
                and not self.stop.is_set()
                and not is_junk(refined)
                and normalized_levenshtein_similarity(original.english, refined) < 0.9
            ):
                self.caption.emit(
                    job.generation,
                    job.line.serial,
                    replace(original, english=refined, backend="Qwen"),
                    "polish",
                )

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
        import ctypes

        from ryantranslator.audio import capture, meter

        if hasattr(ctypes, "windll"):
            kernel = ctypes.windll.kernel32
            kernel.SetThreadPriority(kernel.GetCurrentThread(), 1)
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
            route_getter=self._current_capture_route,
            reconfigure=self._output_reconfigure,
        )
        if not self.stop.is_set():
            raise RuntimeError("The output stream closed. Refresh the devices and start again.")

    def _segment(self):
        from ryantranslator.audio import Segmenter
        from ryantranslator.audio.processor import SpeechProcessor

        processor = SpeechProcessor(self.config.denoise)
        detector = Segmenter(self.config.threshold, self.config.silence_ms)
        detector.native = self.native
        stream = GigaStream(self._engine.speech) if self.native else None
        generation = self.generation
        while not self.stop.is_set():
            if generation != self.generation:
                generation = self.generation
                detector.reset()
                processor.reset()
                self._last_clock = 0.0
                if stream:
                    self._engine.speech.request("reset", self.stop)
                    stream = GigaStream(self._engine.speech)
            frame = self._ring.read(timeout=0.1)
            if generation != self.generation:
                continue
            if frame is not None:
                for item in detector.feed(processor.process(frame)):
                    if generation != self.generation:
                        break
                    item = replace(item, captured=self._ring.captured)
                    if stream:
                        line, lang, metrics = stream.feed(
                            item, self.stop, self.config.all_russian, self.config.overlay.live_drafts
                        )
                        self._submit(generation, item, [line] if line else [], lang, metrics)
                    else:
                        self._queue.put(generation, item)
