"""All widgets and configuration mutations live on the application thread."""

import logging
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import QTimer, Slot
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QMainWindow,
    QMenu,
    QMessageBox,
    QProgressBar,
    QSizePolicy,
    QStackedWidget,
    QSystemTrayIcon,
    QVBoxLayout,
    QWidget,
)

from ryantranslator import __version__
from ryantranslator.config import Config
from ryantranslator.core.hotkeys import Hotkeys
from ryantranslator.core.pipeline import Session

from .overlay import Overlay
from .preferences import Preferences
from .style import icon
from .widgets import History, LevelMeter, button, card, label, page, row, rule


class Dashboard(QMainWindow):
    def __init__(self, cfg: Config, *, interactive=True):
        super().__init__()
        self.setWindowTitle("RyanTranslator")
        self.setMinimumSize(790, 585)
        self.resize(976, 730)
        self.cfg = cfg
        self.session = None
        self.closing = False
        self.pending_start = False
        self.failed = False
        self.listening = False
        self.tray = self.hotkeys = None
        self.overlay = Overlay(cfg.overlay)
        self.overlay.geometry_changed.connect(self._geometry)
        self.save_timer = QTimer(self, singleShot=True, interval=350)
        self.save_timer.timeout.connect(self._save)
        root = QWidget()
        root.setObjectName("root")
        self.setCentralWidget(root)
        layout = QVBoxLayout(root)
        layout.setContentsMargins(26, 23, 26, 19)
        layout.setSpacing(0)
        self._header(layout)
        self.stack = QStackedWidget()
        self._feed(page(self.stack, scroll=False))
        self.prefs = Preferences(self.stack, self, cfg)
        self.prefs.changed.connect(self._settings)
        self.prefs.style_changed.connect(self._style)
        layout.addWidget(self.stack, 1)
        layout.addSpacing(13)
        self.note = label("", "sub", True)
        self.note.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.show_overlay = button("", self.toggle_visibility, "eye", "quiet")
        layout.addLayout(row(self.note, self.show_overlay))
        self._navigate(0)
        self._sync_controls()
        self._settings_note()
        if interactive:
            self._tray()
            self.hotkeys = Hotkeys(
                QApplication.instance(),
                self,
                (self.toggle_visibility, self.toggle_lock, self.toggle_pause),
            )
            for key, status in self.prefs.key_status.items():
                status.setText(
                    "Registered" if ord(key) in self.hotkeys.bound else "In use by another app"
                )
            self.overlay.setVisible(cfg.visible)
            self.prefs.check()
            self.prefs.refresh()
            QTimer.singleShot(150, self.prepare)

    def _header(self, layout):
        mark = label()
        mark.setPixmap(QApplication.windowIcon().pixmap(42, 42))
        self.action = button("Start live translation", self.toggle_live, "play", "primary")
        self.device = label("Detecting…", "chip")
        self.latency = label("STT   —   |   TR   —", "sub")
        self.latency.setToolTip("Speech recognition and translation time for the latest caption")
        layout.addLayout(
            row(
                mark,
                label("RyanTranslator", "brand"),
                label(f"v{__version__}", "version"),
                None,
                self.device,
                self.latency,
                self.action,
            )
        )
        layout.addSpacing(17)
        self.tabs = []
        for i, (title, symbol) in enumerate(
            [
                ("Live Feed", "feed"),
                ("Audio && AI", "audio"),
                ("Overlay Style", "overlay"),
                ("Hotkeys && Updates", "keys"),
            ]
        ):
            tab = button(title, lambda checked, i=i: self._navigate(i), symbol, "tab")
            tab.setCheckable(True)
            self.tabs.append(tab)
        layout.addLayout(row(*self.tabs, None, gap=8))
        layout.addWidget(rule())
        layout.addSpacing(18)

    def _navigate(self, index):
        self.stack.setCurrentIndex(index)
        for i, tab in enumerate(self.tabs):
            tab.setChecked(i == index)
            tab.setIcon(
                icon(("feed", "audio", "overlay", "keys")[i], "#FC476B" if i == index else "#AAAABA")
            )

    def _feed(self, layout):
        controls = card(layout)
        self.state = label("Standby", "status")
        self.source = label("System output", "sub")
        self.source.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.source.setMinimumWidth(20)
        self.pause_button = button("Pause", self.toggle_pause, "pause")
        self.lock_button = button("", self.toggle_lock)
        controls.addLayout(
            row(
                self.state,
                self.source,
                self.pause_button,
                self.lock_button,
                button("Test subtitle", self.preview, "overlay"),
            )
        )
        self.progress = QProgressBar()
        self.progress.setTextVisible(False)
        self.progress.hide()
        controls.addWidget(self.progress)
        self.meter = LevelMeter()
        controls.addLayout(row(label("OUTPUT LEVEL", "kicker"), self.meter))
        log = card(layout, 1)
        self.count = label("0", "chip")
        self.clear_button = button("Clear log", self._clear, "trash", "quiet")
        self.export_button = button("Export .txt", self._export, "export")
        log.addLayout(
            row(
                label("Transcript history", "title"),
                self.count,
                None,
                self.clear_button,
                self.export_button,
            )
        )
        log.setSpacing(9)
        log.addWidget(rule())
        self.history = History()
        log.addWidget(self.history, 1)
        self.history.setToolTip("The most recent 1,000 captions are kept in memory.")
        self._count()

    def _tray(self):
        if not QSystemTrayIcon.isSystemTrayAvailable():
            return
        self.tray = QSystemTrayIcon(QApplication.windowIcon(), self)
        menu = QMenu(self)
        menu.addAction("Open dashboard", self.restore)
        self.tray_pause = menu.addAction("Pause translation", self.toggle_pause)
        self.tray_lock = menu.addAction("Unlock overlay", self.toggle_lock)
        menu.addSeparator()
        menu.addAction("Quit", self.quit)
        self.tray.setContextMenu(menu)
        self.tray.setToolTip("RyanTranslator")
        self.tray.activated.connect(self._tray_activated)
        self.tray.show()
        self._sync_controls()

    def _tray_activated(self, reason):
        if reason in (
            QSystemTrayIcon.ActivationReason.Trigger,
            QSystemTrayIcon.ActivationReason.DoubleClick,
        ):
            self.restore()

    def restore(self):
        self.showNormal()
        self.raise_()
        self.activateWindow()

    def closeEvent(self, event):
        event.ignore()
        if self.tray and self.tray.isVisible() and QSystemTrayIcon.isSystemTrayAvailable():
            self.hide()
        else:
            self.quit()

    def quit(self):
        if self.closing:
            return
        self.closing = True
        self.save_timer.stop()
        self._save()
        if self.hotkeys:
            self.hotkeys.close()
        if self.tray:
            self.tray.hide()
        self.overlay.hide()
        self.hide()
        if self.session:
            self.session.cancel()
            # A stalled system resolver must not keep the tray app open indefinitely.
            QTimer.singleShot(15000, QApplication.quit)
        else:
            QApplication.quit()

    def _save(self):
        try:
            self.cfg.save()
        except OSError:
            logging.exception("Could not save settings")
            self.note.setText("Couldn’t save settings. Check write access in AppData.")

    def _settings_note(self):
        cfg = self.cfg
        mode = (
            "Direct Whisper"
            if cfg.use_direct
            else "Local offline"
            if cfg.translator == "offline"
            else "Web mode sends text to Google • local fallback"
        )
        self.note.setText(
            f"{cfg.preset}   /   {'Russian' if cfg.source == 'ru' else 'Auto'} → English   /   {mode}"
        )
        source = (
            (cfg.process_name if cfg.mode == "process" else "")
            or cfg.device_name
            or "Default system output"
        )
        if not self.session:
            self._set_source(source)

    def _settings(self):
        self.save_timer.start()
        if self.session:
            if self.session.prepare_only:
                self.pending_start = False
                self.session.cancel()
            else:
                self.prefs.change_note.setText(
                    "Stop and start live translation to apply audio and AI changes."
                )
                self.prefs.change_note.show()
        else:
            self._settings_note()
            self.prefs.model_status.setText("Prepare or start to load the selected model")

    def _style(self):
        self.overlay.apply_config(self.cfg.overlay)
        self.save_timer.start()

    def _geometry(self, x, y, width):
        cfg = self.cfg.overlay
        cfg.x, cfg.y, cfg.width = x, y, width
        self.save_timer.start()

    def toggle_visibility(self):
        self.cfg.visible = not self.cfg.visible
        self.overlay.setVisible(self.cfg.visible)
        self._sync_controls()
        self.save_timer.start()

    def toggle_lock(self):
        self.cfg.overlay.locked = not self.cfg.overlay.locked
        if not self.cfg.overlay.locked and not self.cfg.visible:
            self.toggle_visibility()
        self.overlay.set_locked(self.cfg.overlay.locked)
        self._sync_controls()
        self.save_timer.start()

    def reset_position(self):
        self.overlay.reset_position()
        self.preview()

    def preview(self):
        if not self.cfg.visible:
            self.toggle_visibility()
        self.overlay.preview()

    def _sync_controls(self):
        live = bool(self.session and not self.session.prepare_only and not self.session.stop.is_set())
        paused = live and self.session.paused.is_set()
        self.pause_button.setEnabled(live and self.listening)
        self.pause_button.setText("Resume" if paused else "Pause")
        self.pause_button.setIcon(icon("play" if paused else "pause"))
        lock = self.cfg.overlay.locked
        self.lock_button.setText("Unlock overlay" if lock else "Lock overlay")
        self.prefs.position.setText("Unlock && position overlay" if lock else "Lock overlay")
        for control in (self.lock_button, self.prefs.position):
            control.setIcon(icon("unlock" if lock else "lock"))
        for control in (self.show_overlay, self.prefs.visibility):
            control.setText("Hide overlay" if self.cfg.visible else "Show overlay")
        if self.tray:
            self.tray_pause.setEnabled(self.pause_button.isEnabled())
            self.tray_pause.setText("Resume translation" if paused else "Pause translation")
            self.tray_lock.setText(self.lock_button.text())
        stop = live or self.pending_start
        self.action.setText("Stop live translation" if stop else "Start live translation")
        self.action.setIcon(icon("stop" if stop else "play", "#FFFFFF"))
        self.prefs.load_button.setEnabled(not live)
        self.prefs.load_button.setText(
            "Cancel" if self.session and self.session.prepare_only else "Prepare model"
        )

    def _count(self):
        n = self.history.count()
        self.count.setText(str(n))
        self.clear_button.setEnabled(bool(n))
        self.export_button.setEnabled(bool(n))

    def _clear(self):
        self.history.clear()
        self._count()

    def _export(self):
        filename = f"RyanTranslator-{datetime.now():%Y%m%d-%H%M%S}.txt"
        path, _ = QFileDialog.getSaveFileName(self, "Export transcript", filename, "Text files (*.txt)")
        if path:
            try:
                Path(path).write_text(self.history.export(), encoding="utf-8-sig")
            except OSError as exc:
                QMessageBox.warning(self, "Export failed", str(exc))

    def prepare(self):
        if self.closing:
            return
        if not self.session:
            self._start(True)
        elif self.session.prepare_only:
            self.pending_start = False
            self.session.cancel()
            self.action.setEnabled(False)

    def toggle_live(self):
        if self.session is None:
            self._start(False)
        elif self.session.prepare_only and not self.pending_start:
            self.pending_start = True
            self._sync_controls()
        else:
            self.pending_start = False
            self.session.cancel()
            self.state.setText("Stopping…")
            self.action.setEnabled(False)
            self._sync_controls()

    def _start(self, prepare_only):
        self.failed = self.listening = False
        self._settings_note()
        job = Session(self.cfg, prepare_only)
        self.session = job
        job.level.connect(self._level)
        job.progress.connect(self._progress)
        job.status.connect(self._listening)
        job.device.connect(self.device.setText)
        job.caption.connect(self._caption)
        job.translating.connect(self._translating)
        job.failed.connect(self._failed)
        job.finished.connect(self._finished)
        self._sync_controls()
        self._progress("Preparing models", 0)
        job.thread.start()

    def toggle_pause(self):
        job = self.session
        if not job or not self.pause_button.isEnabled():
            return
        pause = not job.paused.is_set()
        job.set_paused(pause)
        self.overlay.clear()
        self.meter.reset()
        self._translating(False)
        self._sync_controls()

    @Slot(float)
    def _level(self, value):
        if self.session and not self.session.paused.is_set():
            self.meter.set_level(value)

    def _set_source(self, text):
        self.source.setText(text)
        self.source.setToolTip(text)

    @Slot(str, int)
    def _progress(self, text, percent):
        self.state.setText(f"{percent}%")
        self._set_source(text)
        self.prefs.model_status.setText(f"{text}  ·  {percent}%")
        for bar in (self.progress, self.prefs.progress):
            bar.setValue(percent)
            bar.setVisible(percent < 100)

    @Slot(str)
    def _listening(self, text):
        self.listening = True
        self.overlay.discard_partial()
        self._set_source(text)
        self._translating(False)
        self._sync_controls()

    @Slot(bool)
    def _translating(self, busy):
        if not self.session or self.session.stop.is_set():
            return
        status = "paused" if self.session.paused.is_set() else "translating" if busy else "listening"
        self.overlay.set_status(status)
        self.state.setText(status.capitalize())

    @Slot(int, object, bool)
    def _caption(self, generation, result, final):
        if not self.session or self.session.stop.is_set() or self.session.generation != generation:
            return
        if result is None:
            if final:
                self.overlay.discard_partial()
            return
        self.latency.setText(f"STT {result.stt_ms}ms  |  TR {result.tr_ms}ms")
        self.overlay.push(result.english, result.original, final)
        if final:
            self.history.add(result.english, result.original)
            self._count()
            cfg = self.session.config
            if cfg.translator == "web" and not cfg.use_direct:
                engine = "Offline fallback" if result.offline and result.language != "en" else "Web"
                self.note.setText(f"{cfg.preset}   /   {result.language.upper()} → EN   /   {engine}")

    @Slot(str)
    def _failed(self, message):
        self.failed = True
        self.state.setText("Stopped")
        self._set_source(message)
        self.note.setText(message[:220])
        self.prefs.model_status.setText(message[:220])

    @Slot()
    def _finished(self):
        job = self.session
        self.session = None
        self.listening = False
        if self.closing:
            QApplication.quit()
            return
        for widget in (self.progress, self.prefs.progress, self.prefs.change_note):
            widget.hide()
        self.meter.reset()
        self.overlay.discard_partial()
        self.overlay.set_status("idle")
        self.action.setEnabled(True)
        if not self.failed:
            self.state.setText("Standby")
            self._settings_note()
            self.prefs.model_status.setText(
                "Models ready"
                if job.prepare_only
                and job.config.preset == self.cfg.preset
                and self.progress.value() == 100
                else "Start to load the selected model"
            )
        if self.pending_start and not self.failed:
            self.pending_start = False
            self._start(False)
        else:
            self.pending_start = False
            self._sync_controls()
