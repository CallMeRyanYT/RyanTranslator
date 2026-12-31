"""All widgets and configuration mutations live on the application thread."""

import logging
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import QTimer, Signal, Slot
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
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
from ryantranslator.ai import EnginePool
from ryantranslator.audio import (
    DEFAULT_HOST_API,
    AudioHotplugMonitor,
    DeviceSpec,
    get_device_manager,
)
from ryantranslator.config import Config
from ryantranslator.core.hotkeys import Hotkeys
from ryantranslator.core.pipeline import Session

from .dictionary import Dictionary
from .hud import Pill, Toast, tray_icon
from .overlay import Overlay
from .preferences import Preferences
from .studio import Studio
from .style import icon
from .widgets import History, LevelMeter, button, card, label, page, row, rule


class Dashboard(QMainWindow):
    audio_updated = Signal(object, object, str)

    def __init__(self, cfg: Config, *, interactive=True, audio_manager=None):
        super().__init__()
        self.setWindowTitle("RyanTranslator")
        self.setMinimumSize(850, 585)
        self.resize(1010, 750)
        self.cfg = cfg
        self.interactive = interactive
        self.audio_manager = audio_manager or get_device_manager()
        self.hotplug = None
        self.pool = EnginePool()
        self.toast = Toast()
        self.voice_hud = Toast(83)
        self.pill = Pill(cfg)
        self.pill.clicked.connect(self.toggle_live)
        self.pill.moved.connect(self._pill_moved)
        self.latest_id = (-1, -1)
        self.untranslated = set()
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
        self.studio = Studio(self.stack, self)
        self.dictionary = Dictionary(self.stack, self)
        self.prefs.changed.connect(self._settings)
        self.prefs.style_changed.connect(self._style)
        self._update_banner(layout)
        layout.addWidget(self.stack, 1)
        layout.addSpacing(13)
        self.note = label("", "sub", True)
        self.note.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.show_overlay = button("", self.toggle_visibility, "eye", "quiet")
        layout.addLayout(row(self.note, self.show_overlay))
        self._navigate(0)
        self._sync_controls()
        self._settings_note()
        self.audio_updated.connect(self._on_audio_updated)
        self._audio_listener = self._emit_audio_updated
        self.audio_manager.add_listener(self._audio_listener)
        self.destroyed.connect(self._cleanup_audio_hooks)
        if interactive:
            self._tray()
            self.hotkeys = Hotkeys(
                QApplication.instance(),
                self,
                (self.toggle_visibility, self.toggle_lock, self.toggle_live),
            )
            for key, status in self.prefs.key_status.items():
                status.setText(
                    "Registered" if ord(key) in self.hotkeys.bound else "In use by another app"
                )
            self.bind_master()
            self.studio.bind_keys()
            self.pill.setVisible(cfg.show_pill)
            self.overlay.setVisible(cfg.visible)
            self.hotplug = AudioHotplugMonitor(self.audio_manager, app=QApplication.instance())
            self.hotplug.start()
            if cfg.auto_check_updates:
                self.prefs.check()
            self.prefs.refresh(reason="startup")
        self.status_timer = QTimer(self, interval=800)
        self.status_timer.timeout.connect(self._engine_status)
        self.update_timer = QTimer(self, interval=30 * 60 * 1000)
        self.update_timer.timeout.connect(self._periodic_update_check)
        if interactive:
            self.update_timer.start()

    def _periodic_update_check(self):
        if not self.closing and self.cfg.auto_check_updates:
            self.prefs.check()

    def _update_banner(self, layout):
        self.update_banner = QFrame()
        self.update_banner.setObjectName("card")
        bar = QHBoxLayout(self.update_banner)
        bar.setContentsMargins(16, 10, 16, 10)
        bar.setSpacing(10)
        self.update_banner_text = label("", "status")
        self.update_banner_install = button(
            "Download && install", self.prefs.install_update, "export", "primary"
        )
        self.update_banner_open = button("Release notes", self.prefs._open_release, "export")
        self.update_banner_dismiss = button("Later", self.update_banner.hide, "", "quiet")
        bar.addWidget(self.update_banner_text)
        bar.addStretch()
        bar.addWidget(self.update_banner_install)
        bar.addWidget(self.update_banner_open)
        bar.addWidget(self.update_banner_dismiss)
        self.update_banner.hide()
        layout.addWidget(self.update_banner)

    def show_update_banner(self, release):
        if release is None or self.closing:
            self.update_banner.hide()
            return
        self.update_banner_text.setText(f"Update {release.tag} is available")
        self.update_banner_install.setVisible(release.can_auto_update)
        self.update_banner_install.setEnabled(True)
        self.update_banner_install.setText(f"Install {release.tag}")
        self.update_banner_open.setVisible(not release.can_auto_update)
        self.update_banner_dismiss.setEnabled(True)
        self.update_banner.show()

    def set_update_busy(self, text):
        self.update_banner_text.setText(text)
        self.update_banner_install.setEnabled(False)
        self.update_banner_open.hide()
        self.update_banner.show()

    def _emit_audio_updated(self, snapshot, diff, reason):
        try:
            self.audio_updated.emit(snapshot, diff, reason)
        except RuntimeError:
            self.audio_manager.remove_listener(self._audio_listener)

    def _cleanup_audio_hooks(self, *_args):
        if self._audio_listener is not None:
            self.audio_manager.remove_listener(self._audio_listener)
            self._audio_listener = None
        if self.hotplug is not None:
            self.hotplug.close()
            self.hotplug = None

    @Slot(object, object, str)
    def _on_audio_updated(self, snapshot, diff, reason):
        if self.closing:
            return
        self.prefs.apply_snapshot(snapshot)
        self.studio.apply_snapshot(snapshot)
        message = diff.format_status()
        if not message and reason == "manual":
            message = "Audio devices refreshed"
        if message:
            self.note.setText(message)
            if (
                not self.studio.service.enabled
                and self.studio.busy is None
                and (
                    reason == "manual"
                    or diff.added_mics
                    or diff.removed_mics
                    or diff.added_cables
                    or diff.removed_cables
                    or diff.default_changed
                )
            ):
                self.studio.status.setText(message)
        if reason == "startup":
            self.studio.auto_start_if_enabled()

    def _engine_status(self):
        engine = self.pool.engine
        if engine and engine.config.translator == "local":
            self.prefs.model_status.setText(engine.translator.qwen.status)
            if self.listening and engine.translator.qwen.loading:
                self.note.setText(engine.translator.qwen.status + "  ·  Local previews active")
        if not self.session and not (
            engine and engine.config.translator == "local" and engine.translator.qwen.loading
        ):
            self.status_timer.stop()

    def bind_master(self):
        key = self.prefs.master.keySequence().toString()
        if not self.hotkeys:
            return
        try:
            if self.hotkeys.set_master(key, self.toggle_live):
                self.cfg.master_key = key
                self.prefs.master_status.setText("Registered")
                self.save_timer.start()
                return
        except ValueError:
            pass
        try:
            ok = self.hotkeys.set_master(self.cfg.master_key, self.toggle_live)
        except ValueError:
            ok = False
        self.prefs.master_status.setText(
            f"Unavailable • still using {self.cfg.master_key}" if ok else "In use or unsupported"
        )

    def show_pill(self, value):
        self.cfg.show_pill = value
        self.pill.setVisible(value)
        self.save_timer.start()

    def _pill_moved(self, x, y):
        self.cfg.pill_x, self.cfg.pill_y = x, y
        self.save_timer.start()

    def unload_setting(self, value):
        self.cfg.unload_on_pause = value
        if self.session:
            self.session.config.unload_on_pause = value
        if self.studio.service.cfg:
            self.studio.service.cfg.unload_on_pause = value
        if value and not self.session and not self.studio.service.enabled:
            self.studio.unload()
            self.pool.unload_idle()
        self.save_timer.start()

    def toggle_mic(self):
        self.studio.toggle()
        self._sync_controls()

    def _header(self, layout):
        mark = label()
        mark.setPixmap(QApplication.windowIcon().pixmap(42, 42))
        self.action = button("Subtitles  OFF", self.toggle_live, "overlay", "switch")
        self.mic_button = button("Mic EN → RU  OFF", self.toggle_mic, "mic", "switch")
        self.all_russian = QCheckBox()
        self.all_russian.setChecked(self.cfg.all_russian)
        self.all_russian.toggled.connect(self._language)
        self.action.setCheckable(True)
        self.mic_button.setCheckable(True)
        self.action.setMinimumWidth(150)
        self.mic_button.setMinimumWidth(172)
        self.device = label("Model idle", "chip")
        self.latency = label("STT   —   |   TR   —", "sub")
        self.latency.setToolTip(
            "Total runs from the latest audio packet to the result. VRAM is reserved by PyTorch for speech."
        )
        layout.addLayout(
            row(
                mark,
                label("RyanTranslator", "brand"),
                label(f"v{__version__}", "version"),
                None,
                self.all_russian,
                self.action,
                self.mic_button,
            )
        )
        layout.addSpacing(17)
        self.tabs = []
        for i, (title, symbol) in enumerate(
            [
                ("Live Feed", "feed"),
                ("Audio && AI", "audio"),
                ("Overlay", "overlay"),
                ("Shortcuts", "keys"),
                ("Voice Studio", "mic"),
                ("Slang && Names", "text"),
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
                icon(
                    ("feed", "audio", "overlay", "keys", "mic", "text")[i],
                    "#FC476B" if i == index else "#AAAABA",
                )
            )

    def _feed(self, layout):
        controls = card(layout)
        self.state = label("Standby", "status")
        self.source = label("System output", "sub")
        self.source.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.source.setMinimumWidth(20)
        self.lock_button = button("", self.toggle_lock)
        self.use_default_button = button(
            "Use default output", self.use_default_output, "reload", "primary"
        )
        self.use_default_button.hide()
        controls.addLayout(
            row(
                self.state,
                self.source,
                self.use_default_button,
                self.device,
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
        self.latency.setWordWrap(True)
        controls.addWidget(self.latency)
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
        self.tray_pause = menu.addAction("Toggle live subtitles", self.toggle_live)
        self.tray_mic = menu.addAction("Toggle voice mic", self.toggle_mic)
        self.tray_lock = menu.addAction("Unlock overlay", self.toggle_lock)
        menu.addSeparator()
        menu.addAction("Quit", self.quit)
        self.tray.setContextMenu(menu)
        self.tray.setToolTip("RyanTranslator")
        self.tray.activated.connect(self._tray_activated)
        self.tray.show()
        self._sync_controls()

    def _tray_activated(self, reason):
        if reason == QSystemTrayIcon.ActivationReason.Trigger:
            self.toggle_live()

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
        self.prefs.cancel_update()
        self._save()
        self._cleanup_audio_hooks()
        if self.hotkeys:
            self.hotkeys.close()
        if self.tray:
            self.tray.hide()
        self.overlay.hide()
        self.toast.hide()
        self.voice_hud.hide()
        self.pill.hide()
        self.studio.close()
        self.status_timer.stop()
        self.update_timer.stop()
        self.pool.close()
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
        mode = {
            "web": "Turbo Slang (Web + Glossary)",
            "local": "Local Fast GPU (Qwen2.5 1.5B)",
            "offline": "Offline OPUS",
            "endpoint": "Custom endpoint",
        }[cfg.translator]
        self.note.setText(
            f"{cfg.preset}   /   {'Russian only' if not cfg.all_russian else self.all_russian.text()} → English   /   {mode}"
        )
        source = (
            (cfg.process_name if cfg.mode == "process" else "")
            or cfg.device_name
            or "Default system output"
        )
        if not self.session:
            self._set_source(source)

    def apply_capture_route(self):
        self.save_timer.start()
        self.use_default_button.hide()
        self.prefs.change_note.hide()
        if self.session and not self.session.prepare_only and not self.session.stop.is_set():
            if hasattr(self.session, "switch_capture_route"):
                self.session.switch_capture_route(
                    self.cfg.mode,
                    self.cfg.output_device,
                    self.cfg.process_id,
                    self.cfg.process_name,
                )
            elif hasattr(self.session, "switch_output_device"):
                self.session.switch_output_device(self.cfg.output_device)
            return
        self._settings_note()

    def apply_output_device(self):
        self.apply_capture_route()

    def use_default_output(self, _checked: bool = False):
        self.cfg.output_device = DeviceSpec("", DEFAULT_HOST_API, "loopback")
        self.prefs.device_box.setCurrentIndex(0)
        self.apply_output_device()

    def _language(self, enabled):
        self.cfg.all_russian = enabled
        if self.session:
            self.session.config.all_russian = enabled
        self._settings_note()
        self.save_timer.start()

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
        if self.session:
            self.session.config.overlay.live_drafts = self.cfg.overlay.live_drafts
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
        stop = live or self.pending_start
        mic = self.studio.service.enabled
        self.pill.sync(stop, mic)
        self.action.setChecked(stop)
        self.action.setText("Subtitles   ON" if stop else "Subtitles   OFF")
        self.action.setIcon(icon("overlay", "#FFFFFF" if stop else "#AAAABA"))
        self.mic_button.setText("Mic EN → RU   ON" if mic else "Mic EN → RU   OFF")
        self.mic_button.setChecked(mic)
        self.mic_button.setEnabled(mic or self.studio.busy is None)
        self.mic_button.setIcon(icon("mic", "#FFFFFF" if mic else "#AAAABA"))
        lock = self.cfg.overlay.locked
        self.lock_button.setText("Unlock overlay" if lock else "Lock overlay")
        self.prefs.position.setText("Unlock && position overlay" if lock else "Lock overlay")
        for control in (self.lock_button, self.prefs.position):
            control.setIcon(icon("unlock" if lock else "lock"))
        for control in (self.show_overlay, self.prefs.visibility):
            control.setText("Hide overlay" if self.cfg.visible else "Show overlay")
        if self.tray:
            self.tray.setIcon(tray_icon(stop))
            self.tray.setToolTip(
                "RyanTranslator • " + ("LIVE" if stop else "OFF") + (" • Mic on" if mic else "")
            )
            self.tray_pause.setText("Turn subtitles off" if stop else "Turn subtitles on")
            self.tray_mic.setText("Disable voice mic" if mic else "Enable voice mic")
            self.tray_lock.setText(self.lock_button.text())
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

    def toggle_live(self):
        if self.closing:
            return
        job = self.session
        enabled = self.pending_start or bool(job and not job.prepare_only and not job.stop.is_set())
        if self.interactive:
            self.toast.present(
                "RyanTranslator: OFF" if enabled else "RyanTranslator: LIVE", not enabled, 1200
            )
        if enabled:
            self.pending_start = False
            job.cancel()
            if self.cfg.unload_on_pause:
                self.studio.unload()
            self.state.setText("Off")
            self.overlay.clear()
            self.overlay.set_status("idle")
            self.meter.reset()
            for bar in (self.progress, self.prefs.progress):
                bar.hide()
            self._sync_controls()
        elif job:
            self.pending_start = True
            self._sync_controls()
        else:
            self._start(False)

    def _start(self, prepare_only):
        self.failed = self.listening = False
        self._settings_note()
        self.latest_id = (-1, -1)
        self.untranslated.clear()
        self.status_timer.start()
        job = Session(self.cfg, prepare_only, self.pool)
        self.session = job
        job.level.connect(self._level)
        job.progress.connect(self._progress)
        job.status.connect(self._listening)
        job.device.connect(self.device.setText)
        job.telemetry.connect(self.latency.setText)
        job.caption.connect(self._caption)
        job.translating.connect(self._translating)
        job.failed.connect(self._failed)
        job.finished.connect(self._finished)
        self._sync_controls()
        self._progress("Preparing models", 0)
        job.thread.start()

    @Slot(float)
    def _level(self, value):
        if self.session and not self.session.stop.is_set():
            self.meter.set_level(value)

    def _set_source(self, text):
        self.source.setText(text)
        self.source.setToolTip(text)

    @Slot(str, int)
    def _progress(self, text, percent):
        if not self.session or self.session.stop.is_set():
            return
        self.state.setText(f"{percent}%")
        self._set_source(text)
        self.prefs.model_status.setText(f"{text}  ·  {percent}%")
        for bar in (self.progress, self.prefs.progress):
            bar.setValue(percent)
            bar.setVisible(percent < 100)

    @Slot(str)
    def _listening(self, text):
        if not self.session or self.session.stop.is_set():
            return
        self.listening = True
        self.overlay.discard_partial()
        self._set_source(text)
        if text.startswith("No audio on "):
            self.overlay.set_status("listening")
            self.state.setText("No audio")
            self.note.setText(text)
            self.use_default_button.show()
        elif text.startswith("Select an application "):
            self.use_default_button.hide()
            self.overlay.set_status("idle")
            self.state.setText("Select app")
            self.note.setText(text)
        elif text.startswith("Waiting for ") or text.startswith("Reconnecting"):
            self.use_default_button.hide()
            self.overlay.set_status("idle")
            self.state.setText("Reconnecting")
            self.note.setText(text)
        else:
            self.use_default_button.hide()
            self._translating(False)
        self._sync_controls()

    @Slot(bool)
    def _translating(self, busy):
        if not self.session or self.session.stop.is_set():
            return
        status = "translating" if busy else "listening"
        self.overlay.set_status(status)
        self.state.setText(status.capitalize())

    @Slot(int, int, object, str)
    def _caption(self, generation, serial, result, phase):
        job = self.session
        if not job or job.stop.is_set() or generation != job.generation:
            return
        key = (generation, serial)
        if phase == "polish":
            english = f"(Russian) {result.english}"
            self.overlay.refine(key, english, result.original)
            self.history.refine(key, english)
            return
        if phase != "final":
            if key < self.latest_id:
                return
            if key != self.latest_id:
                self.overlay.discard_partial()
            self.latest_id = key
        if result is None:
            if phase == "pending":
                self.overlay.discard_partial()
            self.untranslated.discard(key)
            return
        english = f"(Russian) {result.english}" if result.language == "ru" else result.english
        if phase == "final":
            if key in self.untranslated:
                if not self.overlay.refine(key, english, result.original) and key >= self.latest_id:
                    self.latest_id = key
                    self.overlay.push(english, result.original, True, key)
            elif key >= self.latest_id:
                self.latest_id = key
                self.overlay.push(english, result.original, True, key)
            else:
                self.overlay.refine(key, english, result.original)
            self.untranslated.discard(key)
            self.history.add(english, result.original, key)
            self._count()
            self.note.setText(
                f"{job.config.preset}   /   {result.language.upper()} → EN   /   {result.backend}"
            )
        else:
            self.overlay.push(english, result.original, phase == "pending", key)
            if phase == "pending":
                self.untranslated.add(key)

    @Slot(str)
    def _failed(self, message):
        self.failed = True
        if self.interactive:
            self.toast.present("RyanTranslator: OFF • " + message[:90], False, 3200)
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
        for widget in (
            self.progress,
            self.prefs.progress,
            self.prefs.change_note,
            self.use_default_button,
        ):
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
