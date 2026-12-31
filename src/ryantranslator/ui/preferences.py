from __future__ import annotations

import logging
from datetime import datetime
from threading import Event, Thread

from PySide6.QtCore import QObject, Qt, QUrl, Signal
from PySide6.QtGui import QColor, QDesktopServices, QKeySequence
from PySide6.QtWidgets import (
    QCheckBox,
    QColorDialog,
    QComboBox,
    QKeySequenceEdit,
    QLineEdit,
    QProgressBar,
    QSizePolicy,
    QSlider,
)

from ryantranslator import __version__
from ryantranslator.audio.capture import PREFERRED_VOICE_APPS
from ryantranslator.audio.devices import (
    DEFAULT_HOST_API,
    DeviceInfo,
    DeviceSpec,
    friendly_device_label,
    match_device,
)
from ryantranslator.core.hotkeys import KEYS
from ryantranslator.core.updates import (
    LATEST,
    ReleaseInfo,
    detect_install_dir,
    download_update,
    fetch_latest_release,
    launch_installer,
)

from .widgets import button, card, label, page, row


class _NoWheelComboBox(QComboBox):
    """Ignore scroll-wheel events when closed so scrolling a settings tab never changes values."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    def wheelEvent(self, event):
        event.ignore()


class _NoWheelSlider(QSlider):
    """Ignore scroll-wheel events so scrolling a settings tab never nudges sliders."""

    def __init__(self, orientation=Qt.Orientation.Horizontal, parent=None):
        super().__init__(orientation, parent)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    def wheelEvent(self, event):
        event.ignore()


def combo(choices):
    box = _NoWheelComboBox()
    for title, value in choices:
        box.addItem(title, value)
    box.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
    box.setMinimumContentsLength(12)
    box.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
    box.setMaxVisibleItems(16)
    return box


def slider(low: int, high: int, value: int):
    control = _NoWheelSlider(Qt.Orientation.Horizontal)
    control.setRange(low, high)
    control.setValue(value)
    return control


def field(layout, title, *controls):
    text = label(title)
    text.setFixedWidth(172)
    text.setBuddy(controls[0])
    controls[0].setAccessibleName(title)
    layout.addLayout(row(text, *controls))


class Preferences(QObject):
    changed = Signal()
    style_changed = Signal()
    sources_ready = Signal(object, object, str)
    update_ready = Signal(str, object)
    update_progress = Signal(str, int)
    update_finished = Signal(str, object)

    def __init__(self, stack, dashboard, cfg):
        super().__init__(dashboard)
        self.cfg = cfg
        self.dashboard = dashboard
        self.devices = []
        self.processes = []
        self.available_release: ReleaseInfo | None = None
        self._updating = False
        self._update_stop: Event | None = None
        self._audio_page(page(stack))
        self._overlay_page(page(stack))
        self._keys_page(page(stack))
        self.sources_ready.connect(self._sources)
        self.update_ready.connect(self._update)
        self.update_progress.connect(self._on_update_progress)
        self.update_finished.connect(self._on_update_finished)
        self._dependencies()

    def _bind(self, widget, key, overlay=False):
        obj = self.cfg.overlay if overlay else self.cfg

        def save(value):
            setattr(obj, key, value)
            if overlay:
                self.style_changed.emit()
            else:
                self._dependencies()
                self.changed.emit()

        if isinstance(widget, QComboBox):
            widget.setCurrentIndex(widget.findData(getattr(obj, key)))
            widget.currentIndexChanged.connect(lambda: save(widget.currentData()))
        else:
            widget.setChecked(getattr(obj, key))
            widget.toggled.connect(save)
        return widget

    def _slider(self, layout, title, key, low, high, unit, overlay=True, scale=1, step=1):
        number = label("", "value")
        number.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        number.setFixedWidth(78)
        slider_widget = _NoWheelSlider(Qt.Orientation.Horizontal)
        slider_widget.setMinimumWidth(150)
        slider_widget.setRange(low // step, high // step)
        obj = self.cfg.overlay if overlay else self.cfg
        slider_widget.setValue(round(getattr(obj, key) * scale / step))

        def refresh(value):
            display = value * step
            number.setText(f"{display}{unit}")

        def save(value):
            refresh(value)
            setattr(obj, key, (value * step / scale) if scale != 1 else value * step)
            (self.style_changed if overlay else self.changed).emit()

        refresh(slider_widget.value())
        slider_widget.valueChanged.connect(save)
        field(layout, title, slider_widget, number)

    def _audio_page(self, layout):
        speech = card(layout)
        speech.addWidget(label("Speech recognition", "title"))
        self.preset = self._bind(
            combo(
                [
                    ("GigaAM-v4 RNN-T · Recommended for Russian streaming", "gigaam_rnnt"),
                    ("GigaAM-v4 CTC · Ultra-fast", "gigaam_ctc"),
                    ("GigaAM-Multilingual-v2 · 21 CIS/EU languages", "gigaam_multi"),
                    ("Whisper large-v3-turbo · Balanced fallback", "large-v3-turbo"),
                    ("Whisper large-v3 · Heavy accents", "large-v3"),
                    ("Whisper large-v3 Russian · Russian specialist", "large-v3-russian"),
                ]
            ),
            "preset",
        )
        field(speech, "STT engine", self.preset)
        self.context_label = label("Streaming context")
        self.context_label.setFixedWidth(172)
        self.context = self._bind(
            combo(
                [
                    ("160 ms · Ultra-fast", 160),
                    ("320 ms · Balanced", 320),
                    ("640 ms · Max accent accuracy", 640),
                ]
            ),
            "future_context_ms",
        )
        self.context.setAccessibleName("Streaming future context")
        speech.addLayout(row(self.context_label, self.context))
        self.all_russian = QCheckBox()
        self.all_russian.setChecked(self.cfg.all_russian)
        self.all_russian.toggled.connect(self.dashboard.all_russian.setChecked)
        self.dashboard.all_russian.toggled.connect(self.all_russian.setChecked)
        speech.addWidget(self.all_russian)
        speech.addWidget(self._bind(QCheckBox("Clean noisy/muffled mics"), "denoise"))
        capture = card(layout)
        self.refresh_button = button("Refresh", self.refresh, "reload", "quiet")
        capture.addLayout(row(label("Audio capture", "title"), None, self.refresh_button))
        self.mode = combo([("System loopback", "system"), ("Per-app loopback", "process")])
        self.mode.setCurrentIndex(max(0, self.mode.findData(self.cfg.mode)))
        self.mode.currentIndexChanged.connect(self._mode_changed)
        field(capture, "Capture mode", self.mode)
        self.device_box = combo([("Default playback device", None)])
        self.device_box.activated.connect(self._device_selected)
        field(capture, "Output device", self.device_box)
        self.process_box = combo([("Select a running application", None)])
        self.process_box.activated.connect(self._process_selected)
        field(capture, "Application", self.process_box)
        self.route_hint = label("", "sub", True)
        capture.addWidget(self.route_hint)
        self.change_note = label("", "status", True)
        self.change_note.hide()
        capture.addWidget(self.change_note)
        ai = card(layout)
        ai.addWidget(label("Speech & translation", "title"))
        self.load_button = button("Prepare model", self.dashboard.prepare, "export")
        self.model_status = label("Ready to prepare", "sub", True)
        ai.addLayout(row(self.model_status, None, self.load_button))
        self.progress = QProgressBar()
        self.progress.setTextVisible(False)
        self.progress.hide()
        ai.addWidget(self.progress)
        self.translator = self._bind(
            combo(
                [
                    ("Turbo Slang  ·  Web + Slang Glossary (~150ms)", "web"),
                    ("Local Fast GPU  ·  Qwen2.5 1.5B (~200ms)", "local"),
                    ("OpenAI-compatible endpoint", "endpoint"),
                    ("Offline OPUS  ·  RU → EN only (~30ms)", "offline"),
                ]
            ),
            "translator",
        )
        field(ai, "Translator", self.translator)
        self.polish = self._bind(QCheckBox("Instant OPUS + smart Qwen polish (400 ms)"), "smart_polish")
        ai.addWidget(self.polish)
        self.fallback = self._bind(
            QCheckBox("Use Google if the translator is unavailable"), "web_fallback"
        )
        ai.addWidget(self.fallback)
        self.endpoint_fields = []
        for key, hint in (
            ("endpoint", "Base URL ending in /v1"),
            ("endpoint_model", "Model name"),
            ("api_key", "Optional API key, kept for this session only"),
        ):
            entry = QLineEdit(getattr(self.cfg, key, ""))
            entry.setAccessibleName(hint)
            entry.setPlaceholderText(hint)
            if key == "api_key":
                entry.setEchoMode(QLineEdit.EchoMode.Password)
            entry.textEdited.connect(lambda value, key=key: self._save_endpoint(key, value))
            self.endpoint_fields.append(entry)
            ai.addWidget(entry)
        self.privacy = label("", "sub", True)
        ai.addWidget(self.privacy)
        timing = card(layout)
        timing.addWidget(label("Speech detection", "title"))
        self._slider(timing, "VAD threshold", "threshold", 10, 90, "%", False, scale=100)
        self._slider(timing, "Pause to finalize", "silence_ms", 200, 1500, " ms", False, step=25)
        timing.addWidget(
            label(
                "Lower the threshold for quiet voices. Raise it to ignore more background noise.",
                "sub",
                True,
            )
        )
        layout.addStretch()

    def _save_endpoint(self, key, value):
        setattr(self.cfg, key, value.strip())
        self.changed.emit()

    def _dependencies(self):
        native = self.cfg.preset.startswith("gigaam_")
        self.context_label.setVisible(native)
        self.context.setVisible(native)
        self.all_russian.setText(
            "Show everything, including English (off filters English)"
            if native
            else "All-Russian VC · Skip language detection for heavy accents"
        )
        self.dashboard.all_russian.setText("Show English" if native else "All-Russian VC")
        self.polish.setVisible(self.cfg.translator == "local")
        self.process_box.setEnabled(self.cfg.mode == "process")
        for entry in self.endpoint_fields:
            entry.setVisible(self.cfg.translator == "endpoint")
        self.fallback.setVisible(self.cfg.translator in ("local", "endpoint"))
        self.privacy.setText(
            {
                "web": "Google receives finalized text with slang hints. Drafts and offline fallback use local OPUS.",
                "local": "Local Qwen2.5 1.5B runs on GPU (~1.2 GB VRAM, ~200ms) with instant OPUS previews and 4-turn context.",
                "endpoint": "Your endpoint receives text, matching slang and recent context. Use HTTPS or localhost. No API key is saved.",
                "offline": "Speech and translation stay 100% offline on this PC (~30ms OPUS RU → EN).",
            }[self.cfg.translator]
        )

    def refresh(self, _checked: bool = False, *, reason: str = "manual"):
        if not self.refresh_button.isEnabled():
            return
        self.refresh_button.setEnabled(False)

        def scan():
            devices, processes = [], []
            try:
                from ryantranslator.audio import list_processes, supports_process_loopback

                message = (
                    "Per-app loopback isolates only the selected app (e.g. Discord.exe) and ignores game audio. "
                    "Changes apply live."
                    if supports_process_loopback()
                    else "App capture requires Windows build 20348 or newer. Using system audio."
                )
                snapshot, _ = self.dashboard.audio_manager.refresh(reason=reason)
                devices = list(snapshot.loopbacks)
                processes = list_processes()
                if snapshot.pa_error and not devices:
                    message = "Couldn’t list audio sources. Check the playback device and refresh."
            except Exception:
                logging.exception("Device refresh failed")
                message = "Couldn’t list audio sources. Check the playback device and refresh."
            self.sources_ready.emit(devices, processes, message)

        Thread(target=scan, name="audio-sources", daemon=True).start()

    def apply_snapshot(self, snapshot) -> None:
        self._populate_devices(list(snapshot.loopbacks))

    def _populate_devices(self, devices) -> None:
        normalized: list[DeviceInfo] = []
        for item in devices:
            if isinstance(item, DeviceInfo):
                normalized.append(item)
            else:
                idx, title = item
                normalized.append(
                    DeviceInfo(
                        index=int(idx),
                        name=str(title),
                        host_api_name=DEFAULT_HOST_API,
                        direction="loopback",
                        is_loopback=True,
                    )
                )
        self.devices = normalized
        box = self.device_box
        default_dev = next((d for d in normalized if d.is_default), None)
        default_label = (
            f"Default playback device ({friendly_device_label(default_dev.name)})"
            if default_dev is not None
            else "Default playback device"
        )
        box.setItemText(0, default_label)
        while box.count() > 1:
            box.removeItem(box.count() - 1)
        for dev in normalized:
            box.addItem(dev.name, dev.spec)
        if self.cfg.output_device.device_name:
            matched = match_device(normalized, self.cfg.output_device, direction="loopback")
            if matched is None:
                box.addItem(
                    f"{self.cfg.output_device.device_name} (disconnected)",
                    DeviceSpec(
                        self.cfg.output_device.device_name,
                        self.cfg.output_device.host_api_name,
                        "loopback",
                    ),
                )
                box.setCurrentIndex(box.count() - 1)
            else:
                for i in range(1, box.count()):
                    spec = box.itemData(i)
                    if isinstance(spec, DeviceSpec) and spec.device_name == matched.name:
                        box.setCurrentIndex(i)
                        break
        else:
            box.setCurrentIndex(0)

    def _sources(self, devices, processes, message):
        self.refresh_button.setEnabled(True)
        self.route_hint.setText(message)
        self._populate_devices(devices)
        self.processes = processes
        box = self.process_box
        while box.count() > 1:
            box.removeItem(box.count() - 1)
        for index, title in processes:
            box.addItem(f"{title}  ·  PID {index}", index)
        if self.cfg.process_name:
            current = next(
                (
                    i
                    for i, n in processes
                    if n.casefold() == self.cfg.process_name.casefold() and i == self.cfg.process_id
                ),
                next(
                    (i for i, n in processes if n.casefold() == self.cfg.process_name.casefold()),
                    None,
                ),
            )
            if current is None:
                box.addItem(f"{self.cfg.process_name} (unavailable)", self.cfg.process_id)
                box.setCurrentIndex(box.count() - 1)
            else:
                box.setCurrentIndex(box.findData(current))
                if current != self.cfg.process_id:
                    self.cfg.process_id = current
                    if self.cfg.mode == "process" and hasattr(self.dashboard, "apply_capture_route"):
                        self.dashboard.apply_capture_route()
        elif self.cfg.mode == "process":
            self._auto_select_voice_app(apply_live=True)

    def _auto_select_voice_app(self, *, apply_live: bool = False) -> bool:
        """When entering Per-app loopback with no app selected, auto-select Discord if running."""
        if self.cfg.process_name or not self.processes:
            return False
        preferred = set(PREFERRED_VOICE_APPS)
        match = next((item for item in self.processes if item[1].casefold() in preferred), None)
        if match is None:
            return False
        pid, name = match
        idx = self.process_box.findData(pid)
        if idx >= 1:
            self.process_box.setCurrentIndex(idx)
        self.cfg.process_id = pid
        self.cfg.process_name = name
        if apply_live and hasattr(self.dashboard, "apply_capture_route"):
            self.dashboard.apply_capture_route()
        return True

    def _mode_changed(self):
        self.cfg.mode = self.mode.currentData()
        self._dependencies()
        if self.cfg.mode == "process":
            if not self.cfg.process_name:
                self._auto_select_voice_app(apply_live=False)
            if not self.processes:
                self.refresh(reason="mode")
        if hasattr(self.dashboard, "apply_capture_route"):
            self.dashboard.apply_capture_route()
        else:
            self.changed.emit()

    def _device_selected(self):
        spec = self.device_box.currentData()
        if isinstance(spec, DeviceSpec):
            self.cfg.output_device = DeviceSpec(
                device_name=spec.device_name,
                host_api_name=spec.host_api_name,
                direction="loopback",
            )
        else:
            self.cfg.output_device = DeviceSpec("", DEFAULT_HOST_API, "loopback")
        if hasattr(self.dashboard, "apply_capture_route"):
            self.dashboard.apply_capture_route()
        elif hasattr(self.dashboard, "apply_output_device"):
            self.dashboard.apply_output_device()
        else:
            self.changed.emit()

    def _process_selected(self):
        self.cfg.process_id = self.process_box.currentData()
        self.cfg.process_name = dict(self.processes).get(self.cfg.process_id, "")
        if hasattr(self.dashboard, "apply_capture_route"):
            self.dashboard.apply_capture_route()
        else:
            self.changed.emit()

    def _overlay_page(self, layout):
        display = card(layout)
        self.visibility = button("", self.dashboard.toggle_visibility, "eye")
        self.position = button("", self.dashboard.toggle_lock)
        display.addLayout(row(label("Placement", "title"), None, self.visibility, self.position))
        display.addLayout(
            row(
                label("Drag the unlocked frame or stretch its sides.", "sub"),
                None,
                button("Reset to bottom-center", self.dashboard.reset_position, "reload"),
            )
        )
        text = card(layout)
        text.addLayout(
            row(
                label("Cinema subtitles", "title"),
                None,
                button("Test subtitle", self.dashboard.preview, "overlay"),
            )
        )
        self.color = button("", self._pick_color)
        self._show_color()
        field(text, "Text color", self.color)
        self._slider(text, "Font size", "font_size", 16, 64, " px")
        self._slider(text, "Outline", "outline", 0, 8, " px")
        self._slider(text, "Background opacity", "opacity", 0, 95, "%")
        self._slider(text, "Subtitle stack depth", "max_lines", 1, 4, "")
        self._slider(text, "Fade after silence", "fade_seconds", 1, 30, " s")
        text.addLayout(
            row(
                self._bind(QCheckBox("Show original Russian"), "show_original", True),
                None,
                self._bind(QCheckBox("Show status dot"), "show_dot", True),
            )
        )
        text.addWidget(
            self._bind(QCheckBox("Show live draft previews while speaking"), "live_drafts", True)
        )
        layout.addStretch()

    def _show_color(self):
        color = self.cfg.overlay.text_color
        foreground = "#141419" if QColor(color).lightness() > 145 else "#FFFFFF"
        self.color.setText(color.upper())
        self.color.setStyleSheet(f"background: {color}; color: {foreground};")

    def _pick_color(self):
        color = QColorDialog.getColor(
            QColor(self.cfg.overlay.text_color), self.dashboard, "Subtitle color"
        )
        if color.isValid():
            self.cfg.overlay.text_color = color.name()
            self._show_color()
            self.style_changed.emit()

    def _keys_page(self, layout):
        keys = card(layout)
        keys.addWidget(label("Global hotkeys", "title"))
        self.master = QKeySequenceEdit(QKeySequence(self.cfg.master_key))
        self.master.setMaximumSequenceLength(1)
        self.master.setMaximumWidth(170)
        self.master_status = label("", "sub")
        keys.addLayout(
            row(
                label("Live subtitles on / off"),
                None,
                self.master_status,
                self.master,
                button("Apply", self.dashboard.bind_master),
            )
        )
        self.pill = QCheckBox("Show the floating quick toggle")
        self.pill.setChecked(self.cfg.show_pill)
        self.pill.toggled.connect(self.dashboard.show_pill)
        self.unload = QCheckBox("Unload GPU on pause")
        self.unload.setChecked(self.cfg.unload_on_pause)
        self.unload.toggled.connect(self.dashboard.unload_setting)
        keys.addLayout(row(self.pill, None, self.unload))
        self.key_status = {}
        titles = ("Show or hide overlay", "Lock or unlock overlay", "Alternate live toggle")
        for key, title in zip(KEYS, titles, strict=True):
            self.key_status[key] = label("", "sub")
            keys.addLayout(
                row(label(title), None, self.key_status[key], label(f"Ctrl  +  Shift  +  {key}", "key"))
            )
        keys.addWidget(
            label("Use borderless windowed mode to keep subtitles visible over games.", "sub", True)
        )
        updates = card(layout)
        updates.addLayout(
            row(label("Updates", "title"), None, label(f"Installed  v{__version__}", "chip"))
        )
        self.auto_update = self._bind(
            QCheckBox("Automatically check for updates on startup"), "auto_check_updates"
        )
        self.auto_update.toggled.connect(self._on_auto_update_toggled)
        updates.addWidget(self.auto_update)
        self.update_status = label("Ready to check GitHub", "sub", True)
        self.update_bar = QProgressBar()
        self.update_bar.setTextVisible(False)
        self.update_bar.hide()
        self.install_button = button("Download && install", self.install_update, "export", "primary")
        self.install_button.hide()
        self.cancel_update_button = button("Cancel", self.cancel_update)
        self.cancel_update_button.hide()
        self.check_button = button("Check for updates", lambda: self.check(manual=True), "reload")
        self.open_button = button("Open latest release", self._open_release, "export")
        self.open_button.hide()
        updates.addWidget(self.update_bar)
        updates.addLayout(
            row(
                self.update_status,
                None,
                self.cancel_update_button,
                self.install_button,
                self.open_button,
                self.check_button,
            )
        )
        tray = card(layout)
        tray.addLayout(
            row(
                label("Closing the dashboard keeps RyanTranslator in the system tray.", "sub", True),
                None,
                button("Quit RyanTranslator", self.dashboard.quit),
            )
        )
        layout.addStretch()

    def _open_release(self, _checked: bool = False):
        url = self.available_release.html_url if self.available_release else LATEST
        QDesktopServices.openUrl(QUrl(url))

    def check(self, *, manual: bool = False):
        if self._updating or not self.check_button.isEnabled():
            return
        self.check_button.setEnabled(False)
        self.update_status.setText("Checking GitHub…")
        Thread(
            target=lambda: self.update_ready.emit(*fetch_latest_release(check_pending=manual)),
            daemon=True,
            name="updates",
        ).start()

    def _on_auto_update_toggled(self, enabled: bool):
        if enabled and self.available_release is None and not self._updating:
            self.check()

    def _update(self, text, release):
        self.available_release = release
        status = (
            f"No newer release  ·  checked {datetime.now():%H:%M:%S}"
            if release is None and text == "You’re up to date"
            else text
        )
        self.update_status.setText(status)
        has_release = release is not None
        can_install = bool(has_release and release.can_auto_update)
        self.open_button.setVisible(has_release)
        self.install_button.setVisible(can_install)
        if can_install:
            self.install_button.setText(f"Install {release.tag}")
        self.check_button.setEnabled(not self._updating)
        self.dashboard.show_update_banner(release)

    def install_update(self, _checked: bool = False):
        release = self.available_release
        if self._updating or release is None or not release.can_auto_update:
            return
        self._updating = True
        stop = self._update_stop = Event()
        self.install_button.setEnabled(False)
        self.check_button.setEnabled(False)
        self.cancel_update_button.show()
        self.update_bar.setValue(0)
        self.update_bar.show()
        self.dashboard.set_update_busy(f"Downloading {release.tag}…")

        def work():
            try:
                path = download_update(release, self.update_progress.emit, stop)
                self.update_finished.emit("", path)
            except InterruptedError:
                self.update_finished.emit("Update cancelled", None)
            except Exception as exc:
                logging.warning("Auto-update failed: %s", exc)
                self.update_finished.emit(str(exc) or "Update download failed.", None)

        Thread(target=work, daemon=True, name="update-download").start()

    def cancel_update(self, _checked: bool = False):
        if self._update_stop is not None:
            self._update_stop.set()

    def _on_update_progress(self, text, percent):
        if not self._updating:
            return
        label_text = f"{text}  ·  {percent}%" if percent else text
        self.update_status.setText(label_text)
        self.update_bar.setValue(percent)
        self.dashboard.set_update_busy(label_text)

    def _on_update_finished(self, error, path):
        self._updating = False
        self._update_stop = None
        self.cancel_update_button.hide()
        self.update_bar.hide()
        self.check_button.setEnabled(True)
        self.install_button.setEnabled(True)
        if path is not None:
            try:
                launch_installer(path, silent=True, install_dir=detect_install_dir())
            except Exception as exc:
                logging.exception("Failed to launch update installer")
                msg = f"Could not launch installer: {exc}"
                self.update_status.setText(msg)
                self.dashboard.note.setText(msg)
                self.dashboard.show_update_banner(self.available_release)
                return
            self.update_status.setText("Installing update…")
            self.dashboard.quit()
            return
        if error:
            self.update_status.setText(error)
            self.dashboard.note.setText(error)
            self.dashboard.show_update_banner(self.available_release)
