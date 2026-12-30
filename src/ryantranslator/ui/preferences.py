from __future__ import annotations

import logging
from threading import Thread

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
from ryantranslator.audio.devices import DEFAULT_HOST_API, DeviceInfo, DeviceSpec, match_device
from ryantranslator.core.hotkeys import KEYS
from ryantranslator.core.updates import LATEST, check_release

from .widgets import button, card, label, page, row


def combo(choices):
    box = QComboBox()
    for title, value in choices:
        box.addItem(title, value)
    box.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
    box.setMinimumContentsLength(12)
    box.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
    box.setMaxVisibleItems(16)
    return box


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
    update_ready = Signal(str, bool)

    def __init__(self, stack, dashboard, cfg):
        super().__init__(dashboard)
        self.cfg = cfg
        self.dashboard = dashboard
        self.devices = []
        self.processes = []
        self._audio_page(page(stack))
        self._overlay_page(page(stack))
        self._keys_page(page(stack))
        self.sources_ready.connect(self._sources)
        self.update_ready.connect(self._update)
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
        slider = QSlider(Qt.Orientation.Horizontal)
        slider.setMinimumWidth(150)
        slider.setRange(low // step, high // step)
        obj = self.cfg.overlay if overlay else self.cfg
        slider.setValue(round(getattr(obj, key) * scale / step))

        def refresh(value):
            display = value * step
            number.setText(f"{display}{unit}")

        def save(value):
            refresh(value)
            setattr(obj, key, (value * step / scale) if scale != 1 else value * step)
            (self.style_changed if overlay else self.changed).emit()

        refresh(slider.value())
        slider.valueChanged.connect(save)
        field(layout, title, slider, number)

    def _audio_page(self, layout):
        capture = card(layout)
        self.refresh_button = button("Refresh", self.refresh, "reload", "quiet")
        capture.addLayout(row(label("Audio capture", "title"), None, self.refresh_button))
        self.mode = self._bind(
            combo([("System loopback", "system"), ("Per-app loopback", "process")]), "mode"
        )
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
        self.preset = self._bind(
            combo(
                [
                    ("Max Russian accent accuracy  ·  Large v3 Russian", "large-v3-russian"),
                    ("Universal max accuracy  ·  Large v3", "large-v3"),
                    ("Ultra-fast Turbo  ·  Large v3 Turbo", "large-v3-turbo"),
                ]
            ),
            "preset",
        )
        field(ai, "Whisper model", self.preset)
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
                    ("Local slang & accent repair  ·  Qwen3 4B", "local"),
                    ("Ultra-low latency  ·  Web + glossary", "web"),
                    ("OpenAI-compatible endpoint", "endpoint"),
                    ("Offline OPUS  ·  RU → EN only", "offline"),
                ]
            ),
            "translator",
        )
        field(ai, "Translator", self.translator)
        self.source = self._bind(combo([("Russian only (ru)", "ru"), ("Auto-detect", "auto")]), "source")
        field(ai, "Source language", self.source)
        self.hide_english = self._bind(QCheckBox("Hide English speech"), "hide_english")
        self.fallback = self._bind(
            QCheckBox("Use Google if the translator is unavailable"), "web_fallback"
        )
        ai.addLayout(row(self.hide_english, None, self.fallback))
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
        self.hide_english.setVisible(self.cfg.source == "auto")
        self.hide_english.setEnabled(self.cfg.source == "auto")
        self.process_box.setEnabled(self.cfg.mode == "process")
        for entry in self.endpoint_fields:
            entry.setVisible(self.cfg.translator == "endpoint")
        self.fallback.setVisible(self.cfg.translator in ("local", "endpoint"))
        self.privacy.setText(
            {
                "local": "Local OPUS previews appear immediately. Qwen3 refines finished phrases, using six previous lines. The first download includes 2.5 GB for Qwen.",
                "web": "Final phrases go to Google. Offline Russian translation takes over if the service is unavailable.",
                "endpoint": "Your endpoint receives text, matching slang and recent context. Use HTTPS or localhost. No API key is saved.",
                "offline": "Speech and translation stay on this PC. Select Qwen, Web or an endpoint for the English-to-Russian mic.",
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
                    "If app capture fails, all sound from the selected output is captured. "
                    "Live subtitles only listen to playback."
                    if supports_process_loopback()
                    else "App capture requires Windows build 20348 or newer. Using system audio."
                )
                processes = list_processes()
                snapshot, _ = self.dashboard.audio_manager.refresh(reason=reason)
                devices = list(snapshot.loopbacks)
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
                (i for i, n in processes if n == self.cfg.process_name and i == self.cfg.process_id),
                next((i for i, n in processes if n == self.cfg.process_name), None),
            )
            if current is None:
                box.addItem(f"{self.cfg.process_name} (unavailable)", self.cfg.process_id)
                box.setCurrentIndex(box.count() - 1)
            else:
                box.setCurrentIndex(box.findData(current))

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
        self.changed.emit()

    def _process_selected(self):
        self.cfg.process_id = self.process_box.currentData()
        self.cfg.process_name = dict(self.processes).get(self.cfg.process_id, "")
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
        self.update_status = label("Checking GitHub…", "sub", True)
        self.check_button = button("Check for updates", self.check, "reload")
        self.open_button = button(
            "Open latest release", lambda: QDesktopServices.openUrl(QUrl(LATEST)), "export"
        )
        self.open_button.hide()
        updates.addLayout(row(self.update_status, None, self.open_button, self.check_button))
        tray = card(layout)
        tray.addLayout(
            row(
                label("Closing the dashboard keeps RyanTranslator in the system tray.", "sub", True),
                None,
                button("Quit RyanTranslator", self.dashboard.quit),
            )
        )
        layout.addStretch()

    def check(self):
        self.check_button.setEnabled(False)
        self.update_status.setText("Checking GitHub…")
        Thread(
            target=lambda: self.update_ready.emit(*check_release()), daemon=True, name="updates"
        ).start()

    def _update(self, text, newer):
        self.update_status.setText(text)
        self.open_button.setVisible(newer)
        self.check_button.setEnabled(True)
