"""Voice setup, explicit recording and local-by-default test playback."""

from copy import deepcopy
from pathlib import Path
from threading import Event

from PySide6.QtCore import QObject, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QKeySequence
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QCheckBox,
    QFileDialog,
    QKeySequenceEdit,
    QLineEdit,
    QProgressBar,
)

from ryantranslator.audio.devices import DEFAULT_HOST_API, DeviceInfo, DeviceSpec, match_device
from ryantranslator.config import data_dir
from ryantranslator.core.hotkeys import HOLD
from ryantranslator.voice_mic import dataset, profiles, router, soundboard
from ryantranslator.voice_mic.service import VoiceService, background
from ryantranslator.voice_mic.tts import read_audio

from .hud import TypeBar
from .preferences import combo, field, slider
from .style import icon
from .widgets import LevelMeter, button, card, label, page, row


def _format_duration(seconds: float) -> str:
    total = max(0, int(seconds))
    mins, secs = divmod(total, 60)
    hrs, mins = divmod(mins, 60)
    return f"{hrs}:{mins:02d}:{secs:02d}" if hrs else f"{mins}:{secs:02d}"


class Studio(QObject):
    scanned = Signal(object, object, str)
    done = Signal(str)
    board_ready = Signal(str)
    record_progress = Signal(str, int)
    record_level = Signal(float)
    preview_done = Signal(str)
    pitch_ready = Signal(int)

    def __init__(self, stack, dashboard):
        super().__init__(dashboard)
        self.dashboard = dashboard
        self.cfg = dashboard.cfg
        self.cache_requested = self.cfg.board_enabled
        self.service = VoiceService(dashboard.pool, manager=dashboard.audio_manager)
        self.voices = self.service.voices
        self.busy = None
        self.starting = False
        layout = page(stack)
        cable = card(layout)
        self.banner = label("Checking VB-Cable…", "status")
        self.refresh = button("Refresh", self.scan, "reload", "quiet")
        self.download = button(
            "Get VB-Cable",
            lambda: QDesktopServices.openUrl(QUrl("https://vb-audio.com/Cable/")),
            "export",
        )
        cable.addLayout(row(self.banner, None, self.download, self.refresh))
        self.setup = label(
            "1   Install VB-Cable and restart Windows.     2   Select CABLE Input here.\n"
            "3   In Discord → Voice & Video, set the input device to CABLE Output.",
            "sub",
            True,
        )
        cable.addWidget(self.setup)
        self.status = label(
            "Mic is off. Your normal voice passes through only while Virtual Mic is on.", "sub", True
        )
        cable.addWidget(self.status)
        controls = card(layout)
        self.switch = button("Enable virtual mic", self.toggle, "mic", "primary")
        controls.addLayout(row(label("Push to translate", "title"), None, self.switch))
        self.mic = combo([])
        self.cable = combo([])
        self.key = combo([(key, key) for key in HOLD])
        self.mode = combo(
            [("Default Russian Voices", "default_voices"), ("Ryan Profile (RVC)", "ryan_rvc")]
        )
        self.mode.setCurrentIndex(max(0, self.mode.findData(self.cfg.voice_mode)))
        self.voice = combo(
            [("Dmitry  ·  Online Neural", "dmitry"), ("Svetlana  ·  Online Neural", "svetlana")]
            + [
                (name.title() + "  ·  Offline Silero", name)
                for name in ("aidar", "eugene", "baya", "kseniya", "xenia")
            ]
        )
        self.key.setCurrentIndex(max(0, self.key.findData(self.cfg.ptt_key)))
        self.voice.setCurrentIndex(max(0, self.voice.findData(self.cfg.voice)))
        for widget, title, key in [
            (self.mic, "Real microphone", "mic_device"),
            (self.cable, "Virtual output", "cable_device"),
            (self.key, "Hold to translate", "ptt_key"),
            (self.mode, "Voice mode", "voice_mode"),
            (self.voice, "Voice preset", "voice"),
        ]:
            field(controls, title, widget)
            widget.activated.connect(
                lambda _, widget=widget, key=key: self._change(key, widget.currentData())
            )
        self.meter = LevelMeter()
        self.meter.setAccessibleName("Microphone level")
        field(controls, "Mic level", self.meter)
        volume = slider(0, 70, self.cfg.sidetone)
        self.percent = label(f"{self.cfg.sidetone}%", "value")
        self.percent.setFixedWidth(42)
        volume.valueChanged.connect(self._volume)
        field(controls, "Local sidetone", volume, self.percent)
        self.timing = label("STT: — | TR: — | TTS: — | RVC: — | Total: —", "sub")
        field(controls, "Voice latency", self.timing)
        toggles = []
        for key, title in (
            ("normalize_voice", "Match volume"),
            ("mute_processing", "Mute while translating"),
        ):
            control = QCheckBox(title)
            control.setChecked(getattr(self.cfg, key))
            control.toggled.connect(lambda value, key=key: self._change(key, value))
            toggles.append(control)
        controls.addLayout(row(*toggles, None))
        self.settings = [self.mic, self.cable, self.key, *toggles]
        controls.addWidget(
            label(
                "Hold the key to mute the cable and record English. Release to speak Russian. "
                "Tap Del (while holding the hotkey, translating, or speaking) or Esc to cancel. "
                "Edge voices send Russian text to Microsoft. Use headphones for cues and monitoring.",
                "sub",
                True,
            )
        )

        self.bar = TypeBar()
        self.bar.submitted.connect(self._typed)
        self.bar.dismissed.connect(self.service.typing.clear)
        self.service.alert.connect(self._alert)
        self.tasks = Event()
        self.board_stop = Event()
        self.debounce = QTimer(self, singleShot=True, interval=650)
        self.debounce.timeout.connect(self._render)
        self.delivery = QButtonGroup(self)
        pills = []
        for name in ("Chill", "Normal", "Hyped"):
            pill = button(name, lambda _, n=name: self._change("delivery", n))
            pill.setCheckable(True)
            pill.setChecked(self.cfg.delivery == name)
            pill.setStyleSheet(
                "QPushButton { border-radius:15px; padding:7px 18px; } QPushButton:checked { background:#E11D48; color:white; }"
            )
            self.delivery.addButton(pill)
            pills.append(pill)
        field(controls, "Delivery", *pills, None)
        self.speed = self._slider(controls, "Voice speed", "voice_speed", 65, 160, 100, "x")
        self.speed.setSingleStep(5)
        self.speed.setPageStep(5)
        self._slider(controls, "Release tail", "tail_ms", 0, 300, unit=" ms")
        self._slider(controls, "Mic noise gate", "noise_gate", -65, -15, unit=" dB")
        self.type_edit = QKeySequenceEdit(QKeySequence(self.cfg.type_key))
        self.type_edit.setMaximumSequenceLength(1)
        self.type_edit.editingFinished.connect(self._type_key)
        field(
            controls,
            "Type to speak",
            self.type_edit,
            label("English or /ru  •  Enter sends to VC  •  Esc cancels", "sub"),
        )
        self.keys_note = label(
            "Ctrl+Shift+C   Copy subtitle       Ctrl+Shift+R   Replay last three", "sub", True
        )
        controls.addWidget(self.keys_note)

        profile = card(layout)
        self.profile = label("No profile", "chip")
        self.importer = button("Import .pth or .zip", self._import, "export")
        self.preload = button("Preload", self._preload)
        profile.addLayout(
            row(label("Ryan RVC Profile", "title"), self.profile, None, self.importer, self.preload)
        )
        self.selected_profile = label(
            "Selected model: None — import a .pth or .zip to use your voice", "status", True
        )
        profile.addWidget(self.selected_profile)
        self.progress = QProgressBar()
        self.progress.hide()
        profile.addWidget(self.progress)
        self.message = label(
            "Import a trusted Applio export. You can add an optional .index after choosing a .pth.",
            "sub",
            True,
        )
        profile.addWidget(self.message)
        self.pitch = self._slider(profile, "Pitch shift", "pitch_shift", -12, 12, unit=" st")
        self.auto = button("Auto-Match Pitch", lambda: self._work("pitch"))
        profile.addLayout(
            row(
                self.auto,
                label("Uses your saved dataset or records five seconds of speech.", "sub", True),
                None,
            )
        )
        self._slider(profile, "Index influence", "index_rate", 0, 100, 100)
        self._slider(profile, "Consonant protect", "protect", 0, 50, 100)
        self._slider(profile, "RMS mix", "rms_mix_rate", 0, 100, 100)
        self._slider(profile, "RMVPE filter radius", "filter_radius", 0, 7)
        self.phrase = QLineEdit("/ru Привет! Как дела?")
        self.phrase.setMaxLength(350)
        self.local = button("Test locally", lambda: self._work("local"), "play")
        self.send = button(
            "Test to Discord VC", lambda: self._typed(self.phrase.text()), "mic", "primary"
        )
        self.cancel = button("Cancel", self._cancel)
        profile.addLayout(row(self.phrase, self.local, self.send, self.cancel))

        board = card(layout)
        self.shortcuts = QCheckBox("Enable Alt+1–6")
        self.shortcuts.setChecked(self.cfg.board_enabled)
        self.shortcuts.toggled.connect(self._toggle_board)
        board.addLayout(
            row(
                label("Phrase soundboard", "title"),
                self.shortcuts,
                None,
                button("Pre-Render All", lambda: self._render(force=True), "reload"),
            )
        )
        self.board_note = label(
            "Play routes a cached phrase to VC. Editing a phrase refreshes the cache.", "sub", True
        )
        board.addWidget(self.board_note)
        self.board_ready.connect(self.board_note.setText)
        for i, pair in enumerate(self.cfg.phrases):
            name = QLineEdit(pair[0])
            name.setMaximumWidth(210)
            phrase = QLineEdit(pair[1])
            for j, entry in enumerate((name, phrase)):
                entry.setMaxLength(160)
                entry.setAccessibleName(f"Slot {i + 1} " + ("Russian" if j else "English"))
                entry.editingFinished.connect(lambda i=i, j=j, e=entry: self._edit(i, j, e))
            board.addLayout(
                row(
                    label(f"Alt+{i + 1}", "chip"),
                    name,
                    phrase,
                    button("Play", lambda _, i=i: self._play(i), "play"),
                )
            )

        recorder = card(layout)
        self.dataset = data_dir() / "voice_profiles" / "dataset.wav"
        self.paused, self.finish = Event(), Event()
        self.record_buffer = router.RecordBuffer()
        self.record_ticks = 0
        self._previewing = False
        self._preview_stop: Event | None = None
        self.record = button("Start", lambda: self._work("record"), "mic", "primary")
        self.pause = button("Pause", self._pause)
        self.preview_record = button("Play", self._preview_record, "play")
        self.stop_record = button("Stop", self._stop_record)
        recorder.addLayout(
            row(
                label("RVC dataset recorder", "title"),
                None,
                self.record,
                self.pause,
                self.preview_record,
                self.stop_record,
            )
        )
        self.record_meter = LevelMeter()
        self.record_meter.setAccessibleName("Recorder microphone level")
        self.elapsed = label("0:00", "value")
        self.elapsed.setMinimumWidth(52)
        self.elapsed.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        recorder.addLayout(row(self.record_meter, self.elapsed))
        self.record_note = label(
            "48 kHz mono  •  Record as long as you want. Press Pause → Play anytime to hear your progress; Stop saves locally.",
            "sub",
            True,
        )
        recorder.addWidget(self.record_note)
        self.export = button("Export Clean Dataset WAV", self._export, "export")
        recorder.addLayout(
            row(
                self.export,
                None,
                button(
                    "Open Applio Google Colab ↗",
                    lambda: QDesktopServices.openUrl(
                        QUrl(
                            "https://colab.research.google.com/github/iahispano/applio/blob/main/assets/Applio.ipynb"
                        )
                    ),
                ),
            )
        )
        self.recording = False
        self.record_progress.connect(self._record_progress)
        self.record_level.connect(self.record_meter.set_level)
        self.preview_done.connect(self._preview_done)
        self.pitch_ready.connect(self.pitch.setValue)
        self.service.percent.connect(self._progress)
        self.service.timing.connect(self._finished_timing)
        self.watch = QTimer(self, interval=750)
        self.watch.timeout.connect(self._profile_status)
        self.watch.start()
        if dashboard.interactive:
            QTimer.singleShot(0, self._startup)
        self.service.hud.connect(dashboard.voice_hud.present)
        self.service.live.connect(self._live)
        self.service.ended.connect(self._ended)
        self.service.status.connect(self._status)
        self.service.level.connect(self.meter.set_level)
        self.service.timing.connect(self.timing.setText)
        self.service.timing.connect(dashboard.latency.setText)
        self.scanned.connect(self._devices)
        self.done.connect(self._done)
        self._sync()

    def _status(self, text):
        self.status.setText(text)
        self.message.setText(text)

    def _volume(self, value):
        self.service.sidetone = value
        self.percent.setText(f"{value}%")
        self._change("sidetone", value)

    def _change(self, key, value):
        if key == "mic_device":
            if isinstance(value, DeviceSpec):
                self.cfg.mic_device = DeviceSpec(value.device_name, value.host_api_name, "input")
            else:
                self.cfg.mic_device = DeviceSpec(str(value or ""), DEFAULT_HOST_API, "input")
        elif key == "cable_device":
            if isinstance(value, DeviceSpec):
                self.cfg.cable_device = DeviceSpec(value.device_name, value.host_api_name, "output")
            else:
                self.cfg.cable_device = DeviceSpec(str(value or ""), DEFAULT_HOST_API, "output")
        else:
            setattr(self.cfg, key, value)
            if self.service.cfg:
                setattr(self.service.cfg, key, value)
            if key == "noise_gate":
                self.service.gate.noise_gate = value
            if key == "voice_mode":
                if value == "default_voices":
                    self.unload()
                elif self.cfg.preload and (self.voices.folder / "ryan.pth").exists():
                    self._work("preload")
                else:
                    self._status(
                        "No Ryan RVC .pth loaded — using default Russian voice"
                        if not (self.voices.folder / "ryan.pth").exists()
                        else "Ready to preload"
                    )
            if key in soundboard.SETTINGS and (self.cache_requested or self.service.board.slots):
                self.schedule()
        self.dashboard.save_timer.start()
        self._sync()

    def scan(self, _checked: bool = False):
        if not self.refresh.isEnabled():
            return
        self.refresh.setEnabled(False)

        def work():
            try:
                snapshot, _ = self.dashboard.audio_manager.refresh(reason="manual")
                self.scanned.emit(list(snapshot.mics), list(snapshot.cables), snapshot.sd_error)
            except Exception as exc:
                self.scanned.emit([], [], str(exc))

        background(work)

    def apply_snapshot(self, snapshot) -> None:
        self._devices(list(snapshot.mics), list(snapshot.cables), snapshot.sd_error)

    @staticmethod
    def _coerce_devices(items, direction: str) -> list[DeviceInfo]:
        if isinstance(items, dict):
            return [
                DeviceInfo(
                    index=int(idx),
                    name=str(title),
                    host_api_name=DEFAULT_HOST_API,
                    direction=direction,
                )
                for title, idx in items.items()
            ]
        return list(items)

    def _devices(self, mics, cables, error):
        self.refresh.setEnabled(True)
        mic_infos = self._coerce_devices(mics, "input")
        cable_infos = self._coerce_devices(cables, "output")
        self.banner.setText(
            error or ("VB-Cable ready" if cable_infos else "VB-Cable required for Discord")
        )
        self.download.setVisible(not bool(cable_infos))
        self.setup.setVisible(not bool(cable_infos))
        for box, infos, saved, direction in [
            (self.mic, mic_infos, self.cfg.mic_device, "input"),
            (self.cable, cable_infos, self.cfg.cable_device, "output"),
        ]:
            box.clear()
            for dev in infos:
                box.addItem(dev.name, dev.spec)
            if saved.device_name:
                matched = match_device(infos, saved, direction=direction)
                if matched is not None:
                    for i in range(box.count()):
                        spec = box.itemData(i)
                        if isinstance(spec, DeviceSpec) and spec.device_name == matched.name:
                            box.setCurrentIndex(i)
                            break
                else:
                    box.addItem(
                        f"{saved.device_name} (disconnected)",
                        DeviceSpec(saved.device_name, saved.host_api_name, direction),
                    )
                    box.setCurrentIndex(box.count() - 1)
            if not box.count():
                box.addItem("No device found", DeviceSpec("", DEFAULT_HOST_API, direction))

    def toggle(self):
        if self.service.enabled or self.starting:
            self.cfg.mic_enabled = False
            self.dashboard.save_timer.start()
            self.service.disable()
        elif self.busy is None:
            self.cfg.mic_enabled = True
            self.dashboard.save_timer.start()
            self.starting = True
            self._sync()
            self.service.start(self.cfg)

    def auto_start_if_enabled(self):
        if (
            self.cfg.mic_enabled
            and not self.service.enabled
            and not self.starting
            and self.busy is None
            and not self.dashboard.closing
        ):
            self.starting = True
            self._sync()
            self.service.start(self.cfg)

    def _live(self, live):
        self.starting = False
        if not live:
            self.meter.reset()
        self._sync()
        self.dashboard._sync_controls()

    def _ended(self):
        if not self.dashboard.closing and not self.service.enabled:
            if self.service.was_live:
                self._status("Virtual mic off")
            else:
                self.dashboard._navigate(4)
            if self.dashboard.interactive:
                self.dashboard.voice_hud.present(self.status.text(), False, 3000)

    def _sync(self):
        live = self.service.enabled
        free = self.busy is None
        off = not live and not self.starting
        for widget in self.settings:
            widget.setEnabled(off and free)
        self.switch.setText(
            "Disable virtual mic" if live else "Connecting…" if self.starting else "Enable virtual mic"
        )
        self.switch.setEnabled(free or live)
        self.mode.setEnabled(free)
        self._profile_status()
        self.importer.setEnabled(free)
        self.auto.setEnabled(free)
        self.local.setEnabled(free)
        self.send.setEnabled(free)
        self.record.setEnabled(free and not self._previewing)
        self.export.setEnabled(free and not self._previewing and self.dataset.exists())
        self.pause.setEnabled(self.recording)
        self.stop_record.setEnabled(self.recording)
        can_play_paused = (
            self.recording and self.paused.is_set() and self.record_buffer.sample_count > 0
        )
        can_play_saved = not self.recording and free and self.dataset.exists()
        self.preview_record.setEnabled(self._previewing or can_play_paused or can_play_saved)
        self.preview_record.setText("Stop preview" if self._previewing else "Play")
        self.preview_record.setIcon(icon("stop" if self._previewing else "play"))

    def _profile_status(self):
        info = self.voices.profile_info()
        exists = bool(info)
        model_name = info.get("model_name", "")
        index_name = info.get("index_name", "")
        self.profile.setText(self.voices.loaded or ("Ready" if exists else "No profile"))
        if exists:
            index_part = f"Index: {index_name}" if index_name else "No index"
            self.selected_profile.setText(f"Selected model: {model_name}  •  {index_part}")
            self.selected_profile.setToolTip(
                f"Active RVC model: {model_name}" + (f"\nIndex: {index_name}" if index_name else "")
            )
            mode_label = f"Ryan Profile (RVC · {Path(model_name).stem})"
        else:
            self.selected_profile.setText(
                "Selected model: None — import a .pth or .zip to use your voice"
            )
            self.selected_profile.setToolTip("")
            mode_label = "Ryan Profile (RVC)"
        idx = self.mode.findData("ryan_rvc")
        if idx >= 0 and self.mode.itemText(idx) != mode_label:
            self.mode.setItemText(idx, mode_label)
        self.preload.setText("Unload" if self.voices.loaded else "Preload")
        self.preload.setEnabled(exists and self.busy is None and self.cfg.voice_mode == "ryan_rvc")

    def _slider(self, panel, title, key, low, high, scale=1, unit=""):
        control = slider(low, high, round(getattr(self.cfg, key) * scale))
        value = label("", "value")
        value.setFixedWidth(70)

        def show(v):
            value.setText(
                "Off"
                if key == "noise_gate" and v == -65
                else f"{v / scale:.2f}{unit}"
                if scale != 1
                else f"{v}{unit}"
            )

        show(control.value())
        control.valueChanged.connect(show)
        control.valueChanged.connect(lambda v: self._change(key, v if scale == 1 else v / scale))
        field(panel, title, control, value)
        return control

    def _finished_timing(self, _):
        self.progress.hide()

    def _progress(self, value):
        self.progress.setValue(value)
        self.progress.setVisible(0 < value < 100)

    def bind_keys(self):
        keys = self.dashboard.hotkeys
        if not keys:
            return
        failed = []
        bindings = [
            (110, self.cfg.type_key, self._open_bar),
            (111, "Ctrl+Shift+C", self._copy),
            (112, "Ctrl+Shift+R", self._replay),
        ]
        bindings.extend(
            (121 + i, f"Alt+{i + 1}" if self.cfg.board_enabled else "", lambda i=i: self._play(i))
            for i in range(6)
        )
        for identifier, key, callback in bindings:
            try:
                if not keys.bind(identifier, key, callback):
                    failed.append(key)
            except ValueError:
                failed.append(key)
        self.keys_note.setText(
            "Unavailable shortcuts • " + ", ".join(failed)
            if failed
            else "Ctrl+Shift+C   Copy subtitle       Ctrl+Shift+R   Replay last three"
        )

    def _type_key(self):
        key = self.type_edit.keySequence().toString() or "F8"
        self._change("type_key", key)
        self.type_edit.setKeySequence(QKeySequence(key))
        self.bind_keys()

    def _entries(self):
        history = self.dashboard.history
        n = history.count()
        if not n:
            self.dashboard.toast.present("No subtitles yet", False, 1200)
        return [history.item(i).data(Qt.ItemDataRole.UserRole) for i in range(max(n - 3, 0), n)]

    def _copy(self):
        rows = self._entries()
        if rows:
            last = rows[-1]
            QApplication.clipboard().setText((last.english + "\n" + last.original).strip())
            self.dashboard.toast.present("Copied!", True, 1200)

    def _replay(self):
        rows = self._entries()
        if not rows:
            return
        overlay = self.dashboard.overlay
        cfg = deepcopy(self.cfg.overlay)
        cfg.max_lines = 3
        cfg.fade_seconds = 5
        overlay.clear()
        overlay.apply_config(cfg)
        overlay.show()
        for entry in rows:
            overlay.push(entry.english, entry.original)
        if not hasattr(self, "restore"):
            self.restore = QTimer(self, singleShot=True, interval=5500)
            self.restore.timeout.connect(self._restore)
        self.restore.start()

    def _restore(self):
        self.dashboard.overlay.apply_config(self.cfg.overlay)
        self.dashboard.overlay.setVisible(self.cfg.visible)

    def _alert(self, text):
        self.progress.hide()
        self.dashboard.toast.present(text[:160], False, 2300)

    def _open_bar(self):
        if self.service.gate.state == "recording":
            self._alert("Finish recording first.")
            return
        self.service.typing.set()
        self.bar.present()

    def _typed(self, text):
        if text.strip():
            try:
                self.service.typed(text.strip(), self.cfg)
            except Exception as exc:
                self.dashboard.toast.present(str(exc), False, 1800)

    def _play(self, i):
        try:
            self.service.play_slot(i, self.cfg)
        except Exception as exc:
            self.board_note.setText(str(exc))
            self.dashboard.toast.present(str(exc), False, 1600)

    def _edit(self, i, j, entry):
        pair = self.cfg.phrases[i]
        value = entry.text().strip()
        if value and value != pair[j]:
            pair[j] = value
            self.dashboard.save_timer.start()
            self.schedule()
        entry.setText(pair[j])

    def _toggle_board(self, enabled):
        self._change("board_enabled", enabled)
        self.bind_keys()
        if enabled:
            self.schedule()

    def schedule(self):
        self.cache_requested = True
        self.board_stop.set()
        self.service.board.slots.clear()
        self.debounce.start()

    def _startup(self):
        if self.dashboard.closing:
            return
        if (
            not self.cfg.mic_enabled
            and self.cfg.voice_mode == "ryan_rvc"
            and self.cfg.preload
            and (self.voices.folder / "ryan.pth").is_file()
        ):
            background(self.voices.warm, deepcopy(self.cfg), self.tasks, self.service.progress)
        self._render(restore=not self.cfg.board_enabled)

    def _render(self, force=False, restore=False):
        self.debounce.stop()
        self.board_stop.set()
        self.board_stop = stop = Event()
        cfg = deepcopy(self.cfg)
        if not restore:
            self.cache_requested = True
            self.board_note.setText("Rendering phrases…")

        def render():
            try:
                count = self.service.board.render(
                    cfg,
                    self.voices,
                    self.service.names,
                    stop,
                    self.service.progress,
                    force=force,
                    restore=restore,
                )
                msg = f"{count} / 6 ready in RAM  •  Play sends to VC"
            except Exception as exc:
                msg = str(exc)
            if not stop.is_set():
                self.board_ready.emit(msg)
                self.service.percent.emit(100)

        background(render)

    def _import(self):
        last_dir = self.voices.profile_info().get("source_dir", "")
        start_dir = last_dir if last_dir and Path(last_dir).is_dir() else ""
        path, _ = QFileDialog.getOpenFileName(
            self.dashboard, "Import trusted Applio export", start_dir, "RVC export (*.pth *.zip)"
        )
        if not path:
            return
        index = None
        if path.lower().endswith(".pth"):
            index, _ = QFileDialog.getOpenFileName(
                self.dashboard,
                "Optional index • Cancel to skip",
                str(Path(path).parent),
                "FAISS (*.index)",
            )
        self._work("import", path, index)

    def unload(self):
        self.debounce.stop()
        self.board_stop.set()
        background(self.voices.unload)

    def _preload(self):
        self._change("preload", not self.voices.loaded)
        if self.cfg.preload:
            self._work("preload")
        else:
            self.unload()

    def _stop_preview(self):
        if self._preview_stop is not None:
            self._preview_stop.set()
            self._preview_stop = None
        if self._previewing:
            self._previewing = False
            self._sync()

    def _preview_record(self):
        if self._previewing:
            self._stop_preview()
            if self.recording and self.paused.is_set():
                dur = _format_duration(self.record_buffer.sample_count / router.RATE)
                self.record_note.setText(
                    f"Paused at {dur} • Press Play to hear progress, Resume to continue, or Stop to save"
                )
            else:
                self.record_note.setText("Preview stopped.")
            return

        if self.recording and self.paused.is_set():
            audio = self.record_buffer.snapshot()
            if not len(audio):
                self.record_note.setText("Nothing recorded yet.")
                return
            dur = _format_duration(len(audio) / router.RATE)
            self.record_note.setText(f"Playing progress ({dur}) in headphones…")
            load_from_disk = False
        elif not self.recording and self.busy is None and self.dataset.exists():
            audio = None
            self.record_note.setText("Playing saved take in headphones…")
            load_from_disk = True
        else:
            return

        self._previewing = True
        stop_ev = self._preview_stop = Event()
        self._sync()

        def play():
            err = ""
            try:
                samples = read_audio(self.dataset) if load_from_disk else audio
                if samples is None or not len(samples):
                    err = "Nothing recorded yet."
                else:
                    router.monitor(samples, stop_ev, manager=self.service.manager)
            except Exception as exc:
                err = str(exc) or type(exc).__name__
            self.preview_done.emit("" if stop_ev.is_set() else err)

        background(play)

    def _preview_done(self, error):
        self._previewing = False
        self._preview_stop = None
        if error:
            self.record_note.setText(f"Preview unavailable: {error}")
        elif self.recording and self.paused.is_set():
            dur = _format_duration(self.record_buffer.sample_count / router.RATE)
            self.record_note.setText(
                f"Paused at {dur} • Press Play to hear progress, Resume to continue, or Stop to save"
            )
        elif not self.recording and self.dataset.exists():
            self.record_note.setText(
                "48 kHz mono  •  Record as long as you want. Press Pause → Play anytime to hear your progress; Stop saves locally."
            )
        self._sync()

    def _pause(self):
        if self.paused.is_set():
            self._stop_preview()
            self.paused.clear()
            self.pause.setText("Pause")
            self.record_note.setText(
                "Recording (VC muted) • Stop saves locally"
                if self.service.enabled
                else "Recording"
            )
        else:
            self.paused.set()
            self.record_meter.reset()
            self.pause.setText("Resume")
            dur = _format_duration(self.record_buffer.sample_count / router.RATE)
            self.record_note.setText(
                f"Paused at {dur} • Press Play to hear progress, Resume to continue, or Stop to save"
            )
        self._sync()

    def _stop_record(self):
        self._stop_preview()
        self.finish.set()

    def _record_progress(self, text, ticks):
        self.record_ticks = ticks
        self.elapsed.setText(_format_duration(ticks / 10.0))
        self.record_note.setText(text)
        if self.recording and self.paused.is_set():
            self._sync()

    def _export(self):
        path, _ = QFileDialog.getSaveFileName(
            self.dashboard, "Save cleaned dataset", "Ryan-clean.wav", "WAV (*.wav)"
        )
        if path:
            self._work("export", path)

    def _cancel(self):
        self._stop_preview()
        if self.busy:
            self.busy.set()
        self.service.direct.set()
        self.service.gate.cancel()
        self.dashboard.voice_hud.present("")

    def _work(self, action, path=None, index=None):
        if self.busy is not None:
            return
        self._stop_preview()
        self.busy = stop = Event()
        self.recording = action == "record"
        needs_mic = action == "record" or (action == "pitch" and not self.dataset.exists())
        muted_vc = bool(needs_mic and self.service.enabled)
        if muted_vc:
            self.service.gate.set_muted(True)
        if self.recording:
            self.finish.clear()
            self.paused.clear()
            self.record_buffer.clear()
            self.record_ticks = 0
            self.record_meter.reset()
            self.pause.setText("Pause")
            self._record_progress(
                "Starting microphone (VC muted during take)…"
                if muted_vc
                else "Starting microphone…",
                0,
            )
        cfg = deepcopy(self.cfg)
        phrase = self.phrase.text()
        self._sync()
        self.dashboard._sync_controls()
        progress = self.service.progress

        def work():
            try:
                if action == "record":
                    def report_record(text, ticks):
                        if muted_vc and text == "Recording":
                            text = "Recording (VC muted) • Stop saves locally"
                        self.record_progress.emit(text, ticks)

                    data = router.record(
                        cfg.mic_device,
                        report_record,
                        stop,
                        seconds=None,
                        paused=self.paused,
                        finish=self.finish,
                        manager=self.service.manager,
                        buffer=self.record_buffer,
                        on_level=self.record_level.emit,
                    )
                    dataset.save(self.dataset, data)
                    dur = _format_duration(len(data) / router.RATE)
                    message = f"Saved {dur} ({len(data) / router.RATE:.1f}s) • Press Play to review or Export WAV"
                elif action == "export":
                    dataset.save(Path(path), dataset.clean(read_audio(self.dataset)))
                    message = f"Exported to {path}"
                elif action == "import":
                    meta = self.voices.import_profile(path, index, progress, stop)
                    name = (meta or {}).get("model_name") or Path(path).name
                    message = f"Imported {name}"
                elif action == "preload":
                    message = self.voices.preload(progress, stop)
                elif action == "pitch":
                    if self.dataset.exists():
                        reference = read_audio(self.dataset)
                    else:
                        progress("Speak normally for five seconds", 0)
                        reference = router.record(
                            cfg.mic_device,
                            lambda _, i: progress("Speak normally", 2 * i),
                            stop,
                            manager=self.service.manager,
                        )
                    sample = self.voices.base_voice(
                        "Привет! Как у тебя дела? Подожди секунду.", cfg, progress, stop
                    )
                    shift = profiles.pitch_shift(
                        profiles.median_pitch(reference), profiles.median_pitch(sample)
                    )
                    self.pitch_ready.emit(shift)
                    message = f"Pitch matched • {shift:+d} semitones"
                else:
                    audio, ru, _ = self.service.translate(cfg, stop, None, phrase)
                    router.monitor(audio, stop, manager=self.service.manager)
                    from ryantranslator.voice_mic.language import phonetic

                    message = f"{self.voices.hint or self.voices.backend} • {ru} ({phonetic(ru)})"
            except Exception as exc:
                message = str(exc) or type(exc).__name__
            finally:
                if muted_vc and self.service.enabled and not self.service.reconnecting:
                    self.service.gate.set_muted(False)
            self.done.emit("Cancelled" if stop.is_set() else message)

        background(work)

    def _done(self, message):
        self.busy = None
        self.progress.hide()
        self.record_meter.reset()
        if self.recording or message.startswith("Exported"):
            self.record_note.setText(message)
        self.recording = False
        if message.startswith("Imported"):
            self.mode.setCurrentIndex(self.mode.findData("ryan_rvc"))
            self._change("voice_mode", "ryan_rvc")
            self.schedule()
        self._status(message)
        self._sync()
        self.dashboard._sync_controls()

    def close(self):
        self.tasks.set()
        self.board_stop.set()
        self.debounce.stop()
        self.bar.hide()
        if hasattr(self, "restore"):
            self.restore.stop()
        self._cancel()
        self.service.close()
