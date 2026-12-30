"""Voice setup, explicit recording and local-by-default test playback."""

from copy import deepcopy
from threading import Event

from PySide6.QtCore import QObject, Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QCheckBox, QFileDialog, QLineEdit, QSlider

from ryantranslator.audio.devices import DEFAULT_HOST_API, DeviceInfo, DeviceSpec, match_device
from ryantranslator.core.hotkeys import HOLD
from ryantranslator.voice_mic import router
from ryantranslator.voice_mic.service import VoiceService, background
from ryantranslator.voice_mic.tts import read_audio, save_sample

from .preferences import combo, field
from .widgets import LevelMeter, button, card, label, page, row


class Studio(QObject):
    scanned = Signal(object, object, str)
    done = Signal(str)

    def __init__(self, stack, dashboard):
        super().__init__(dashboard)
        self.dashboard = dashboard
        self.cfg = dashboard.cfg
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
        self.voice = combo(
            [
                ("Dmitry  ·  Fast Russian Neural (~200ms · 0 VRAM)", "dmitry"),
                ("Svetlana  ·  Fast Russian Neural (~200ms · 0 VRAM)", "svetlana"),
                ("Silero  ·  Aidar (Instant Offline CPU · ~80ms)", "silero"),
                ("Cloned Voice  ·  Qwen3-TTS (Slower)", "clone"),
            ]
        )
        self.key.setCurrentIndex(max(0, self.key.findData(self.cfg.ptt_key)))
        self.voice.setCurrentIndex(max(0, self.voice.findData(self.cfg.voice)))
        for widget, title, key in [
            (self.mic, "Real microphone", "mic_device"),
            (self.cable, "Virtual output", "cable_device"),
            (self.key, "Hold to translate", "ptt_key"),
            (self.voice, "Russian voice", "voice"),
        ]:
            field(controls, title, widget)
            widget.activated.connect(
                lambda _, widget=widget, key=key: self._change(key, widget.currentData())
            )
        self.meter = LevelMeter()
        self.meter.setAccessibleName("Microphone level")
        field(controls, "Mic level", self.meter)
        volume = QSlider(Qt.Orientation.Horizontal)
        volume.setRange(0, 70)
        volume.setValue(self.cfg.sidetone)
        self.percent = label(f"{self.cfg.sidetone}%", "value")
        self.percent.setFixedWidth(42)
        volume.valueChanged.connect(self._volume)
        field(controls, "Local sidetone", volume, self.percent)
        speed = QSlider(Qt.Orientation.Horizontal)
        speed.setRange(-20, 40)
        speed.setValue(self.cfg.voice_speed)
        self.speed_label = label(f"{self.cfg.voice_speed:+d}%", "value")
        self.speed_label.setFixedWidth(48)
        speed.valueChanged.connect(self._speed)
        field(controls, "Voice speed", speed, self.speed_label)
        self.timing = label("STT: — | TR: — | TTS: — | Total: —", "sub")
        field(controls, "Voice latency", self.timing)
        toggles = []
        for key, title in (
            ("normalize_voice", "Match volume"),
            ("mute_processing", "Mute while translating"),
            ("offload_tts", "Offload idle voice model"),
        ):
            control = QCheckBox(title)
            control.setChecked(getattr(self.cfg, key))
            control.toggled.connect(lambda value, key=key: self._change(key, value))
            toggles.append(control)
        controls.addLayout(row(*toggles, None))
        self.settings = [self.mic, self.cable, self.key, self.voice, *toggles]
        controls.addWidget(
            label(
                "Hold the key to mute the cable and record English. Release to speak Russian. Esc cancels. "
                "Edge voices send Russian text to Microsoft. Use headphones for cues and monitoring.",
                "sub",
                True,
            )
        )

        profile = card(layout)
        self.profile = label("", "chip")
        profile.addLayout(row(label("My voice", "title"), None, self.profile))
        profile.addWidget(
            label(
                "Record your own voice in a quiet room or import a 5–15 s WAV. Read this script at a natural pace, "
                "or replace it with the exact words you recorded in English or Russian.",
                "sub",
                True,
            )
        )
        self.script = QLineEdit(
            "Hey, can you hear me? I’m playing with friends tonight. Give me a second, I’ll meet you by the bridge."
        )
        self.script.setPlaceholderText("Enter the exact English or Russian words in the sample")
        self.script.setAccessibleName("Words in the reference sample")
        self.script.setMaxLength(500)
        profile.addWidget(self.script)
        self.record = button("Record my voice (10 s)", lambda: self._work("record"), "mic")
        self.load = button("Import WAV", self._import)
        self.play = button("Play sample", lambda: self._work("play"), "play")
        self.build = button("Build voice profile", lambda: self._work("build"), "chip")
        profile.addLayout(row(self.record, self.load, self.play, None, self.build))
        self.consent = label(
            "Sample and voice prompt stay in AppData. The first local setup downloads PyTorch and speech models.",
            "sub",
            True,
        )
        profile.addWidget(self.consent)

        tester = card(layout)
        self.route = QCheckBox("Send test to VC")
        tester.addLayout(row(label("Live tester", "title"), None, self.route))
        self.text = QLineEdit()
        self.text.setMaxLength(280)
        self.text.setPlaceholderText("Type an English sentence to hear it in Russian…")
        self.test = button("Test Russian in my voice", lambda: self._work("test"), "play", "primary")
        tester.addLayout(row(self.text, self.test))
        self.message = label("Tests play in your headphones by default.", "sub", True)
        self.cancel = button("Cancel", self._cancel)
        tester.addLayout(row(self.message, None, self.cancel))
        layout.addStretch()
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

    def _speed(self, value):
        self.speed_label.setText(f"{value:+d}%")
        self._change("voice_speed", value)

    def _change(self, key, value):
        if key == "mic_device":
            if isinstance(value, DeviceSpec):
                self.cfg.mic_device = DeviceSpec(value.device_name, value.host_api_name, "input")
            else:
                self.cfg.mic_device = DeviceSpec(str(value or ""), DEFAULT_HOST_API, "input")
        elif key == "cable_device":
            if isinstance(value, DeviceSpec):
                self.cfg.cable_device = DeviceSpec(
                    value.device_name, value.host_api_name, "output"
                )
            else:
                self.cfg.cable_device = DeviceSpec(str(value or ""), DEFAULT_HOST_API, "output")
        else:
            setattr(self.cfg, key, value)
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
            self.route.setChecked(False)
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
        self.profile.setText("Profile ready" if self.voices.profile.exists() else "No profile")
        self.route.setEnabled(live)
        self.record.setEnabled(free and off)
        self.load.setEnabled(free and off)
        self.script.setEnabled(free)
        self.play.setEnabled(free and self.voices.sample.exists())
        self.build.setEnabled(free and off and self.voices.sample.exists())
        self.test.setEnabled(free)
        self.test.setText(
            "Test Russian in my voice" if self.cfg.voice == "clone" else "Test Russian voice"
        )
        self.cancel.setVisible(not free or live)

    def _cancel(self):
        if self.busy:
            self.busy.set()
        self.service.gate.cancel()
        self.dashboard.voice_hud.present("")

    def _import(self):
        path, _ = QFileDialog.getOpenFileName(
            self.dashboard, "Import your recording", "", "WAV recording (*.wav)"
        )
        if path:
            self._work("import", path)

    def _work(self, action, path=None):
        if self.busy is not None:
            return
        text = self.text.text().strip()
        script = self.script.text().strip()
        if action == "test":
            if not text:
                self.text.setFocus()
                return
            if self.route.isChecked():
                try:
                    self.service.send_test(text)
                except Exception as exc:
                    self._status(str(exc))
                return
        stop = self.busy = Event()
        cfg = deepcopy(self.cfg)
        self._sync()
        self.dashboard._sync_controls()
        self._status("Preparing…")

        def work():
            try:
                message = "Done"
                if action in ("record", "import"):
                    audio = (
                        router.record(
                            cfg.mic_device,
                            self.service.progress,
                            stop,
                            manager=self.dashboard.audio_manager,
                        )
                        if action == "record"
                        else read_audio(path)
                    )
                    if not stop.is_set():
                        save_sample(self.voices.sample, audio, 48000)
                    message = (
                        "Imported. Enter the exact words in the recording, then build the profile."
                        if action == "import"
                        else "Sample saved. Check the script before building the profile."
                    )
                elif action == "play":
                    router.monitor(read_audio(self.voices.sample), stop)
                elif action == "build":
                    self.voices.build(script, cfg.offload_tts, self.service.progress, stop)
                    message = f"Profile built with {self.voices.backend}."
                elif action == "test":
                    audio, ru, _ = self.service.translate(cfg, stop, None, text)
                    message = f"{self.voices.backend}  ·  {ru}"
                    self.service.status.emit(message)
                    router.monitor(audio, stop)
            except Exception as exc:
                message = str(exc) or type(exc).__name__
            self.done.emit("Cancelled" if stop.is_set() else message)

        background(work)

    def _done(self, message):
        self.busy = None
        if message.startswith("Imported"):
            self.script.clear()
        self._status(message)
        self._sync()
        self.dashboard._sync_controls()

    def close(self):
        self._cancel()
        self.service.close()
