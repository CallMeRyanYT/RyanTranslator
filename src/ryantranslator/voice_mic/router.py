"""Bounded PTT audio state machine. The PortAudio callback only moves PCM."""

from threading import Event, Lock

import numpy as np

RATE = 48000
LIMIT = RATE * 28


def is_cable(name):
    name = name.casefold()
    return name.startswith("cable input") and ("vb-audio" in name or "vb audio" in name)


def devices():
    import sounddevice as sd

    host = next((h for h in sd.query_hostapis() if h["name"] == "Windows WASAPI"), None)
    if not host:
        raise OSError("Windows WASAPI is unavailable.")
    entries = sd.query_devices()
    mics = {}
    cables = {}
    for i in host["devices"]:
        d = entries[i]
        name = d["name"]
        if d["max_input_channels"] and not name.casefold().startswith("cable output"):
            mics[name] = i
        if d["max_output_channels"] and is_cable(name):
            cables[name] = i
    first = host["default_input_device"]
    mics = dict(sorted(mics.items(), key=lambda item: item[1] != first))
    output = host["default_output_device"]
    if output < 0 or "cable" in entries[output]["name"].casefold():
        output = None
    return mics, cables, output


def choose(inputs, name, label):
    if name and name not in inputs:
        raise ValueError(f"{label} disconnected. Select a device in Voice Studio.")
    if not inputs:
        raise ValueError(f"No {label} available. Check Voice Studio.")
    return inputs[name] if name else next(iter(inputs.values()))


class Gate:
    """Each request owns a cancellation token. Old jobs cannot revive a cancelled utterance."""

    def __init__(self, mute_processing=True):
        self.mute_processing = mute_processing
        self.state = "idle"
        self.recorded = np.empty(LIMIT, dtype=np.float32)
        self.token = Event()
        self.size = self.pos = 0
        self.lock = Lock()
        self.voice = None
        self.level = 0.0

    def hold(self):
        with self.lock:
            if self.state != "idle":
                return None
            self.token = Event()
            self.size = 0
            self.state = "recording"
            return self.token

    def release(self):
        with self.lock:
            if self.state != "recording":
                return None
            self.state = "processing"
            return self.token, self.recorded[: self.size].copy()

    def begin_test(self):
        with self.lock:
            if self.state != "idle":
                raise RuntimeError("Finish the current utterance first.")
            self.token = Event()
            self.state = "processing"
            return self.token

    def speak(self, token, voice):
        with self.lock:
            if self.state != "processing" or token is not self.token or token.is_set() or not len(voice):
                return False
            self.voice = voice
            self.pos = 0
            self.state = "speaking"
            return True

    def cancel(self, token=None):
        with self.lock:
            if token is not None and token is not self.token:
                return
            self.token.set()
            self.size = 0
            self.state = "idle"
            self.voice = None

    def callback(self, indata, outdata, frames, timing, status):
        outdata.fill(0)
        mic = indata[:, 0]
        self.level = float(np.max(np.abs(mic)))
        with self.lock:
            if self.state == "idle" or (self.state == "processing" and not self.mute_processing):
                outdata[:] = mic[:, None]
            elif self.state == "recording":
                n = min(frames, LIMIT - self.size)
                self.recorded[self.size : self.size + n] = mic[:n]
                self.size += n
            elif self.state == "speaking":
                data = self.voice[self.pos : self.pos + frames]
                outdata[: len(data)] = data[:, None]
                self.pos += len(data)
                if self.pos >= len(self.voice):
                    self.state = "idle"
                    self.voice = None


def stream(gate, cfg):
    import sounddevice as sd

    mics, cables, _ = devices()
    mic = choose(mics, cfg.mic_name, "microphone")
    cable = choose(cables, cfg.cable_name, "VB-Cable")
    output = sd.query_devices(cable)
    if not is_cable(output["name"]):
        raise ValueError("Select CABLE Input in Voice Studio.")
    return sd.Stream(
        samplerate=RATE,
        blocksize=480,
        latency="low",
        device=(mic, cable),
        dtype="float32",
        channels=(1, min(2, output["max_output_channels"])),
        callback=gate.callback,
        extra_settings=sd.WasapiSettings(auto_convert=True),
    )


def monitor(audio, token, volume=1):
    """Never point the local monitor or the start cue at the virtual cable."""
    import sounddevice as sd

    _, _, output = devices()
    if output is None:
        raise ValueError("Set the Windows default playback device to your headphones.")
    with sd.OutputStream(
        device=output,
        channels=1,
        dtype="float32",
        samplerate=RATE,
        latency="low",
        extra_settings=sd.WasapiSettings(auto_convert=True),
    ) as sink:
        for offset in range(0, len(audio), 480):
            if token.is_set():
                sink.abort()
                return
            sink.write(audio[offset : offset + 480] * volume)


def record(mic_name, progress, stop):
    import sounddevice as sd

    from ryantranslator.ai.models import check_cancelled

    mic = choose(devices()[0], mic_name, "microphone")
    audio = np.empty(10 * RATE, dtype=np.float32)
    with sd.InputStream(
        device=mic,
        channels=1,
        dtype="float32",
        samplerate=RATE,
        extra_settings=sd.WasapiSettings(auto_convert=True),
    ) as source:
        for i in range(100):
            check_cancelled(stop)
            if i % 10 == 0:
                progress(f"Recording • {10 - i // 10} s left", i)
            audio[i * 4800 : i * 4800 + 4800] = source.read(4800)[0][:, 0]
    return audio
