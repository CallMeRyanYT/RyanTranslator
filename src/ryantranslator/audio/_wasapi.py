"""Small Windows Core Audio binding. All COM interfaces belong to the capture thread."""

import ctypes as ct
import logging
import sys
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from ctypes import POINTER, WINFUNCTYPE, byref
from ctypes.wintypes import BOOL, DWORD, FLOAT, HANDLE, LPCWSTR, ULONG, WORD
from uuid import UUID

import numpy as np

_PTR = ct.c_void_p
_HR = ct.c_long
_IID_CLIENT = UUID("1cb9ad4c-dbfa-4c32-b178-c2f568a703b2").bytes_le
_IID_CLIENT2 = UUID("726778cd-f60a-4eda-82de-e47610cd78aa").bytes_le
_IID_CAPTURE = UUID("c8adbd64-e71e-48a0-a4de-185c395cd317").bytes_le
_IID_RENDER = UUID("f294acfc-3146-4483-a7bf-addca7c260e2").bytes_le
_CLSID_ENUMERATOR = UUID("bcde0395-e52f-467c-8e3d-c4579291692e").bytes_le
_IID_ENUMERATOR = UUID("a95664d2-9614-4f35-a746-de8db63617e6").bytes_le
_IID_METER = UUID("c02216f6-8c67-4b5b-9d00-d008e73e0064").bytes_le
_IID_SESSION_MGR2 = UUID("77aa99a0-1bd6-484f-8bc7-2c654c9a9b6f").bytes_le
_IID_SESSION_CTRL2 = UUID("bfb7ff88-7239-4fc9-8fa2-07c950be9c6d").bytes_le
_KSDATAFORMAT_SUBTYPE_IEEE_FLOAT = (ct.c_byte * 16)(
    *UUID("00000003-0000-0010-8000-00aa00389b71").bytes_le
)

# Windows Core Audio stream categories that are excluded from VAD\Process_Loopback
# (used by Discord Screen Share, OBS Application Audio Capture, etc.) so virtual mic
# passthrough and local sidetone never echo/double on screen share.
AUDIO_CATEGORY_COMMUNICATIONS = 3
AUDIO_CATEGORY_GAME_CHAT = 8
_AUDCLNT_STREAMFLAGS_EVENTCALLBACK = 0x00040000
_AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY = 0x08000000
_AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM = 0x80000000
_AUDCLNT_BUFFERFLAGS_SILENT = 0x2
_HANDLER_IIDS = {
    UUID("00000000-0000-0000-c000-000000000046").bytes_le,  # IUnknown
    UUID("94ea2b94-e9cc-49e0-c0ff-ee64ca8f5b90").bytes_le,  # IAgileObject
    UUID("41d949ab-9862-444a-80f6-c261334da5eb").bytes_le,
}
_NOTIFY_IIDS = {
    UUID("00000000-0000-0000-c000-000000000046").bytes_le,  # IUnknown
    UUID("94ea2b94-e9cc-49e0-c0ff-ee64ca8f5b90").bytes_le,  # IAgileObject
    UUID("7991eec9-7e89-4d85-8390-6c703cec60c0").bytes_le,  # IMMNotificationClient
}


class _ActivationParams(ct.Structure):
    # AUDIOCLIENT_ACTIVATION_PARAMS with AUDIOCLIENT_PROCESS_LOOPBACK_PARAMS
    _fields_ = [("type", DWORD), ("pid", DWORD), ("mode", DWORD)]


class _BlobVariant(ct.Structure):
    _fields_ = [("vt", WORD), ("reserved", WORD * 3), ("size", DWORD), ("data", _PTR)]


class _WaveFormat(ct.Structure):
    _pack_ = 1
    _fields_ = [
        ("format", WORD),
        ("channels", WORD),
        ("rate", DWORD),
        ("bytes_per_second", DWORD),
        ("align", WORD),
        ("bits", WORD),
        ("extra", WORD),
    ]


class _WaveFormatExtensible(ct.Structure):
    _pack_ = 1
    _fields_ = [
        ("format", WORD),
        ("channels", WORD),
        ("rate", DWORD),
        ("bytes_per_second", DWORD),
        ("align", WORD),
        ("bits", WORD),
        ("extra", WORD),
        ("valid_bits", WORD),
        ("channel_mask", DWORD),
        ("subformat", ct.c_byte * 16),
    ]


class _AudioClientProperties(ct.Structure):
    _fields_ = [
        ("cbSize", DWORD),
        ("bIsOffload", BOOL),
        ("eCategory", DWORD),
        ("Options", DWORD),
    ]


_ole = ct.WinDLL("ole32")
_ole.CoInitializeEx.argtypes = [_PTR, DWORD]
_ole.CoInitializeEx.restype = _HR
_ole.CoUninitialize.argtypes = []
_ole.CoUninitialize.restype = None
_ole.CoCreateInstance.argtypes = [_PTR, _PTR, DWORD, _PTR, POINTER(_PTR)]
_ole.CoCreateInstance.restype = _HR
_ole.CoTaskMemFree.argtypes = [_PTR]
_ole.CoTaskMemFree.restype = None
_ole.PropVariantClear.argtypes = [_PTR]
_ole.PropVariantClear.restype = _HR
_activate = ct.WinDLL("mmdevapi").ActivateAudioInterfaceAsync
_activate.argtypes = [LPCWSTR, _PTR, POINTER(_BlobVariant), _PTR, POINTER(_PTR)]
_activate.restype = _HR
_kernel = ct.WinDLL("kernel32", use_last_error=True)
_kernel.CreateEventW.argtypes = [_PTR, BOOL, BOOL, LPCWSTR]
_kernel.CreateEventW.restype = HANDLE
_kernel.SetEvent.argtypes = [HANDLE]
_kernel.SetEvent.restype = BOOL
_kernel.WaitForSingleObject.argtypes = [HANDLE, DWORD]
_kernel.WaitForSingleObject.restype = DWORD
_kernel.CloseHandle.argtypes = [HANDLE]
_kernel.CloseHandle.restype = BOOL


def _check(hr: int) -> None:
    if hr < 0:
        raise OSError(f"WASAPI error 0x{hr & 0xFFFFFFFF:08X}")


def _method(obj, index, *types):
    table = ct.cast(obj, POINTER(POINTER(_PTR))).contents
    return WINFUNCTYPE(_HR, _PTR, *types)(table[index])


def _release(obj):
    if obj:
        _method(obj, 2)(obj)


@contextmanager
def _apartment():
    hr = _ole.CoInitializeEx(None, 0)  # COINIT_MULTITHREADED
    if hr != -2147417850:  # RPC_E_CHANGED_MODE: PortAudio already initialized STA
        _check(hr)
    try:
        yield
    finally:
        if hr >= 0:
            _ole.CoUninitialize()


# Windows retains the callback even after a cancellation or timeout. Keep its
# Python storage alive through the last COM Release, including late callbacks.
class _Completion(ct.Structure):
    _fields_ = [("vtable", _PTR)]

    def __init__(self):
        super().__init__(ct.addressof(_CALLBACKS))
        self.ready = threading.Event()
        self.references = 1
        _handlers[ct.addressof(self)] = self


_handlers: dict[int, _Completion] = {}
_lock = threading.Lock()


@WINFUNCTYPE(ULONG, _PTR)
def _add_ref(this):
    with _lock:
        _handlers[this].references += 1
        return _handlers[this].references


@WINFUNCTYPE(ULONG, _PTR)
def _drop_ref(this):
    with _lock:
        handler = _handlers[this]
        handler.references -= 1
        if handler.references == 0:
            del _handlers[this]
        return handler.references


@WINFUNCTYPE(_HR, _PTR, _PTR, POINTER(_PTR))
def _query(this, iid, out):
    if ct.string_at(iid, 16) not in _HANDLER_IIDS:
        out[0] = None
        return -2147467262  # E_NOINTERFACE
    _add_ref(this)
    out[0] = this
    return 0


@WINFUNCTYPE(_HR, _PTR, _PTR)
def _completed(this, operation):
    _handlers[this].ready.set()
    return 0


_CALLBACKS = (_PTR * 4)(*(ct.cast(fn, _PTR) for fn in (_query, _add_ref, _drop_ref, _completed)))


def _activate_client(pid: int, stop: threading.Event) -> _PTR:
    params = _ActivationParams(1, pid, 0)  # Process loopback, include target process tree
    blob = _BlobVariant(vt=65, size=ct.sizeof(params), data=ct.addressof(params))
    operation = _PTR()
    handler = _Completion()
    try:
        _check(
            _activate(
                r"VAD\Process_Loopback", _IID_CLIENT, byref(blob), byref(handler), byref(operation)
            )
        )
        deadline = time.monotonic() + 3
        while not handler.ready.wait(0.05):
            if stop.is_set() or time.monotonic() > deadline:
                raise TimeoutError("Process loopback activation interrupted")
        hr, client = _HR(), _PTR()
        result = _method(operation, 3, POINTER(_HR), POINTER(_PTR))
        _check(result(operation, byref(hr), byref(client)))
        _check(hr.value)
        if not client:
            raise OSError("Missing process audio client")
        return client
    finally:
        _release(operation)
        _drop_ref(ct.addressof(handler))


def process_pcm(pid: int, stop: threading.Event) -> Iterator[bytes]:
    """Yield stereo 48 kHz PCM packets or an empty heartbeat on a silent device."""
    with _apartment(), ExitStack() as cleanup:
        event = _kernel.CreateEventW(None, False, False, None)
        if not event:
            raise ct.WinError(ct.get_last_error())
        cleanup.callback(_kernel.CloseHandle, event)
        client = _activate_client(pid, stop)
        cleanup.callback(_release, client)
        fmt = _WaveFormat(1, 2, 48000, 192000, 4, 16, 0)
        init = _method(client, 3, DWORD, DWORD, ct.c_int64, ct.c_int64, _PTR, _PTR)
        # Shared-mode LOOPBACK | EVENTCALLBACK | AUTOCONVERTPCM
        _check(init(client, 0, 0x80060000, 0, 0, byref(fmt), None))
        capture = _PTR()
        get_service = _method(client, 14, _PTR, POINTER(_PTR))
        _check(get_service(client, _IID_CAPTURE, byref(capture)))
        cleanup.callback(_release, capture)
        _check(_method(client, 13, HANDLE)(client, event))  # SetEventHandle
        _check(_method(client, 10)(client))  # Start
        cleanup.callback(_method(client, 11), client)  # Stop before releasing handles

        next_size = _method(capture, 5, POINTER(DWORD))
        get_buffer = _method(capture, 3, POINTER(_PTR), POINTER(DWORD), POINTER(DWORD), _PTR, _PTR)
        release_buffer = _method(capture, 4, DWORD)
        data, flags, frames = _PTR(), DWORD(), DWORD()
        while not stop.is_set():
            if _kernel.WaitForSingleObject(event, 32) == 0xFFFFFFFF:
                raise ct.WinError(ct.get_last_error())
            _check(next_size(capture, byref(frames)))
            if frames.value == 0:
                yield b""
            while frames.value and not stop.is_set():
                _check(get_buffer(capture, byref(data), byref(frames), byref(flags), None, None))
                if not frames.value:
                    break
                try:
                    size = frames.value * fmt.align
                    # AUDCLNT_BUFFERFLAGS_SILENT permits a NULL or uninitialized buffer.
                    packet = bytes(size) if flags.value & 2 else ct.string_at(data, size)
                finally:
                    _check(release_buffer(capture, frames.value))
                yield packet
                _check(next_size(capture, byref(frames)))


def _device_id(device: _PTR) -> str:
    value = _PTR()
    try:
        _check(_method(device, 5, POINTER(_PTR))(device, byref(value)))
        return ct.wstring_at(value)
    finally:
        _ole.CoTaskMemFree(value)
        _release(device)


def render_endpoints(default_only: bool) -> frozenset[str]:
    """Detect hot-unplug or default route changes missed by PortAudio's snapshot."""
    with _apartment(), ExitStack() as cleanup:
        devices = _PTR()
        _check(_ole.CoCreateInstance(_CLSID_ENUMERATOR, None, 1, _IID_ENUMERATOR, byref(devices)))
        cleanup.callback(_release, devices)
        device = _PTR()
        if default_only:
            default = _method(devices, 4, DWORD, DWORD, POINTER(_PTR))
            _check(default(devices, 0, 0, byref(device)))  # eRender, eConsole
            return frozenset([_device_id(device)])

        collection = _PTR()
        enum = _method(devices, 3, DWORD, DWORD, POINTER(_PTR))
        _check(enum(devices, 0, 1, byref(collection)))  # eRender, DEVICE_STATE_ACTIVE
        cleanup.callback(_release, collection)
        count = DWORD()
        _check(_method(collection, 3, POINTER(DWORD))(collection, byref(count)))
        item = _method(collection, 4, DWORD, POINTER(_PTR))
        ids = set()
        for i in range(count.value):
            _check(item(collection, i, byref(device)))
            ids.add(_device_id(device))
        return frozenset(ids)


def audio_endpoints_fingerprint() -> frozenset[tuple[str, str]]:
    """Fast Core Audio snapshot of active render/capture endpoints and console defaults."""
    if sys.platform != "win32":
        return frozenset()
    with _apartment(), ExitStack() as cleanup:
        devices = _PTR()
        _check(_ole.CoCreateInstance(_CLSID_ENUMERATOR, None, 1, _IID_ENUMERATOR, byref(devices)))
        cleanup.callback(_release, devices)
        entries: set[tuple[str, str]] = set()

        enum = _method(devices, 3, DWORD, DWORD, POINTER(_PTR))
        for flow, tag in ((0, "render"), (1, "capture")):
            collection = _PTR()
            hr = enum(devices, flow, 1, byref(collection))  # DEVICE_STATE_ACTIVE
            if hr < 0 or not collection:
                continue
            try:
                count = DWORD()
                _check(_method(collection, 3, POINTER(DWORD))(collection, byref(count)))
                item = _method(collection, 4, DWORD, POINTER(_PTR))
                for i in range(count.value):
                    dev = _PTR()
                    if item(collection, i, byref(dev)) >= 0 and dev:
                        entries.add((tag, _device_id(dev)))
            finally:
                _release(collection)

        default = _method(devices, 4, DWORD, DWORD, POINTER(_PTR))
        for flow, tag in ((0, "default_render"), (1, "default_capture")):
            dev = _PTR()
            if default(devices, flow, 0, byref(dev)) >= 0 and dev:
                entries.add((tag, _device_id(dev)))

        return frozenset(entries)


class _PropertyKey(ct.Structure):
    _fields_ = [("fmtid", ct.c_byte * 16), ("pid", DWORD)]


class _PropVariant(ct.Structure):
    _fields_ = [
        ("vt", WORD),
        ("r1", WORD),
        ("r2", WORD),
        ("r3", WORD),
        ("val", _PTR),
        ("pad", _PTR),
    ]


_PKEY_FRIENDLY_NAME = _PropertyKey(
    (ct.c_byte * 16)(*UUID("a45c254e-df1c-4efd-8020-67d146a850e0").bytes_le), 14
)


def _device_friendly_name(device: _PTR) -> str:
    store = _PTR()
    if _method(device, 4, DWORD, POINTER(_PTR))(device, 0, byref(store)) < 0 or not store:
        return ""
    pv = _PropVariant()
    try:
        hr = _method(store, 5, POINTER(_PropertyKey), POINTER(_PropVariant))(
            store, byref(_PKEY_FRIENDLY_NAME), byref(pv)
        )
        if hr >= 0 and pv.vt == 31 and pv.val:
            return ct.wstring_at(pv.val)
        return ""
    finally:
        _ole.PropVariantClear(byref(pv))
        _release(store)


def _device_peak(device: _PTR) -> float:
    meter = _PTR()
    hr = _method(device, 3, _PTR, DWORD, _PTR, POINTER(_PTR))(
        device, _IID_METER, 23, None, byref(meter)
    )
    if hr < 0 or not meter:
        return 0.0
    try:
        peak = FLOAT()
        if _method(meter, 3, POINTER(FLOAT))(meter, byref(peak)) >= 0:
            return max(0.0, float(peak.value))
        return 0.0
    finally:
        _release(meter)


def default_render_info() -> tuple[str, float]:
    """Return `(friendly_name, peak)` for the current default Windows playback device."""
    if sys.platform != "win32":
        return "", 0.0
    with _apartment(), ExitStack() as cleanup:
        devices = _PTR()
        _check(_ole.CoCreateInstance(_CLSID_ENUMERATOR, None, 1, _IID_ENUMERATOR, byref(devices)))
        cleanup.callback(_release, devices)
        device = _PTR()
        default = _method(devices, 4, DWORD, DWORD, POINTER(_PTR))
        if default(devices, 0, 0, byref(device)) < 0 or not device:
            return "", 0.0
        cleanup.callback(_release, device)
        return _device_friendly_name(device), _device_peak(device)


def render_peak(device_name: str = "") -> float:
    """Return the live Core Audio peak meter (0..1) for `device_name` or the default playback device."""
    if sys.platform != "win32":
        return 0.0
    target = device_name.strip()
    if not target:
        return default_render_info()[1]

    from .devices import normalize_device_name

    norm_target = normalize_device_name(target)
    with _apartment(), ExitStack() as cleanup:
        devices = _PTR()
        _check(_ole.CoCreateInstance(_CLSID_ENUMERATOR, None, 1, _IID_ENUMERATOR, byref(devices)))
        cleanup.callback(_release, devices)
        collection = _PTR()
        enum = _method(devices, 3, DWORD, DWORD, POINTER(_PTR))
        if enum(devices, 0, 1, byref(collection)) < 0 or not collection:
            return 0.0
        cleanup.callback(_release, collection)
        count = DWORD()
        _check(_method(collection, 3, POINTER(DWORD))(collection, byref(count)))
        item = _method(collection, 4, DWORD, POINTER(_PTR))
        for i in range(count.value):
            dev = _PTR()
            if item(collection, i, byref(dev)) < 0 or not dev:
                continue
            try:
                name = _device_friendly_name(dev)
                if name and normalize_device_name(name) == norm_target:
                    return _device_peak(dev)
            finally:
                _release(dev)
        return 0.0


def audio_session_pids() -> dict[int, int]:
    """Return `{pid: max_state}` (`1=Active`, `0=Inactive`) across active render endpoints."""
    if sys.platform != "win32":
        return {}
    result: dict[int, int] = {}
    with _apartment(), ExitStack() as cleanup:
        devices = _PTR()
        _check(_ole.CoCreateInstance(_CLSID_ENUMERATOR, None, 1, _IID_ENUMERATOR, byref(devices)))
        cleanup.callback(_release, devices)
        collection = _PTR()
        enum = _method(devices, 3, DWORD, DWORD, POINTER(_PTR))
        if enum(devices, 0, 1, byref(collection)) < 0 or not collection:
            return {}
        cleanup.callback(_release, collection)
        count = DWORD()
        _check(_method(collection, 3, POINTER(DWORD))(collection, byref(count)))
        item = _method(collection, 4, DWORD, POINTER(_PTR))
        for i in range(count.value):
            dev = _PTR()
            if item(collection, i, byref(dev)) < 0 or not dev:
                continue
            try:
                mgr = _PTR()
                if (
                    _method(dev, 3, _PTR, DWORD, _PTR, POINTER(_PTR))(
                        dev, _IID_SESSION_MGR2, 23, None, byref(mgr)
                    )
                    < 0
                    or not mgr
                ):
                    continue
                try:
                    se = _PTR()
                    if _method(mgr, 5, POINTER(_PTR))(mgr, byref(se)) < 0 or not se:
                        continue
                    try:
                        sc = DWORD()
                        if _method(se, 3, POINTER(DWORD))(se, byref(sc)) < 0:
                            continue
                        for j in range(sc.value):
                            ctrl = _PTR()
                            if _method(se, 4, DWORD, POINTER(_PTR))(se, j, byref(ctrl)) < 0 or not ctrl:
                                continue
                            try:
                                state = DWORD()
                                if _method(ctrl, 3, POINTER(DWORD))(ctrl, byref(state)) < 0:
                                    continue
                                if state.value == 2:  # AudioSessionStateExpired
                                    continue
                                ctrl2 = _PTR()
                                if (
                                    _method(ctrl, 0, _PTR, POINTER(_PTR))(
                                        ctrl, _IID_SESSION_CTRL2, byref(ctrl2)
                                    )
                                    >= 0
                                    and ctrl2
                                ):
                                    try:
                                        pid = DWORD()
                                        if _method(ctrl2, 14, POINTER(DWORD))(ctrl2, byref(pid)) >= 0:
                                            pid_val = int(pid.value)
                                            if pid_val > 4:
                                                prev = result.get(pid_val, -1)
                                                if int(state.value) > prev:
                                                    result[pid_val] = int(state.value)
                                    finally:
                                        _release(ctrl2)
                            finally:
                                _release(ctrl)
                    finally:
                        _release(se)
                finally:
                    _release(mgr)
            finally:
                _release(dev)
    return result


class _NotifyClient(ct.Structure):
    _fields_ = [("vtable", _PTR)]

    def __init__(self, callback: Callable[[str, str], None]):
        super().__init__(ct.addressof(_NOTIFY_VTABLE))
        self.callback = callback
        self.references = 1
        with _notify_lock:
            _notify_clients[ct.addressof(self)] = self


_notify_clients: dict[int, _NotifyClient] = {}
_notify_lock = threading.Lock()


@WINFUNCTYPE(ULONG, _PTR)
def _notify_add_ref(this):
    with _notify_lock:
        client = _notify_clients.get(this)
        if client is None:
            return 0
        client.references += 1
        return client.references


@WINFUNCTYPE(ULONG, _PTR)
def _notify_release(this):
    with _notify_lock:
        client = _notify_clients.get(this)
        if client is None:
            return 0
        client.references -= 1
        if client.references <= 0:
            del _notify_clients[this]
            return 0
        return client.references


@WINFUNCTYPE(_HR, _PTR, _PTR, POINTER(_PTR))
def _notify_query(this, iid, out):
    if ct.string_at(iid, 16) not in _NOTIFY_IIDS:
        out[0] = None
        return -2147467262  # E_NOINTERFACE
    _notify_add_ref(this)
    out[0] = this
    return 0


def _dispatch_notify(this: int, kind: str, device_id: str | None) -> int:
    with _notify_lock:
        client = _notify_clients.get(this)
        callback = client.callback if client is not None else None
    if callback is not None:
        try:
            callback(kind, device_id or "")
        except Exception:
            logging.warning("IMMNotificationClient callback error", exc_info=True)
    return 0


@WINFUNCTYPE(_HR, _PTR, LPCWSTR, DWORD)
def _on_device_state_changed(this, device_id, new_state):
    return _dispatch_notify(this, f"state:{new_state}", device_id)


@WINFUNCTYPE(_HR, _PTR, LPCWSTR)
def _on_device_added(this, device_id):
    return _dispatch_notify(this, "added", device_id)


@WINFUNCTYPE(_HR, _PTR, LPCWSTR)
def _on_device_removed(this, device_id):
    return _dispatch_notify(this, "removed", device_id)


@WINFUNCTYPE(_HR, _PTR, DWORD, DWORD, LPCWSTR)
def _on_default_device_changed(this, flow, role, device_id):
    # Only react to console/communications default changes (roles 0 and 2).
    if role in (0, 2):
        return _dispatch_notify(this, f"default:{flow}:{role}", device_id)
    return 0


@WINFUNCTYPE(_HR, _PTR, LPCWSTR, _PropertyKey)
def _on_property_value_changed(this, device_id, key):
    # Ignore property/volume mutations so adjusting Windows mixer sliders doesn't restart audio.
    return 0


_NOTIFY_VTABLE = (_PTR * 8)(
    *(
        ct.cast(fn, _PTR)
        for fn in (
            _notify_query,
            _notify_add_ref,
            _notify_release,
            _on_device_state_changed,
            _on_device_added,
            _on_device_removed,
            _on_default_device_changed,
            _on_property_value_changed,
        )
    )
)


class AudioNotificationWatcher:
    """Background COM MTA watcher registered via IMMDeviceEnumerator notification callbacks."""

    def __init__(self, on_event: Callable[[str, str], None]):
        self._on_event = on_event
        self._stop = threading.Event()
        self._ready = threading.Event()
        self._active = False
        self._thread: threading.Thread | None = None

    @property
    def active(self) -> bool:
        return self._active

    def start(self) -> bool:
        if sys.platform != "win32":
            return False
        if self._thread and self._thread.is_alive():
            return self._active
        self._stop.clear()
        self._ready.clear()
        self._thread = threading.Thread(
            target=self._run, name="wasapi-hotplug", daemon=True
        )
        self._thread.start()
        self._ready.wait(timeout=2.0)
        return self._active

    def _run(self) -> None:
        client = None
        enumerator = _PTR()
        registered = False
        try:
            with _apartment():
                _check(
                    _ole.CoCreateInstance(
                        _CLSID_ENUMERATOR, None, 1, _IID_ENUMERATOR, byref(enumerator)
                    )
                )
                client = _NotifyClient(self._on_event)
                register = _method(enumerator, 6, _PTR)
                _check(register(enumerator, byref(client)))
                registered = True
                self._active = True
                self._ready.set()
                self._stop.wait()
        except Exception as exc:
            logging.warning("IMMNotificationClient unavailable: %s", exc)
            self._active = False
            self._ready.set()
        finally:
            self._active = False
            if registered and enumerator and client is not None:
                try:
                    unregister = _method(enumerator, 7, _PTR)
                    unregister(enumerator, byref(client))
                except Exception:
                    logging.warning("Failed to unregister IMMNotificationClient", exc_info=True)
            _release(enumerator)
            if client is not None:
                _notify_release(ct.addressof(client))

    def close(self) -> None:
        self._stop.set()
        thread = self._thread
        if thread and thread.is_alive():
            thread.join(timeout=2.0)
        self._thread = None


class _FloatRingBuffer:
    """Bounded lock-protected PCM ring buffer preventing unbounded clock-drift latency."""

    def __init__(
        self,
        channels: int = 2,
        *,
        capacity_frames: int = 2880,
        high_water_frames: int = 2160,
        trim_target_frames: int = 960,
    ):
        self.channels = max(1, int(channels))
        self.capacity = max(480, int(capacity_frames))
        self.high_water = min(self.capacity, max(480, int(high_water_frames)))
        self.trim_target = min(self.high_water, max(240, int(trim_target_frames)))
        self._buf = np.zeros((self.capacity, self.channels), dtype=np.float32)
        self._read_pos = 0
        self._write_pos = 0
        self._count = 0
        self._lock = threading.Lock()

    @property
    def buffered_frames(self) -> int:
        with self._lock:
            return self._count

    def clear(self) -> None:
        with self._lock:
            self._read_pos = 0
            self._write_pos = 0
            self._count = 0

    def write(self, frames: np.ndarray) -> None:
        arr = np.asarray(frames, dtype=np.float32)
        if arr.ndim == 1:
            arr = np.broadcast_to(arr[:, None], (len(arr), self.channels))
        elif arr.shape[1] != self.channels:
            if arr.shape[1] == 1:
                arr = np.broadcast_to(arr, (arr.shape[0], self.channels))
            else:
                arr = arr[:, : self.channels]
        n = arr.shape[0]
        if n <= 0:
            return
        if n >= self.capacity:
            arr = arr[-self.trim_target :]
            n = arr.shape[0]
        with self._lock:
            if self._count + n > self.high_water:
                keep = max(0, self.trim_target - n)
                drop = max(0, self._count - keep)
                if drop:
                    self._read_pos = (self._read_pos + drop) % self.capacity
                    self._count -= drop
            first = min(n, self.capacity - self._write_pos)
            self._buf[self._write_pos : self._write_pos + first] = arr[:first]
            if first < n:
                self._buf[: n - first] = arr[first:]
            self._write_pos = (self._write_pos + n) % self.capacity
            self._count = min(self.capacity, self._count + n)

    def read(self, frames: int) -> tuple[np.ndarray, bool]:
        if frames <= 0:
            return np.empty((0, self.channels), dtype=np.float32), False
        out = np.zeros((frames, self.channels), dtype=np.float32)
        with self._lock:
            if self._count == 0:
                return out, False
            take = min(frames, self._count)
            first = min(take, self.capacity - self._read_pos)
            out[:first] = self._buf[self._read_pos : self._read_pos + first]
            if first < take:
                out[first:take] = self._buf[: take - first]
            self._read_pos = (self._read_pos + take) % self.capacity
            self._count -= take
        return out, True


def _find_render_device(enumerator: _PTR, device_name: str) -> _PTR:
    target = device_name.strip()
    if not target:
        dev = _PTR()
        _check(_method(enumerator, 4, DWORD, DWORD, POINTER(_PTR))(enumerator, 0, 0, byref(dev)))
        if not dev:
            raise OSError("Default Windows playback device is unavailable")
        return dev

    from .devices import extract_hardware_name, normalize_device_name

    folded_target = target.casefold()
    norm_target = normalize_device_name(target)
    core_target = extract_hardware_name(target).casefold()

    collection = _PTR()
    _check(_method(enumerator, 3, DWORD, DWORD, POINTER(_PTR))(enumerator, 0, 1, byref(collection)))
    try:
        count = DWORD()
        _check(_method(collection, 3, POINTER(DWORD))(collection, byref(count)))
        item = _method(collection, 4, DWORD, POINTER(_PTR))
        best_dev = _PTR()
        best_rank = 99
        for i in range(count.value):
            dev = _PTR()
            if item(collection, i, byref(dev)) < 0 or not dev:
                continue
            name = _device_friendly_name(dev)
            rank = 99
            if name.casefold() == folded_target:
                rank = 0
            elif norm_target and normalize_device_name(name) == norm_target:
                rank = 1
            elif core_target and extract_hardware_name(name).casefold() == core_target:
                rank = 2
            if rank < best_rank:
                _release(best_dev)
                best_dev = dev
                best_rank = rank
                if rank == 0:
                    break
            else:
                _release(dev)
        if best_dev:
            return best_dev
    finally:
        _release(collection)
    raise OSError(f"WASAPI playback device not found: {target}")


def _make_float32_format(samplerate: int, channels: int) -> _WaveFormatExtensible:
    ch = max(1, min(2, int(channels)))
    align = ch * 4
    mask = 3 if ch == 2 else 4  # SPEAKER_FRONT_LEFT|RIGHT or SPEAKER_FRONT_CENTER
    return _WaveFormatExtensible(
        0xFFFE,
        ch,
        int(samplerate),
        int(samplerate) * align,
        align,
        32,
        22,
        32,
        mask,
        _KSDATAFORMAT_SUBTYPE_IEEE_FLOAT,
    )


def _set_render_category(client: _PTR, category: int) -> int:
    """Tag an IAudioClient2 render stream so Windows Process_Loopback excludes it."""
    set_props = _method(client, 16, POINTER(_AudioClientProperties))
    candidates = [category]
    if category != AUDIO_CATEGORY_COMMUNICATIONS:
        candidates.append(AUDIO_CATEGORY_COMMUNICATIONS)
    last_hr = 0
    for cat in candidates:
        props = _AudioClientProperties(ct.sizeof(_AudioClientProperties), 0, int(cat), 0)
        hr = set_props(client, byref(props))
        if hr >= 0:
            return int(cat)
        last_hr = hr
    _check(last_hr)
    return int(category)


class WasapiRenderStream:
    """Event-driven WASAPI shared render stream tagged as GameChat/Communications.

    Windows Core Audio excludes AudioCategory_GameChat and AudioCategory_Communications
    streams from VAD\\Process_Loopback (used by Discord Screen Share & OBS app capture),
    preventing friends from hearing double voice while screen-sharing with Virtual Mic on.
    """

    def __init__(
        self,
        device_name: str,
        *,
        samplerate: int = 48000,
        channels: int = 2,
        category: int = AUDIO_CATEGORY_GAME_CHAT,
    ):
        self.device_name = device_name
        self.samplerate = int(samplerate)
        self.channels = max(1, min(2, int(channels)))
        self.requested_category = int(category)
        self.applied_category = 0
        self._ring = _FloatRingBuffer(self.channels)
        self._stop = threading.Event()
        self._ready = threading.Event()
        self._event_lock = threading.Lock()
        self._wake_event: HANDLE | None = None
        self._active = False
        self._error: Exception | None = None
        self._thread: threading.Thread | None = None

    @property
    def active(self) -> bool:
        return bool(self._active and self._thread is not None and self._thread.is_alive())

    def write(self, frames: np.ndarray) -> None:
        if self._stop.is_set():
            return
        self._ring.write(frames)

    def start(self) -> "WasapiRenderStream":
        if sys.platform != "win32":
            raise OSError("WasapiRenderStream requires Windows")
        if self._thread and self._thread.is_alive():
            return self
        self._stop.clear()
        self._ready.clear()
        self._error = None
        self._ring.clear()
        self._thread = threading.Thread(target=self._run, name="wasapi-render", daemon=True)
        self._thread.start()
        if not self._ready.wait(timeout=2.5):
            self.abort()
            raise TimeoutError("Timed out initializing WASAPI render stream")
        if self._error is not None:
            err = self._error
            self.close()
            raise err
        return self

    def _signal_wake(self) -> None:
        with self._event_lock:
            ev = self._wake_event
            if ev:
                _kernel.SetEvent(ev)

    def stop(self) -> None:
        self._stop.set()
        self._signal_wake()
        thread = self._thread
        if thread and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=1.5)
        self._active = False

    def abort(self) -> None:
        self._ring.clear()
        self.stop()

    def close(self) -> None:
        self.stop()
        self._thread = None

    def __enter__(self) -> "WasapiRenderStream":
        return self.start()

    def __exit__(self, *args) -> None:
        self.close()

    def _run(self) -> None:
        try:
            with _apartment(), ExitStack() as cleanup:
                event = _kernel.CreateEventW(None, False, False, None)
                if not event:
                    raise ct.WinError(ct.get_last_error())

                def _close_event():
                    with self._event_lock:
                        self._wake_event = None
                    _kernel.CloseHandle(event)

                with self._event_lock:
                    self._wake_event = event
                cleanup.callback(_close_event)

                enumerator = _PTR()
                _check(
                    _ole.CoCreateInstance(
                        _CLSID_ENUMERATOR, None, 1, _IID_ENUMERATOR, byref(enumerator)
                    )
                )
                cleanup.callback(_release, enumerator)

                target = _find_render_device(enumerator, self.device_name)
                cleanup.callback(_release, target)

                client = _PTR()
                _check(
                    _method(target, 3, _PTR, DWORD, _PTR, POINTER(_PTR))(
                        target, _IID_CLIENT2, 23, None, byref(client)
                    )
                )
                cleanup.callback(_release, client)

                self.applied_category = _set_render_category(client, self.requested_category)
                fmt = _make_float32_format(self.samplerate, self.channels)
                flags = (
                    _AUDCLNT_STREAMFLAGS_EVENTCALLBACK
                    | _AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM
                    | _AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY
                )
                # 20 ms shared buffer keeps latency low and matches 10 ms device period.
                _check(
                    _method(client, 3, DWORD, DWORD, ct.c_int64, ct.c_int64, _PTR, _PTR)(
                        client, 0, flags, 200_000, 0, byref(fmt), None
                    )
                )
                buf_frames = DWORD()
                _check(_method(client, 4, POINTER(DWORD))(client, byref(buf_frames)))
                render = _PTR()
                _check(
                    _method(client, 14, _PTR, POINTER(_PTR))(client, _IID_RENDER, byref(render))
                )
                cleanup.callback(_release, render)
                _check(_method(client, 13, HANDLE)(client, event))  # SetEventHandle

                get_pad = _method(client, 6, POINTER(DWORD))
                get_buf = _method(render, 3, DWORD, POINTER(_PTR))
                rel_buf = _method(render, 4, DWORD, DWORD)

                # Prime buffer with silence before starting so playback begins glitch-free.
                if buf_frames.value > 0:
                    ptr = _PTR()
                    _check(get_buf(render, buf_frames.value, byref(ptr)))
                    _check(rel_buf(render, buf_frames.value, _AUDCLNT_BUFFERFLAGS_SILENT))

                _check(_method(client, 10)(client))  # Start
                cleanup.callback(_method(client, 11), client)  # Stop before releasing

                self._active = True
                self._ready.set()

                pad = DWORD()
                ptr = _PTR()
                frame_bytes = self.channels * 4
                while not self._stop.is_set():
                    wait_res = _kernel.WaitForSingleObject(event, 50)
                    if wait_res == 0xFFFFFFFF:
                        raise ct.WinError(ct.get_last_error())
                    if self._stop.is_set():
                        break
                    _check(get_pad(client, byref(pad)))
                    avail = int(buf_frames.value) - int(pad.value)
                    if avail <= 0:
                        continue
                    _check(get_buf(render, avail, byref(ptr)))
                    chunk, has_audio = self._ring.read(avail)
                    if has_audio:
                        raw = np.ascontiguousarray(chunk, dtype="<f4")
                        ct.memmove(ptr, raw.ctypes.data, avail * frame_bytes)
                        _check(rel_buf(render, avail, 0))
                    else:
                        _check(rel_buf(render, avail, _AUDCLNT_BUFFERFLAGS_SILENT))
        except Exception as exc:
            if not self._ready.is_set():
                self._error = exc
            elif not self._stop.is_set():
                logging.warning("WASAPI render stream interrupted (%s): %s", self.device_name, exc)
        finally:
            self._active = False
            self._ready.set()


def play_render_audio(
    device_name: str,
    audio: np.ndarray,
    token: threading.Event,
    *,
    volume: float = 1.0,
    samplerate: int = 48000,
    category: int = AUDIO_CATEGORY_GAME_CHAT,
) -> None:
    """Play mono/stereo float32 audio via a screenshare-excluded WASAPI category stream."""
    if sys.platform != "win32":
        raise OSError("play_render_audio requires Windows")
    mono = np.ascontiguousarray(audio, dtype=np.float32).reshape(-1)
    if not mono.size or token.is_set():
        return
    scaled = np.ascontiguousarray(mono * np.float32(volume), dtype="<f4")
    stereo = np.ascontiguousarray(np.column_stack((scaled, scaled)), dtype="<f4")
    total_frames = stereo.shape[0]

    with _apartment(), ExitStack() as cleanup:
        event = _kernel.CreateEventW(None, False, False, None)
        if not event:
            raise ct.WinError(ct.get_last_error())
        cleanup.callback(_kernel.CloseHandle, event)

        enumerator = _PTR()
        _check(
            _ole.CoCreateInstance(_CLSID_ENUMERATOR, None, 1, _IID_ENUMERATOR, byref(enumerator))
        )
        cleanup.callback(_release, enumerator)

        target = _find_render_device(enumerator, device_name)
        cleanup.callback(_release, target)

        client = _PTR()
        _check(
            _method(target, 3, _PTR, DWORD, _PTR, POINTER(_PTR))(
                target, _IID_CLIENT2, 23, None, byref(client)
            )
        )
        cleanup.callback(_release, client)

        _set_render_category(client, category)
        fmt = _make_float32_format(samplerate, 2)
        flags = (
            _AUDCLNT_STREAMFLAGS_EVENTCALLBACK
            | _AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM
            | _AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY
        )
        _check(
            _method(client, 3, DWORD, DWORD, ct.c_int64, ct.c_int64, _PTR, _PTR)(
                client, 0, flags, 200_000, 0, byref(fmt), None
            )
        )
        buf_frames = DWORD()
        _check(_method(client, 4, POINTER(DWORD))(client, byref(buf_frames)))
        render = _PTR()
        _check(_method(client, 14, _PTR, POINTER(_PTR))(client, _IID_RENDER, byref(render)))
        cleanup.callback(_release, render)
        _check(_method(client, 13, HANDLE)(client, event))

        get_pad = _method(client, 6, POINTER(DWORD))
        get_buf = _method(render, 3, DWORD, POINTER(_PTR))
        rel_buf = _method(render, 4, DWORD, DWORD)

        _check(_method(client, 10)(client))
        cleanup.callback(_method(client, 11), client)

        pos = 0
        pad = DWORD()
        ptr = _PTR()
        drain_deadline: float | None = None
        while not token.is_set():
            _kernel.WaitForSingleObject(event, 20)
            if token.is_set():
                return
            _check(get_pad(client, byref(pad)))
            avail = int(buf_frames.value) - int(pad.value)
            if pos < total_frames:
                if avail <= 0:
                    continue
                n = min(avail, total_frames - pos)
                _check(get_buf(render, avail, byref(ptr)))
                ct.memmove(ptr, stereo[pos : pos + n].ctypes.data, n * 8)
                if n < avail and ptr.value:
                    ct.memset(ptr.value + n * 8, 0, (avail - n) * 8)
                _check(rel_buf(render, avail, 0))
                pos += n
                if pos >= total_frames:
                    drain_deadline = time.monotonic() + (int(buf_frames.value) / samplerate) + 0.08
            else:
                if int(pad.value) == 0 or (
                    drain_deadline is not None and time.monotonic() >= drain_deadline
                ):
                    return
