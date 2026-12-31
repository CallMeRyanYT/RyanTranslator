"""Use the dashboard's native event queue. No keyboard hook or polling thread."""

import ctypes
import sys
from ctypes import wintypes

from PySide6.QtCore import QAbstractNativeEventFilter

KEYS = ("T", "L", "P")
MASTER = 101
HOLD = {
    "Right Alt": 0xA5,
    "Left Alt": 0xA4,
    "Right Ctrl": 0xA3,
    "Left Ctrl": 0xA2,
    "Right Shift": 0xA1,
    "Left Shift": 0xA0,
    "Mouse 4": 5,
    "Mouse 5": 6,
    "Middle mouse": 4,
    "Space": 32,
    "Caps Lock": 20,
    "Insert": 45,
    "Home": 36,
    "End": 35,
    "Page Up": 33,
    "Page Down": 34,
    "Tab": 9,
    "Backspace": 8,
    "Pause": 19,
    "Scroll Lock": 145,
    **{f"F{i}": 111 + i for i in range(1, 25)},
    **{c: ord(c) for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"},
}


def shortcut(text):
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QKeySequence

    sequence = QKeySequence.fromString(text)
    if sequence.count() != 1:
        raise ValueError("Select a single key combination")
    combination = sequence[0]
    mods = combination.keyboardModifiers()
    key = int(combination.key())
    flags = sum(
        bit
        for bit, flag in [
            (1, Qt.KeyboardModifier.AltModifier),
            (2, Qt.KeyboardModifier.ControlModifier),
            (4, Qt.KeyboardModifier.ShiftModifier),
            (8, Qt.KeyboardModifier.MetaModifier),
        ]
        if mods & flag
    )
    if int(Qt.Key.Key_F1) <= key <= int(Qt.Key.Key_F24):
        vk = 112 + key - int(Qt.Key.Key_F1)
    elif key in range(48, 58) or key in range(65, 91):
        vk = key
    else:
        name = QKeySequence(key).toString()
        vk = HOLD.get(
            name,
            {
                "Ins": 45,
                "Del": 46,
                "PgUp": 33,
                "PgDown": 34,
                "Left": 37,
                "Right": 39,
                "Up": 38,
                "Down": 40,
                "Return": 13,
                "Enter": 13,
                "Esc": 27,
                "CapsLock": 20,
            }.get(name),
        )
        if not vk and len(name) == 1 and sys.platform == "win32":
            code = ctypes.windll.user32.VkKeyScanW(ord(name))
            if code != -1:
                vk = code & 255
        if not vk:
            raise ValueError("Use a letter, number, function or navigation key.")
    return flags | 0x4000, vk


class Hotkeys(QAbstractNativeEventFilter):
    def __init__(self, app, window, callbacks):
        super().__init__()
        self.bound = {}
        self.app = app
        self.hwnd = int(window.winId())
        if sys.platform != "win32":
            return
        self.api = ctypes.WinDLL("user32", use_last_error=True)
        self.api.RegisterHotKey.argtypes = [wintypes.HWND, ctypes.c_int, wintypes.UINT, wintypes.UINT]
        self.api.UnregisterHotKey.argtypes = [wintypes.HWND, ctypes.c_int]
        self.api.RegisterHotKey.restype = self.api.UnregisterHotKey.restype = wintypes.BOOL
        for key, callback in zip(KEYS, callbacks, strict=True):
            # MOD_CONTROL | MOD_SHIFT | MOD_NOREPEAT
            if self.api.RegisterHotKey(self.hwnd, ord(key), 0x4006, ord(key)):
                self.bound[ord(key)] = callback
        app.installNativeEventFilter(self)

    def set_master(self, key, callback):
        return self.bind(MASTER, key, callback)

    def bind(self, identifier, key, callback):
        if sys.platform != "win32":
            return False
        params = shortcut(key) if key else None
        if identifier in self.bound:
            self.api.UnregisterHotKey(self.hwnd, identifier)
            del self.bound[identifier]
        if not key:
            return True
        if self.api.RegisterHotKey(self.hwnd, identifier, *params):
            self.bound[identifier] = callback
            return True
        return False

    def nativeEventFilter(self, event_type, message):
        if event_type == b"windows_generic_MSG":
            msg = wintypes.MSG.from_address(int(message))
            if msg.message == 0x0312 and msg.hWnd == self.hwnd and msg.wParam in self.bound:
                self.bound[msg.wParam]()
                return True, 0
        return False, 0

    def close(self):
        self.app.removeNativeEventFilter(self)
        for key in self.bound:
            self.api.UnregisterHotKey(self.hwnd, key)
        self.bound.clear()
