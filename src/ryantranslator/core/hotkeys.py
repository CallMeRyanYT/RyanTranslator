"""Use the dashboard's native event queue. No keyboard hook or polling thread."""

import ctypes
import sys
from ctypes import wintypes

from PySide6.QtCore import QAbstractNativeEventFilter

KEYS = ("T", "L", "P")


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
