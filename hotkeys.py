"""Windows global shortcuts without installing a keyboard hook."""
from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import sys

from PyQt6.QtCore import QAbstractNativeEventFilter, QTimer

from shortcut_keys import (
    DEFAULT_SCREEN, DEFAULT_VOICE, TOGGLE_VISIBLE, native_keys, normalize_shortcut, shortcut_pair,
)

_MOD_NOREPEAT = 0x4000
_WM_HOTKEY = 0x0312


class GlobalHotkeys(QAbstractNativeEventFilter):
    def __init__(self, app, translate, toggle_visible, translate_voice, *,
                 screen=DEFAULT_SCREEN, voice=DEFAULT_VOICE):
        super().__init__()
        self._app = app
        self._actions = translate, translate_voice
        self._registered = {}  # Chord -> native ID, independent of the assigned action.
        self._callbacks = {}
        self.failed = []
        self._user32 = None
        screen, voice = shortcut_pair(screen, voice)
        if sys.platform == "win32":
            self._user32 = ctypes.WinDLL("user32", use_last_error=True)
            self._user32.RegisterHotKey.argtypes = [wt.HWND, ctypes.c_int, wt.UINT, wt.UINT]
            self._user32.RegisterHotKey.restype = wt.BOOL
            self._user32.UnregisterHotKey.argtypes = [wt.HWND, ctypes.c_int]
            self._user32.UnregisterHotKey.restype = wt.BOOL
        for label, callback in zip((screen, voice, TOGGLE_VISIBLE), (*self._actions, toggle_visible)):
            if self._register(label):
                self._callbacks[self._registered[label]] = callback
            else:
                self.failed.append(label)
        app.installNativeEventFilter(self)
        app.aboutToQuit.connect(self.close)

    def _register(self, label):
        modifiers, key = native_keys(label)
        # A stable ID per chord also keeps old queued messages from being
        # interpreted as a different shortcut after editing preferences.
        identifier = 0x5600 + (modifiers << 8) + key
        if self._user32 and self._user32.RegisterHotKey(None, identifier, modifiers | _MOD_NOREPEAT, key):
            self._registered[label] = identifier
            return True
        return False

    def _release(self, label):
        identifier = self._registered.pop(label)
        self._callbacks.pop(identifier, None)
        self._user32.UnregisterHotKey(None, identifier)

    def try_set_hotkeys(self, screen, voice) -> str:
        """Reserve new keys before retiring old ones. Swaps need no OS calls."""
        labels = normalize_shortcut(screen), normalize_shortcut(voice)
        if not all(labels) or len(set(labels) | {TOGGLE_VISIBLE}) != 3:
            return "请选择两个有效、互不重复的翻译快捷键。"
        reserved = []
        for label in labels:
            if label in self._registered:
                continue
            if not self._register(label):
                for pending in reserved:
                    self._release(pending)
                return f"无法注册 {label}，可能已被其他程序占用。请更换按键，原快捷键仍保留。"
            reserved.append(label)
        for label in self._registered.keys() - {*labels, TOGGLE_VISIBLE}:
            self._release(label)
        for label, callback in zip(labels, self._actions):
            self._callbacks[self._registered[label]] = callback
        self.failed = [key for key in self.failed if key == TOGGLE_VISIBLE]
        return ""

    def nativeEventFilter(self, event_type, message):
        if bytes(event_type) in (b"windows_generic_MSG", b"windows_dispatcher_MSG"):
            msg = wt.MSG.from_address(int(message))
            if msg.message == _WM_HOTKEY and msg.wParam in self._callbacks:
                identifier = msg.wParam
                callback = self._callbacks[identifier]

                def deliver():
                    if self._callbacks.get(identifier) is callback:
                        callback()

                QTimer.singleShot(0, deliver)
                return True, 0
        return False, 0

    def close(self):
        if self._app is None:
            return
        for label in tuple(self._registered):
            self._release(label)
        self._app.removeNativeEventFilter(self)
        self._app = None
        self._user32 = None
