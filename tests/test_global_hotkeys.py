"""Exercise the native event filter without grabbing keys or posting OS input."""
import ctypes
import ctypes.wintypes as wt
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import config
import hotkeys
from shortcut_keys import native_keys, normalize_shortcut


class ShortcutConfigTests(unittest.TestCase):
    def test_old_config_round_trip_and_invalid_bindings(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            self.enterContext(patch.object(config, "CONFIG_PATH", str(path)))
            path.write_text('{"game_title":"FGO"}', encoding="utf8")
            cfg = config.load_config(strict=True)
            self.assertEqual((cfg.screen_hotkey, cfg.voice_hotkey), ("Ctrl+Alt+T", "Ctrl+Alt+Y"))
            cfg.screen_hotkey, cfg.voice_hotkey = "F8", "Ctrl+Shift+2"
            config.save_config(cfg)
            saved = config.load_config(strict=True)
            self.assertEqual((saved.screen_hotkey, saved.voice_hotkey), ("F8", "Ctrl+Shift+2"))
            for screen, voice in ((None, []), ("Ctrl+Alt+H", "H"), ("Ctrl+Alt+Y", "alt+ctrl+y")):
                path.write_text(json.dumps(dict(game_title="FGO", screen_hotkey=screen, voice_hotkey=voice)),
                                encoding="utf8")
                cfg = config.load_config(strict=True)
                self.assertEqual(cfg.game_title, "FGO")
                self.assertEqual({cfg.screen_hotkey, cfg.voice_hotkey}, {"Ctrl+Alt+T", "Ctrl+Alt+Y"})

    def test_portable_order_and_native_codes(self):
        self.assertEqual(normalize_shortcut(" Shift +alt+ Ctrl + z "), "Ctrl+Alt+Shift+Z")
        self.assertEqual(native_keys("Ctrl+Alt+Shift+Z"), (7, ord("Z")))
        self.assertEqual(native_keys("F11"), (0, 0x7A))
        for value in ("F12", "A", "1", "Shift+X", "Ctrl+Ctrl+Y", "Ctrl+T,Ctrl+Y", "Win+F1"):
            self.assertEqual(normalize_shortcut(value), "", value)


class GlobalHotkeyTests(unittest.TestCase):
    def setUp(self):
        self.app, self.screen, self.toggle, self.voice = Mock(), Mock(), Mock(), Mock()
        self.api = Mock()
        self.api.RegisterHotKey.return_value = True
        self.enterContext(patch.object(hotkeys, "sys", platform="win32"))
        self.enterContext(patch.object(ctypes, "WinDLL", return_value=self.api, create=True))
        self.queue = []
        timer = self.enterContext(patch.object(hotkeys, "QTimer"))
        timer.singleShot.side_effect = lambda delay, callback: self.queue.append(callback)

    def start(self):
        self.keys = hotkeys.GlobalHotkeys(self.app, self.screen, self.toggle, self.voice)
        self.addCleanup(self.keys.close)
        self.ids = {c.args[3]: c.args[1] for c in self.api.RegisterHotKey.call_args_list}

    def send(self, identifier, kind=b"windows_dispatcher_MSG", message=0x0312):
        msg = wt.MSG(message=message, wParam=identifier)
        return self.keys.nativeEventFilter(kind, ctypes.addressof(msg))[0]

    def test_routes_only_registered_hotkey_messages_and_unregisters_once(self):
        self.start()
        self.app.installNativeEventFilter.assert_called_once_with(self.keys)
        self.assertEqual(set(self.ids), {ord(c) for c in "TYH"})
        for call in self.api.RegisterHotKey.call_args_list:
            self.assertEqual(call.args[2], 0x4003)  # Ctrl, Alt, no repeat
        self.assertFalse(self.send(0))
        self.assertFalse(self.send(self.ids[ord("Y")], message=0x0100))
        self.assertFalse(self.send(self.ids[ord("Y")], kind=b"other"))
        self.assertFalse(self.queue)
        self.assertTrue(self.send(self.ids[ord("Y")]))
        self.voice.assert_not_called()
        self.queue.pop()()
        self.voice.assert_called_once_with()
        self.assertTrue(self.send(self.ids[ord("H")], b"windows_generic_MSG"))
        self.queue.pop()()
        self.toggle.assert_called_once_with()
        self.assertTrue(self.send(self.ids[ord("T")]))
        self.keys.close()
        self.keys.close()
        self.queue.pop()()
        self.screen.assert_not_called()
        self.app.removeNativeEventFilter.assert_called_once_with(self.keys)
        self.assertCountEqual([c.args[1] for c in self.api.UnregisterHotKey.call_args_list], self.ids.values())

    def test_failed_change_releases_only_new_reservations(self):
        self.start()
        self.api.RegisterHotKey.side_effect = [True, False]
        self.assertIn("F9", self.keys.try_set_hotkeys("F8", "F9"))
        temporary = self.api.RegisterHotKey.call_args_list[-2].args[1]
        self.api.UnregisterHotKey.assert_called_once_with(None, temporary)
        self.assertFalse(self.send(temporary))
        for key, callback in (("T", self.screen), ("Y", self.voice)):
            self.assertTrue(self.send(self.ids[ord(key)]))
            self.queue.pop()()
            callback.assert_called_once_with()

    def test_swapped_actions_drop_stale_events_without_reclaiming_keys(self):
        self.start()
        key = self.ids[ord("T")]
        self.assertTrue(self.send(key))
        self.assertEqual(self.keys.try_set_hotkeys("Ctrl+Alt+Y", "Ctrl+Alt+T"), "")
        self.queue.pop()()
        self.screen.assert_not_called()
        self.voice.assert_not_called()
        self.assertTrue(self.send(key))
        self.queue.pop()()
        self.voice.assert_called_once_with()
        self.assertEqual(self.api.RegisterHotKey.call_count, 3)
        self.api.UnregisterHotKey.assert_not_called()

    def test_partial_startup_failure_can_be_repaired(self):
        self.api.RegisterHotKey.side_effect = lambda hwnd, ident, mods, key: key != ord("Y")
        self.start()
        self.assertEqual(self.keys.failed, ["Ctrl+Alt+Y"])
        self.assertFalse(self.send(self.ids[ord("Y")]))
        self.assertTrue(self.keys.try_set_hotkeys("F8", "F8"))
        self.assertTrue(self.keys.try_set_hotkeys("F8", "Ctrl+Alt+H"))
        self.assertEqual(self.keys.try_set_hotkeys("Ctrl+Alt+T", "F8"), "")
        self.assertFalse(self.keys.failed)
        self.assertTrue(self.send(self.api.RegisterHotKey.call_args.args[1]))
        self.queue.pop()()
        self.voice.assert_called_once_with()
