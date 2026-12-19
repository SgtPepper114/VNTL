"""Shortcut settings without registering any keys on the current desktop."""
import os
import unittest
from unittest.mock import Mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtWidgets import QApplication, QWidget

from config import Config
from shortcut_keys import DEFAULT_SCREEN, DEFAULT_VOICE, TOGGLE_VISIBLE
from settings import SettingsDialog


class HotkeySettingsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.cfg = Config()
        self.overlay = QWidget()
        self.overlay.apply_appearance = Mock()
        self.checker = self.overlay.try_set_hotkeys = Mock(return_value="")
        self.save = Mock()
        self.dialog = SettingsDialog(self.cfg, self.overlay, self.save)
        self.addCleanup(self.overlay.close)
        self.addCleanup(self.dialog.close)

    def keys(self):
        return self.cfg.screen_hotkey, self.cfg.voice_hotkey

    def test_defaults_and_unchanged_save_do_not_reregister(self):
        tabs = self.dialog._tabs
        self.assertEqual(tabs.tabText(tabs.indexOf(self.dialog._hotkey_page)), "快捷键")
        self.assertEqual(self.dialog._validate_hotkeys(), (DEFAULT_SCREEN, DEFAULT_VOICE))
        self.dialog._on_save()
        self.checker.assert_not_called()
        self.save.assert_called_once_with(self.cfg)

    def test_single_function_key_and_modified_digit_apply_only_on_save(self):
        self.dialog._set_hotkeys("F11", "Ctrl+Alt+Shift+8")
        self.assertEqual(self.keys(), (DEFAULT_SCREEN, DEFAULT_VOICE))
        self.checker.assert_not_called()
        self.dialog._on_save()
        self.checker.assert_called_once_with("F11", "Ctrl+Alt+Shift+8")
        self.save.assert_called_once_with(self.cfg)
        self.assertEqual(self.keys(), ("F11", "Ctrl+Alt+Shift+8"))

    def test_reset_and_cancel_do_not_modify_saved_bindings(self):
        self.cfg.screen_hotkey, self.cfg.voice_hotkey = "Shift+F1", "Alt+Q"
        dialog = SettingsDialog(self.cfg, self.overlay, self.save)
        self.addCleanup(dialog.close)
        self.assertEqual(dialog._validate_hotkeys(), self.keys())
        dialog._hotkey_reset.click()
        self.assertEqual(dialog._validate_hotkeys(), (DEFAULT_SCREEN, DEFAULT_VOICE))
        dialog.reject()
        self.assertEqual(self.keys(), ("Shift+F1", "Alt+Q"))
        self.save.assert_not_called()
        self.checker.assert_not_called()

    def test_invalid_or_conflicting_shortcuts_never_touch_global_bindings(self):
        for screen, voice in (("A", "F2"), ("F2", "Shift+3"), ("F12", "Alt+2"), ("Alt+K", "Alt+K"),
                              (TOGGLE_VISIBLE, "F3"), ("F4", TOGGLE_VISIBLE)):
            with self.subTest(screen=screen, voice=voice):
                self.dialog._set_hotkeys(screen, voice)
                self.assertTrue(self.dialog._hotkey_error.text())
                self.dialog._on_save()
                self.assertEqual(self.dialog._tabs.currentWidget(), self.dialog._hotkey_page)
                self.assertEqual(self.keys(), (DEFAULT_SCREEN, DEFAULT_VOICE))
                self.checker.assert_not_called()
                self.save.assert_not_called()

    def test_registration_failure_keeps_other_edits_pending_and_allows_retry(self):
        self.checker.side_effect = ["F8 已被其他程序占用", ""]
        self.dialog._set_hotkeys("F8", "Ctrl+7")
        self.dialog._game_title_edit.setText("Game B")
        self.dialog._tabs.setCurrentIndex(0)
        self.dialog._on_save()
        self.assertEqual(self.dialog._tabs.currentWidget(), self.dialog._hotkey_page)
        self.assertIn("F8", self.dialog._hotkey_error.text())
        self.assertFalse(self.dialog._controller_closed)
        self.assertEqual(self.cfg.game_title, "")
        self.assertEqual(self.keys(), (DEFAULT_SCREEN, DEFAULT_VOICE))
        self.save.assert_not_called()
        self.dialog._hotkey_pickers["screen"][1].setCurrentText("F9")
        self.assertFalse(self.dialog._hotkey_error.text())
        self.dialog._on_save()
        self.save.assert_called_once_with(self.cfg)
        self.assertEqual(self.keys(), ("F9", "Ctrl+7"))
        self.assertEqual(self.cfg.game_title, "Game B")
