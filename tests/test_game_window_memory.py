"""Only synthetic windows, offscreen widgets and temporary config files."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtCore import Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QDialog

from config import Config, load_config, save_config
from overlay import GameWindowPickerDialog, OverlayWindow
from process_catalog import ProcessEntry, memory_hint


class GameWindowMemoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.game = ProcessEntry(101, "Emulator.exe", ("模拟器", "模拟器 · ＦＧＯ"))
        self.other = ProcessEntry(102, "Emulator.exe", ("模拟器",))
        self.cfg = Config(game_title="旧作", game_notes="原备注",
                          profiles={"FGO": {"notes": "新备注", "terms": "町=镇"}})
        self.bind = Mock(return_value=True)
        patcher = patch("overlay.list_process_entries", return_value=[self.game, self.other])
        self.catalog = patcher.start()
        self.addCleanup(patcher.stop)

    def picker(self, index=0):
        dlg = GameWindowPickerDialog(self.bind, self.cfg)
        self.addCleanup(dlg.close)
        dlg.show()
        dlg._list.setCurrentItem(dlg._list.topLevelItem(0).child(index))
        dlg._list.setFocus()
        self.app.processEvents()
        return dlg

    def test_title_overrides_shared_executable_and_double_click_or_enter_cannot_switch(self):
        self.cfg.game_processes = {"旧作": "Emulator.exe"}
        dlg = self.picker()
        self.assertEqual(dlg._memory.currentData(), "旧作")
        self.assertIn("FGO", dlg._switch_btn.text())
        QTest.keyClick(dlg._list, Qt.Key.Key_Return)
        dlg._list.itemActivated.emit(dlg._list.currentItem(), 0)
        self.bind.assert_not_called()
        self.assertTrue(dlg.isVisible())
        dlg._switch_btn.click()
        self.bind.assert_called_once_with(self.game, "FGO")
        self.assertEqual(dlg.result(), QDialog.DialogCode.Accepted)

    def test_unknown_program_asks_once_then_same_game_can_use_enter(self):
        dlg = self.picker(1)
        self.assertTrue(dlg._review)
        self.assertTrue(dlg._switch_btn.isHidden())
        dlg._attach_btn.click()
        self.bind.assert_called_once_with(self.other, "旧作")
        self.cfg.game_processes = {"旧作": "emulator.EXE"}
        self.bind.reset_mock()
        dlg = self.picker(1)
        self.assertFalse(dlg._review)
        QTest.keyClick(dlg._list, Qt.Key.Key_Return)
        self.bind.assert_called_once_with(self.other, "旧作")

    def test_ambiguous_emulator_requires_choice_without_automatic_recommendation(self):
        self.cfg.game_processes = {"旧作": self.game.name, "FGO": self.game.name}
        dlg = self.picker(1)
        self.assertTrue(dlg._switch_btn.isHidden())
        dlg._list.itemActivated.emit(dlg._list.currentItem(), 0)
        self.bind.assert_not_called()
        dlg._memory.setCurrentIndex(dlg._memory.findData("FGO"))
        dlg._attach_btn.click()
        self.bind.assert_called_once_with(self.other, "FGO")

    def test_refresh_or_cancel_cannot_apply_old_recommendation(self):
        self.cfg.game_processes = {"旧作": "old.exe", "FGO": self.other.name}
        dlg = self.picker(1)
        self.assertEqual(dlg._suggestion, "FGO")
        self.catalog.return_value = [self.game]
        dlg._populate()
        self.assertIsNone(dlg._suggestion)
        dlg._switch_btn.click()
        dlg.reject()
        self.bind.assert_not_called()
        self.assertEqual(self.cfg.game_title, "旧作")

    def test_ambiguous_title_or_changed_executable_cannot_pick_a_story(self):
        for titles in [("旧作", "FGO"), ("模拟器",)]:
            hint, candidate = memory_hint(ProcessEntry(133, "other.exe", titles),
                                          "旧作", {"旧作", "FGO"}, {"旧作": "old.exe"})
            self.assertTrue(hint)
            self.assertIsNone(candidate)

    def overlay(self):
        self.capture = Mock(selected_pid=None)
        self.save = Mock()
        win = OverlayWindow(self.cfg, self.save, Mock(), Mock(), Mock(), Mock(), Mock(), self.capture)
        self.addCleanup(win.close)
        return win

    def test_switch_finishes_before_binding_and_persists_only_executable_hint(self):
        win = self.overlay()
        events = []
        self.save.side_effect = lambda cfg: events.append(("switch", cfg.game_title))

        def bind(pid):
            events.append(("bind", pid))
            self.capture.selected_pid = pid

        self.capture.set_pid.side_effect = bind
        self.assertTrue(win._bind_game_window(self.game, "FGO"))
        self.assertEqual(events, [("switch", "FGO"), ("bind", 101)])
        self.assertIn("FGO", win._en_label.text())
        self.assertEqual(self.cfg.profiles["旧作"]["notes"], "原备注")
        self.assertEqual(self.cfg.glossary, "町=镇")
        with tempfile.TemporaryDirectory() as tmp, patch("config.CONFIG_PATH", Path(tmp) / "config.json"):
            save_config(self.cfg)
            self.assertEqual(load_config(strict=True).game_processes, {"FGO": self.game.name})
            raw = (Path(tmp) / "config.json").read_text(encoding="utf-8")
            self.assertNotIn(self.game.window_titles[-1], raw)
            data = json.loads(raw)
            data["game_processes"].update({"FGO": "folder/file.exe", "旧作": [], "unknown": "a.exe"})
            (Path(tmp) / "config.json").write_text(json.dumps(data), encoding="utf-8")
            self.assertEqual(load_config(strict=True).game_processes, {})

    def test_rollback_and_busy_never_bind_or_change_hints(self):
        win = self.overlay()
        win.set_busy(True)
        self.assertFalse(win._bind_game_window(self.game, "FGO"))
        self.save.assert_not_called()
        win.set_busy(False)
        self.save.side_effect = lambda cfg: setattr(cfg, "game_title", "旧作")
        self.assertFalse(win._bind_game_window(self.game, "FGO"))
        self.capture.set_pid.assert_not_called()
        self.assertFalse(self.cfg.game_processes)
