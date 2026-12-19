"""Exercise resizing and collapsed controls using Qt offscreen only."""
import os
import unittest
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtCore import QPoint, QSize, Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication

from config import Config, OverlayConfig
from overlay import OverlayWindow


class OverlayResizeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.cfg = Config()
        self.cfg.overlay.jp_furigana_enabled = False
        self.cfg.overlay.width = 184
        self.cfg.overlay.height = 92
        self.request = Mock()
        self.service = Mock()
        self.window = OverlayWindow(self.cfg, Mock(), Mock(), Mock(), Mock(), Mock(),
                                    Mock(), self.service, request_screen_fn=self.request, translator=Mock())
        self.addCleanup(self.window.close)
        self.window.show()
        self.settle()

    def settle(self):
        for _ in range(10):
            self.app.processEvents()

    def test_compact_saved_geometry_restores_and_expands(self):
        win = self.window
        self.assertEqual(win.minimumWidth(), 0)
        self.assertEqual(win.size(), QSize(184, 92))
        self.assertTrue(win._more_btn.isVisible())
        self.assertFalse(win._footer.isVisible())
        win.update_text("駅まで走って、電車に乗る。" * 3, "跑到车站，坐上电车。")
        self.settle()
        viewport = win._subtitle_scroll.viewport()
        bar = win._subtitle_scroll.verticalScrollBar()
        self.assertGreater(bar.maximum(), 0)
        # The first translated line is visible at compact sizes. The original
        # remains accessible by scrolling back up until the next line arrives.
        self.assertLess(win._en_label.mapTo(viewport, QPoint(0, 0)).y(), viewport.height())
        bar.setValue(0)
        self.settle()
        self.assertEqual(bar.value(), 0)
        before = win._en_label.height()
        win.resize(86, 180)
        self.settle()
        self.assertEqual(self.cfg.overlay.width, 86)
        self.assertGreater(win._en_label.height(), before)
        QTest.mouseDClick(win._grip, Qt.MouseButton.LeftButton)
        self.settle()
        default = OverlayConfig()
        self.assertEqual(win.size(), QSize(default.width, default.height))
        self.assertEqual((self.cfg.overlay.width, self.cfg.overlay.height), (default.width, default.height))
        self.assertLessEqual(win._en_label.height(), before)
        self.assertEqual(bar.maximum(), 0)
        self.assertTrue(win._footer.isVisible())
        self.assertFalse(win._more_btn.isVisible())

    def test_collapsed_controls_use_live_state_and_original_handlers(self):
        win = self.window
        win.resize(64, 120)
        retry = Mock()
        win.show_retry_button(retry)
        self.settle()
        win._more_btn.click()
        self.settle()
        controls = win._more_actions
        for button, action in controls.items():
            self.assertEqual(action.isVisible(), button.isHidden())
            self.assertEqual(action.isEnabled(), button.isEnabled())
        controls[win._capture_btn].click()
        self.request.assert_called_once()
        self.assertFalse(win._more_popup.isVisible())
        win._more_btn.click()
        controls[win._retry_btn].click()
        retry.assert_called_once()
        win.hide_retry_button()
        win._more_btn.click()
        self.assertFalse(controls[win._retry_btn].isVisible())
        controls[win._translation_mode_btn].click()
        self.assertEqual(self.cfg.translation_mode, "auto")
        win.set_busy(True)
        win._more_btn.click()
        self.assertFalse(controls[win._capture_btn].isEnabled())
        controls[win._capture_btn].click()
        self.request.assert_called_once()
        win._more_popup.hide()

    def test_voice_button_keeps_selected_process_and_game_bounds_when_collapsed(self):
        win = self.window
        win.resize(120, 90)
        self.settle()
        button = win._voice_btn
        self.assertTrue(button.isHidden())
        with patch("voice_window.VoiceWindow") as factory:
            win._more_btn.click()
            win._more_actions[button].click()
            factory.assert_called_once_with(win._translator, self.service.audio_target,
                                            get_bounds=self.service.game_bounds)
            factory.return_value.showNormal.assert_called_once()
            factory.return_value.raise_.assert_called_once()

    def test_voice_hotkey_does_not_open_windows_or_bypass_settings(self):
        win = self.window
        win.translate_voice()
        self.assertIsNone(win._voice_window)
        voice = win._voice_window = Mock()
        win._settings_dialog = Mock()
        win.translate_voice()
        voice.translate_visible_caption.assert_not_called()
        win._settings_dialog = None
        win.translate_voice()
        voice.translate_visible_caption.assert_called_once_with()
        self.request.assert_not_called()

    def test_changing_hotkeys_refreshes_hints_but_keeps_translated_dialogue(self):
        win = self.window
        self.cfg.screen_hotkey, self.cfg.voice_hotkey = "F8", "F9"
        win.update_shortcut_hints()
        self.assertIn("F8", win._en_label.text())
        self.assertIn("F9", win._voice_btn.toolTip())
        win.update_text("ありがとう", "谢谢")
        self.cfg.screen_hotkey = "Ctrl+5"
        win.update_shortcut_hints()
        self.assertIn("Ctrl+5", win._capture_btn.toolTip())
        self.assertEqual(win._en_label.text(), "谢谢")

    def test_switch_profiles_saves_old_notes_and_uses_normal_story_switch(self):
        win = self.window
        cfg = self.cfg
        cfg.game_title = "A&B"
        cfg.game_notes = "old notes"
        cfg.glossary = "君 → 你"
        cfg.profiles = {"B": {"notes": "new", "terms": "海 → 海洋"}}
        win.update_game_title()
        win._profile_btn.click()
        win._profile_popup.findChildren(type(win._profile_btn))[1].click()
        win._save_fn.assert_called_once_with(cfg)
        self.assertEqual(cfg.profiles["A&B"], {"notes": "old notes", "terms": "君 → 你"})
        self.assertEqual((cfg.game_title, cfg.game_notes, cfg.glossary), ("B", "new", "海 → 海洋"))
        self.assertIn("B", win._profile_btn.text())
        win.set_busy(True)
        win._select_profile("A&B")
        self.assertEqual(cfg.game_title, "B")
        win.set_busy(False)
        win._select_profile("A&B")
        self.assertEqual(cfg.game_notes, "old notes")
        self.assertEqual(cfg.glossary, "君 → 你")
        self.request.assert_not_called()

    def test_edges_drag_independently_and_grip_can_always_restore_window(self):
        win = self.window
        left = Qt.MouseButton.LeftButton

        def drag(target, start, delta):
            QTest.mousePress(target, left, pos=start)
            QTest.mouseMove(target, start + delta)
            QTest.mouseRelease(target, left, pos=start + delta)
            self.settle()

        old = win.geometry()
        drag(win, QPoint(1, 20), QPoint(30, 0))
        self.assertEqual(win.geometry(), old.adjusted(30, 0, 0, 0))
        drag(win, QPoint(40, 1), QPoint(0, -24))
        self.assertEqual(win.geometry(), old.adjusted(30, -24, 0, 0))
        drag(win, QPoint(win.width() - 1, 32), QPoint(42, 0))
        self.assertEqual(win.geometry(), old.adjusted(30, -24, 42, 0))
        drag(win, QPoint(45, win.height() - 1), QPoint(0, 17))
        self.assertEqual(win.geometry(), old.adjusted(30, -24, 42, 17))
        drag(win._grip, QPoint(5, 5), QPoint(-320, -350))
        self.assertTrue(win.rect().contains(win._grip.geometry()))
        self.assertTrue(win.rect().contains(win._more_btn.geometry()))
        self.assertFalse(win._more_btn.geometry().intersects(win._grip.geometry()))
        drag(win._grip, QPoint(5, 5), QPoint(590, 140))
        self.assertGreater(win.width(), 510)
        self.assertTrue(win._gear_btn.isVisible())


if __name__ == "__main__":
    unittest.main()
