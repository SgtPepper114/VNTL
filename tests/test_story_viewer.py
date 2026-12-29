"""Exercise the real Σ entry point against temporary story files, without a game."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PyQt6.QtCore import Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QPushButton

from config import Config
from context_manager import ContextManager
from overlay import OverlayWindow
from story_library import StoryLibrary


class StoryViewerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.cfg = Config(game_title="图书馆")
        self.cfg.overlay.jp_furigana_enabled = False
        self.ctx = ContextManager()
        self.stories = StoryLibrary(self.ctx, self.cfg, Path(tmp.name))
        self.ctx.load_from_dict({
            "summary": "## 人物\n**佐藤**是管理员。  \n下一行。",
            "summary_scene_description": "借阅室",
            "history": [{"jp": "誰？"}, {"jp": "", "scene_description": "门口"}],
        })
        self.committed = Mock()
        self.overlay = OverlayWindow(self.cfg, Mock(), Mock(), Mock(), Mock(), Mock(), Mock(), Mock(),
                                     stories=self.stories, on_story_edited=self.committed)
        self.overlay._context_btn.click()
        self.view = self.overlay._context_viewer
        self.addCleanup(self.dispose)
        self.app.processEvents()

    def dispose(self):
        self.view.hide()
        self.view.deleteLater()
        self.overlay.close()
        self.overlay.deleteLater()
        self.app.processEvents()

    def edit_row(self, index):
        self.view._tabs.setCurrentIndex(1)
        row = self.view._history_inner.itemAt(index).widget()
        row.findChild(QPushButton).click()
        return self.view._editor

    def test_edit_summary_uses_markdown_source_and_survives_new_lines_and_restart(self):
        self.assertIn(self.cfg.game_title, self.view.windowTitle())
        self.view._action.click()
        editor = self.view._editor
        self.assertEqual(editor.summary.toPlainText(), self.ctx.summary)
        self.assertEqual(editor.scene.toPlainText(), "借阅室")
        text = "## 人物\n**佐藤**是读者。  \n借过两本书。"
        editor.summary.setPlainText(text)
        editor.scene.clear()
        self.ctx.add_line("雨だ。", "下雨了。")
        self.overlay.update_context(self.ctx.summary, self.ctx.history)
        self.assertEqual(editor.summary.toPlainText(), text)
        self.app.processEvents()
        QTest.keyClick(editor.summary, Qt.Key.Key_S, Qt.KeyboardModifier.ControlModifier)
        self.assertFalse(self.overlay.editing_memory)
        self.committed.assert_called_once_with(None)
        self.assertIn("是读者", self.view._summary_edit.toPlainText())
        self.assertTrue(self.view._summary_scene.isHidden())
        reopened = ContextManager()
        StoryLibrary(reopened, self.cfg, self.stories.directory)
        self.assertEqual(reopened.summary, text)
        self.assertIsNone(reopened.summary_scene_description)
        self.assertEqual(reopened.history[-1].en, "下雨了。")

    def test_single_record_save_refreshes_plain_text_and_preserves_identity(self):
        first = self.ctx.history[0]
        editor = self.edit_row(0)
        editor.jp.setPlainText("誰ですか？")
        editor.zh.setPlainText("请问是哪位？")
        editor.scene.setPlainText("窗边")
        editor.save.click()
        self.committed.assert_called_once_with(first)
        self.assertEqual(self.ctx.history[0].observation_id, first.observation_id)
        scene, jp, zh = self.view._history_entries[0]
        self.assertEqual((scene.text(), jp.text(), zh.text()), ("场景观察：窗边", "誰ですか？", "请问是哪位？"))
        self.assertEqual(self.ctx.history[1].scene_description, "门口")

    def test_add_validate_and_confirm_delete(self):
        self.view._tabs.setCurrentIndex(1)
        self.view._action.click()
        editor = self.view._editor
        editor.save.click()
        self.assertIn("日文", editor.message.text())
        self.assertEqual(len(self.ctx.history), 2)
        editor.scene.setPlainText("回到柜台")
        editor.save.click()
        self.assertEqual(len(self.ctx.history), 3)
        editor = self.edit_row(2)
        editor.delete.click()
        self.assertEqual(len(self.ctx.history), 3)
        self.assertTrue(editor.scene.isReadOnly())
        editor.cancel.click()
        self.assertFalse(editor.scene.isReadOnly())
        editor.delete.click()
        editor.delete.click()
        self.assertEqual(len(self.ctx.history), 2)
        self.assertEqual(self.committed.call_count, 2)

    def test_cancel_and_dirty_close_leave_memory_and_backups_untouched(self):
        before = self.ctx.to_dict()
        editor = self.edit_row(0)
        editor.zh.insertPlainText("未保存的译文")
        self.overlay._context_btn.click()
        self.assertTrue(self.view.isVisible())
        self.assertIn("未保存", editor.message.text())
        self.app.clipboard().dataChanged.emit()
        editor.cancel.click()
        self.assertFalse(self.view.editing)
        self.assertTrue(self.overlay.memory_clipboard)
        self.app.clipboard().dataChanged.emit()
        self.assertFalse(self.overlay.memory_clipboard)
        self.assertEqual(self.ctx.to_dict(), before)
        self.assertFalse((self.stories.directory / "备份").exists())
        self.committed.assert_not_called()

    def test_busy_and_failed_writes_keep_draft_for_retry(self):
        editor = self.edit_row(1)
        editor.scene.setPlainText("借书台")
        self.overlay.set_busy(True)
        editor.save.click()
        self.assertIn("翻译", editor.message.text())
        self.overlay.set_busy(False)
        with patch("story_library.save_context_file", side_effect=PermissionError()):
            editor.save.click()
        self.assertIn("无法写入", editor.message.text())
        self.assertEqual(editor.scene.toPlainText(), "借书台")
        self.assertEqual(self.ctx.history[1].scene_description, "门口")
        self.committed.assert_not_called()
        editor.save.click()
        self.assertEqual(self.ctx.history[1].scene_description, "借书台")

    def test_switch_or_concurrent_translation_cannot_commit_stale_draft(self):
        editor = self.edit_row(0)
        editor.zh.setPlainText("是谁？")
        line = self.ctx.history[0]
        self.ctx.commit_translation(line.observation_id, line.revision, "哪位？")
        editor.save.click()
        self.assertIn("已更新", editor.message.text())
        self.assertEqual(line.en, "哪位？")
        self.stories.switch("书店")
        self.overlay.update_context(self.ctx.summary, self.ctx.history)
        editor.save.click()
        self.assertIn("切换", editor.message.text())
        self.assertEqual(editor.zh.toPlainText(), "是谁？")
        self.assertFalse(self.ctx.history)
        editor.cancel.click()
        self.assertIn("书店", self.view.windowTitle())
        self.assertFalse(self.view._history_entries)
        self.committed.assert_not_called()
