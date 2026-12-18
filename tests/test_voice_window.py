"""Offscreen speech window checks. No live recording, model downloads, or API calls."""
from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import AsyncMock, Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QApplication, QFileDialog

from voice_window import Cue, VoiceWindow, as_srt, worker_command


class SubtitleTests(unittest.TestCase):
    def test_srt_keeps_missing_translations_and_multiline_text(self):
        cues = [Cue(15, 1050, "答えは？\n\n次へ", "答案呢？\r\n下一页"), Cue(3600250, 3601220, "終わり")]
        self.assertEqual(as_srt(cues, True),
                         "1\n00:00:00,015 --> 00:00:01,050\n答えは？\n次へ\n答案呢？\n下一页\n\n"
                         "2\n01:00:00,250 --> 01:00:01,220\n終わり\n\n")
        self.assertNotIn("答案", as_srt(cues, False))

    def test_frozen_and_source_commands_keep_paths_as_single_arguments(self):
        name = "日本語 映像１.mp4"
        with patch.object(sys, "frozen", True, create=True):
            self.assertEqual(worker_command(None), (sys.executable, ["--voice-worker", "--live"]))
        program, args = worker_command(name)
        self.assertEqual(program, sys.executable)
        self.assertTrue(Path(args[0]).is_absolute())
        self.assertEqual(Path(args[0]).name, "voice_worker.py")
        self.assertEqual(args[1:], ["--file", name])


class VoiceWindowTests(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        cls.app.setQuitOnLastWindowClosed(False)

    def setUp(self):
        self.model = Mock(translate_caption=AsyncMock(return_value="你好"))
        self.win = VoiceWindow(self.model)
        self.win.show()
        self.app.processEvents()

    def tearDown(self):
        self.win.shutdown()
        self.win.close()
        self.win.deleteLater()
        self.app.processEvents()

    def test_local_default_compact_and_export(self):
        self.assertTrue(self.win.windowFlags() & Qt.WindowType.WindowStaysOnTopHint)
        self.assertFalse(self.win.isModal())
        self.assertFalse(self.win._translate.isChecked())
        self.win._append(Cue(12, 2100, "<日本語>"))
        self.win._compact.click()
        self.assertTrue(self.win._history.isHidden())
        self.assertFalse(self.win._jp.isHidden())
        self.assertEqual(self.win._jp.text(), "<日本語>")
        self.win._compact.click()
        self.assertTrue(self.win._history.isVisible())
        self.model.translate_caption.assert_not_called()
        self.win._request("other.mp4")
        self.assertTrue(self.win._confirm.isVisible())
        self.win._cancel_new()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "字幕.srt"
            with patch.object(QFileDialog, "getSaveFileName", return_value=(str(path), "")):
                self.win._export.click()
            self.assertEqual(path.read_text(encoding="utf-8"), as_srt(self.win._cues, True))
        self.assertFalse(self.win._dirty)

    async def test_worker_pipe_carries_utf8_and_final_cue_on_stop(self):
        # A tiny child emulates the protocol, including a final line without newline.
        def event(kind, **values):
            return json.dumps(dict(type=kind, **values), ensure_ascii=False).encode() + b"\n"
        first = event("cue", start=200, end=1000, text="一行目")
        last = event("cue", start=1200, end=2100, text="二行目") + event("done").strip()
        script = ("import os; "
                  f"os.write(1, {first[:-5]!r}); os.write(1, {first[-5:]!r}); "
                  "assert os.read(0, 20).strip() == b'stop'; "
                  f"os.write(1, {last!r})")
        with patch("voice_window.worker_command", return_value=(sys.executable, ["-c", script])):
            self.win._request(None)
            await self.wait_until(lambda: len(self.win._cues) == 1)
            self.win._stop.click()
            await self.wait_until(lambda: self.win._process is None)
        self.assertEqual([c.jp for c in self.win._cues], ["一行目", "二行目"])
        self.assertTrue(self.win._done)
        self.model.translate_caption.assert_not_called()

    async def wait_until(self, ready):
        async with asyncio.timeout(6):
            while not ready():
                self.app.processEvents()
                await asyncio.sleep(0.01)

    async def test_file_budget_then_fill_without_game_context(self):
        self.win._source = "講義.mov"
        self.win._translate.setChecked(True)
        self.win._remaining = 1
        for i in range(3):
            self.win._append(Cue(i * 1000, (i + 1) * 1000, str(i)))
        await self.win._task
        self.model.translate_caption.assert_awaited_once_with("0", [], game=False)
        self.assertEqual(self.win._translated, 1)
        self.assertEqual(self.win._jp.text(), "2")
        self.assertTrue(self.win._zh.isHidden())
        self.win._limit.setValue(2)
        self.win._fill.click()
        await self.win._task
        self.assertEqual(self.win._zh.text(), "你好")
        self.assertEqual(self.win._translated, 3)
        self.assertEqual(self.model.translate_caption.await_args.args[1], [("0", "你好"), ("1", "你好")])

    async def test_live_prioritizes_latest_three_but_retains_all_sources(self):
        self.win._translate.setChecked(True)
        self.win._remaining = 50
        for i in range(10):
            self.win._append(Cue(i, i + 1, str(i)))
        await self.win._task
        self.assertEqual(len(self.win._cues), 10)
        calls = self.model.translate_caption.await_args_list
        self.assertEqual([c.args[0] for c in calls], ["7", "8", "9"])
        self.assertTrue(all(c.kwargs["game"] for c in calls))

    async def test_failed_translation_pauses_spending_and_keeps_recognizing(self):
        self.model.translate_caption.side_effect = RuntimeError("not for display")
        self.win._translate.setChecked(True)
        self.win._remaining = 5
        self.win._append(Cue(10, 100, "一"))
        self.win._append(Cue(150, 300, "二"))
        await self.win._task
        self.win._append(Cue(350, 650, "三"))
        self.assertEqual(len(self.win._cues), 3)
        self.model.translate_caption.assert_awaited_once()
        self.assertFalse(self.win._translate.isChecked())
        self.assertNotIn("not for display", self.win._count.text())

    async def test_switch_game_fences_late_audio_and_late_translation(self):
        started = asyncio.Event()

        async def uncooperative(*args, **kwargs):
            started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                return "过时译文"

        self.model.translate_caption.side_effect = uncooperative
        self.win._translate.setChecked(True)
        self.win._remaining = 10
        self.win._append(Cue(0, 1, "元々"))
        task = self.win._task
        await asyncio.wait_for(started.wait(), 2)
        self.win.stop()
        self.win._event({"type": "cue", "start": 3, "end": 4, "text": "前のゲーム"})
        await task
        self.assertEqual(self.win._cues, [Cue(0, 1, "元々")])
        self.assertFalse(self.win._fill.isEnabled())
        self.assertIsNone(self.win._task)

    async def test_edit_source_invalidates_only_its_translation_and_explicit_fill_uses_fix(self):
        self.win._append(Cue(8, 852, "前"))
        self.win._append(Cue(900, 1650, "聞き間違い"))
        table = self.win._history
        self.assertFalse(table.item(1, 0).flags() & Qt.ItemFlag.ItemIsEditable)
        table.item(0, 2).setText("前文")
        table.item(1, 2).setText("旧译文")
        self.assertEqual(self.win._translated, 2)
        self.win._translate.setChecked(True)
        table.item(1, 1).setText("  こんにちは  ")
        self.assertEqual(self.win._translated, 1)
        self.assertEqual(self.win._jp.text(), "こんにちは")
        self.assertEqual(self.win._zh.text(), "")
        self.assertEqual(table.item(1, 2).text(), "")
        self.assertEqual(table.item(0, 2).text(), "前文")
        self.assertIn("清空旧译文", self.win._state.text())
        self.model.translate_caption.assert_not_called()
        self.win._fill.click()
        await self.win._task
        self.model.translate_caption.assert_awaited_once_with("こんにちは", [("前", "前文")], game=True)
        self.assertEqual(self.win._cues[1], Cue(900, 1650, "こんにちは", "你好"))
        self.assertEqual(self.win._translated, 2)

    def test_edit_is_idle_only_and_manual_changes_are_exported_without_sending(self):
        self.win._append(Cue(20, 250, "元"))
        table = self.win._history
        self.win._process = Mock()
        self.win._refresh()
        self.assertFalse(table.editTriggers())
        table.item(0, 1).setText("不正")
        self.assertEqual(table.item(0, 1).text(), "元")
        self.win._process = None
        self.win.stop()  # old game text stays manually editable but must never be sent
        self.win._translate.setChecked(True)
        self.assertTrue(table.editTriggers())
        table.item(0, 1).setText(" ")
        self.assertEqual(table.item(0, 1).text(), "元")
        table.item(0, 1).setText("訂正")
        self.assertFalse(self.win._fill.isEnabled())
        table.item(0, 2).setText(" 校正 ")
        self.assertTrue(self.win._dirty)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "校正.srt"
            with patch.object(QFileDialog, "getSaveFileName", return_value=(str(path), "")):
                self.win._export.click()
            self.assertEqual(path.read_text(encoding="utf-8"),
                             "1\n00:00:00,020 --> 00:00:00,250\n訂正\n校正\n\n")
        self.assertFalse(self.win._dirty)
        self.model.translate_caption.assert_not_called()

    def test_return_commits_and_escape_discards_in_cell_editor(self):
        from PyQt6.QtTest import QTest
        from PyQt6.QtWidgets import QLineEdit

        self.win._append(Cue(8, 1200, "中央"))
        table = self.win._history
        self.app.processEvents()
        for col, key in ((2, Qt.Key.Key_Return), (1, Qt.Key.Key_Escape)):
            table.setCurrentCell(0, col)
            table.editItem(table.currentItem())
            self.app.processEvents()
            editor = next(w for w in table.findChildren(QLineEdit) if w.isVisible())
            editor.setText("正中央")
            QTest.keyClick(editor, key)
            self.app.processEvents()
        self.assertEqual(self.win._cues[0], Cue(8, 1200, "中央", "正中央"))
        self.model.translate_caption.assert_not_called()

    def test_bad_worker_output_is_rejected_and_stop_timer_kills_blocked_worker(self):
        child = Mock()
        child.readAllStandardOutput.return_value = b'{"type": "cue", "start": -1, "end": 2, "text": "x"}\n'
        self.win._process = child
        self.win._read(child)
        self.assertTrue(self.win._failed)
        self.assertFalse(self.win._cues)
        child.write.assert_called_once_with(b"stop\n")
        self.win._force_stop()
        child.kill.assert_called_once()
        self.win._process = None


if __name__ == "__main__":
    unittest.main()
