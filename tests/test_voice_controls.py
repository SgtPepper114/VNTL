"""Bottom-docked live captions without recording or contacting a translator."""
from __future__ import annotations

import asyncio
import os
import unittest
from unittest.mock import AsyncMock, Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtCore import QPoint, QRect, Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication

from voice_window import Cue, VoiceWindow, as_srt


class LiveCaptionControls(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        cls.app.setQuitOnLastWindowClosed(False)

    def setUp(self):
        self.target = Mock(return_value=(1209, 10050030))
        self.api = Mock(translate_caption=AsyncMock(return_value="你好"), caption_batch_size=8)
        self.enterContext(patch("whisper_local.available", return_value=True))
        self.launch = self.enterContext(patch("voice_window.QProcess"))
        self.child = self.launch.return_value
        self.child.readAllStandardOutput.return_value = b""
        self.room = self.app.primaryScreen().availableGeometry()
        self.bounds = Mock(return_value=QRect(self.room.x() + 20, self.room.y() + 20, 580, 310))
        self.w = VoiceWindow(self.api, self.target, self.bounds)
        self.w.show()
        self.app.processEvents()

    def tearDown(self):
        if self.w._process:
            self.w._finished(self.child, 0)
        self.w.shutdown()
        self.w.close()
        self.w.deleteLater()
        self.app.processEvents()

    def start(self):
        self.w._live.click()
        self.w._event(dict(type="status", text="正在听写所选应用"))
        self.app.processEvents()

    def cue(self, text):
        t = len(self.w._cues) * 1000
        self.w._event(dict(type="cue", start=t, end=t + 900, text=text))

    def test_auto_dock_below_fallback_inside_and_restore(self):
        before = self.w.geometry()
        self.start()
        self.assertTrue(self.w._compact.isChecked())
        self.assertTrue(self.w.windowFlags() & Qt.WindowType.WindowDoesNotAcceptFocus)
        for control in self.w._one, self.w._translate, self.w._compact, self.w._stop:
            self.assertTrue(control.isVisible())
        self.assertGreater(self.w.geometry().top(), self.bounds.return_value.bottom())
        self.assertTrue(self.room.contains(self.w.geometry()))
        self.bounds.return_value.moveBottom(self.room.bottom())
        self.w._dock()
        self.assertTrue(self.bounds.return_value.contains(self.w.geometry()))
        self.w._compact.click()
        self.app.processEvents()
        self.assertFalse(self.w.windowFlags() & Qt.WindowType.WindowDoesNotAcceptFocus)
        self.assertTrue(self.w._history.isVisible())
        self.assertEqual(self.w.size(), before.size())

    def test_resize_grip_detaches_and_double_click_restores_tracking(self):
        self.start()
        QTest.mousePress(self.w._grip, Qt.MouseButton.LeftButton)
        QTest.mouseRelease(self.w._grip, Qt.MouseButton.LeftButton)
        self.assertFalse(self.w._attached)
        self.w.setGeometry(QRect(self.room.topLeft() + QPoint(12, 18), self.w.size()))
        moved = self.w.geometry()
        self.w._dock()
        self.assertEqual(self.w.geometry(), moved)
        QTest.mouseDClick(self.w._jp, Qt.MouseButton.LeftButton)
        self.assertTrue(self.w._attached)
        self.assertNotEqual(self.w.geometry(), moved)

    def test_dragging_detaches_and_edit_controls_do_not_overlap_at_minimum_width(self):
        self.start()
        origin = self.w.pos()
        center = self.w._jp.rect().center()
        QTest.mousePress(self.w._jp, Qt.MouseButton.LeftButton, pos=center)
        QTest.mouseMove(self.w._jp, center + QPoint(23, 7))
        QTest.mouseRelease(self.w._jp, Qt.MouseButton.LeftButton, pos=center)
        self.assertNotEqual(self.w.pos(), origin)
        self.assertFalse(self.w._attached)
        self.w._compact.click()
        self.w._finished(self.child, 0)
        self.w.resize(self.w.minimumSize())
        self.app.processEvents()
        groups = (self.w._translate, self.w._model, self.w._fill, self.w._screen, self.w._history)
        for a, b in zip(groups, groups[1:]):
            self.assertLess(a.mapTo(self.w, a.rect().bottomLeft()).y(), b.mapTo(self.w, QPoint()).y())

    def test_compact_can_reopen_in_full_after_close(self):
        self.start()
        self.w.close()
        self.assertFalse(self.w._dock_timer.isActive())
        self.child.write.assert_called_once_with(b"stop\n")
        self.w._finished(self.child, 0)
        self.w.showNormal()
        self.assertTrue(self.w._history.isVisible())
        self.assertTrue(self.w._live.isEnabled())

    def test_compact_stop_then_restart_at_minimum_width(self):
        self.start()
        self.w._stop.click()
        self.assertFalse(self.w._stop.isEnabled())
        self.assertFalse(self.w._resume.isVisible())
        self.w._finished(self.child, 0)
        self.assertIn("已停止", self.w._jp.text())
        self.w._attached = False
        self.w.resize(self.w.minimumSize())
        self.app.processEvents()
        self.assertTrue(self.w._compact.isChecked())
        self.assertFalse(self.w._stop.isVisible())
        self.assertTrue(self.w._resume.isVisible())
        self.assertTrue(self.w._resume.isEnabled())
        self.assertTrue(self.w.rect().contains(self.w._resume.geometry()))
        self.assertFalse(self.w._compact.geometry().intersects(self.w._resume.geometry()))
        QTest.mouseClick(self.w._resume, Qt.MouseButton.LeftButton)
        self.assertEqual(self.launch.call_count, 2)
        self.assertEqual(self.child.start.call_args.args[1][-3:], ["--process", "1209", "10050030"])
        self.assertTrue(self.w._stop.isVisible())
        self.assertFalse(self.w._resume.isVisible())
        self.api.translate_caption.assert_not_called()

    def test_target_change_explains_stop_and_never_auto_starts_new_process(self):
        self.start()
        self.target.return_value = (1210, 10050031)
        self.w.target_changed()
        self.w._finished(self.child, 0)
        self.assertIn("应用已切换", self.w._state.text())
        self.assertIn("重新开始听写", self.w._jp.text())
        self.assertTrue(self.w._resume.isEnabled())
        self.launch.assert_called_once()

    def test_signal_notices_leave_subtitles_and_translation_warnings_intact(self):
        self.start()
        self.w._event(dict(type="status", text="已收到声音，等待人声", stage="input"))
        self.assertEqual(self.w._state.text(), "已收到声音，等待人声")
        self.cue("台詞")
        self.w._status("已达上限")
        self.w._event(dict(type="status", text="正在听写所选应用", stage="input"))
        self.assertEqual(self.w._state.text(), "已达上限")
        self.assertEqual(self.w._jp.text(), "台詞")
        self.assertEqual(len(self.w._cues), 1)
        self.api.translate_caption.assert_not_called()

    def test_compact_restart_confirms_before_replacing_unsaved_cues(self):
        self.start()
        self.cue("台詞")
        self.w._stop.click()
        self.w._finished(self.child, 0)
        self.w._resume.click()
        self.assertFalse(self.w._compact.isChecked())
        self.assertTrue(self.w._confirm.isVisible())
        self.w._cancel_new()
        self.launch.assert_called_once()
        self.assertEqual([cue.jp for cue in self.w._cues], ["台詞"])
        self.w._compact.click()
        self.w._resume.click()
        self.w._replace()
        self.assertEqual(self.launch.call_count, 2)
        self.assertTrue(self.w._compact.isChecked())
        self.assertEqual(self.w._cues, [])
        self.api.translate_caption.assert_not_called()

    def test_compact_retry_after_error_checks_target_identity_again(self):
        self.start()
        self.w._event(dict(type="error", text="无法采集"))
        self.w._finished(self.child, 1)
        self.assertTrue(self.w._resume.isEnabled())
        self.target.return_value = (1209, 10050031)
        self.w._resume.click()
        self.launch.assert_called_once()
        self.target.return_value = None
        self.w.target_changed()
        self.assertFalse(self.w._resume.isEnabled())
        self.w._resume.click()
        self.launch.assert_called_once()

    def test_compact_restart_never_starts_system_or_file_capture(self):
        self.w._scope.setCurrentIndex(1)
        self.w._compact.click()
        self.assertFalse(self.w._resume.isVisible())
        self.w._resume.click()
        self.launch.assert_not_called()
        self.w._compact.click()
        self.w._scope.setCurrentIndex(0)
        self.w._request("sample.mp4")
        self.w._compact.click()
        self.w._finished(self.child, 0)
        self.assertFalse(self.w._resume.isVisible())
        self.w._resume.click()
        self.launch.assert_called_once()

    def test_system_or_file_never_dock_to_an_unrelated_game(self):
        self.w._request("sample.mp4")
        self.assertFalse(self.w._compact.isChecked())
        self.w._compact.click()
        self.bounds.assert_not_called()

    def test_cpu_only_status_keeps_same_worker_and_updates_selector(self):
        self.start()
        self.assertEqual(self.w._model.currentData(), "whisper")
        self.w._event(dict(type="status", stage="gpu_init", text="加载"))
        self.w._event(dict(type="status", stage="cpu_only", text="已切换至 CPU"))
        self.assertEqual(self.w._model.currentData(), "reazon")
        self.assertFalse(self.w._gpu_loading)
        self.assertEqual(self.w._state.text(), "已切换至 CPU")
        self.launch.assert_called_once()

    async def test_switch_only_changes_future_cues_and_works_in_both_directions(self):
        self.start()
        self.cue("前")
        self.assertTrue(self.w._translate.isEnabled())
        self.w._translate.click()
        self.api.translate_caption.assert_not_called()
        self.cue("今")
        await self.w._task
        self.w._translate.click()
        self.cue("後")
        self.assertTrue(self.w._translate.isEnabled())
        self.api.translate_caption.assert_awaited_once_with("今", [], game=True)
        self.assertEqual([c.zh for c in self.w._cues], ["", "你好", ""])
        self.assertEqual(self.w._history.rowCount(), 3)

    async def test_partial_keeps_late_previous_translation_but_never_generates_a_request(self):
        self.start()
        self.w._translate.click()
        self.cue("こんにちは")
        self.w._event(dict(type="partial", text="途中"))
        await self.w._task
        self.assertEqual(self.w._jp.text(), "途中")
        self.assertIn("上句", self.w._zh.text())
        self.assertIn("你好", self.w._zh.text())
        self.w._event(dict(type="partial", text="推敲中"))
        self.assertFalse(self.w._one.isEnabled())
        self.assertEqual(self.w._history.rowCount(), 1)
        self.assertNotIn("推敲中", as_srt(self.w._cues, True))
        self.w._event(dict(type="partial", text=""))
        self.assertEqual(self.w._jp.text(), "こんにちは")
        self.assertEqual(self.w._zh.text(), "你好")
        self.w._translate.click()
        self.w._event(dict(type="partial", text="次"))
        self.cue("次です")
        self.assertEqual(self.w._jp.text(), "次です")
        self.assertTrue(self.w._zh.isHidden())
        self.api.translate_caption.assert_awaited_once()

    async def test_shortcut_waits_for_current_draft_and_ignores_repeated_presses(self):
        self.start()
        self.cue("前")
        self.w._event(dict(type="partial", text="途"))
        self.w.translate_visible_caption()
        self.w.translate_visible_caption()
        self.w._event(dict(type="partial", text="途中"))
        self.assertEqual(self.w._one.text(), "待定稿")
        self.assertIsNone(self.w._task)
        self.cue("今の台詞")
        self.w.translate_visible_caption()
        await self.w._task
        self.w.translate_visible_caption()
        self.cue("次")
        self.assertIsNone(self.w._task)
        self.api.translate_caption.assert_awaited_once_with("今の台詞", [], game=True)
        self.api.review_voice.assert_not_called()
        self.assertEqual([c.zh for c in self.w._cues], ["", "你好", ""])
        self.assertFalse(self.w._translate.isChecked())

    async def test_shortcut_never_arms_a_future_sentence_or_sends_a_discarded_draft(self):
        self.start()
        self.w.translate_visible_caption()
        self.cue("前")
        self.w._preview("取消")
        self.w.translate_visible_caption()
        self.w._preview("")
        self.cue("次")
        self.assertIsNone(self.w._task)
        self.w._preview("聞き取り中")
        self.w.translate_visible_caption()
        self.w._stop.click()
        self.cue("停止")
        self.assertIsNone(self.w._task)
        self.api.translate_caption.assert_not_called()

    async def test_shortcut_only_translates_the_visible_current_line_and_never_opens_voice(self):
        self.start()
        self.cue("前")
        self.cue("今")
        self.w.hide()
        self.w.translate_visible_caption()
        self.assertFalse(self.w.isVisible())
        self.assertIsNone(self.w._task)
        self.w.show()
        self.w.translate_visible_caption()
        self.w.translate_visible_caption()
        await self.w._task
        self.api.translate_caption.assert_awaited_once_with("今", [], game=True)
        self.assertFalse(self.w._translate.isChecked())
        self.assertEqual(self.w._zh.text(), "你好")

    async def test_click_history_translates_only_explicit_row_during_live_listening(self):
        self.start()
        self.cue("一")
        self.cue("二")
        self.w._compact.click()
        table = self.w._history
        self.app.processEvents()
        for column in (1, 2):
            QTest.mouseClick(table.viewport(), Qt.MouseButton.LeftButton,
                             pos=table.visualItemRect(table.item(0, column)).center())
        self.assertIsNone(self.w._task)
        QTest.mouseClick(table.viewport(), Qt.MouseButton.LeftButton,
                         pos=table.visualItemRect(table.item(0, 3)).center())
        self.w._translate_one(0)
        self.assertEqual(table.item(0, 3).text(), "排队中")
        await self.w._task
        self.api.translate_caption.assert_awaited_once_with("一", [], game=True)
        self.assertEqual(self.w._cues, [Cue(0, 900, "一", "你好"), Cue(1000, 1900, "二")])
        self.assertFalse(self.w._translate.isChecked())
        self.assertEqual(self.w._jp.text(), "二")
        self.assertTrue(self.w._zh.isHidden())
        self.assertEqual(table.item(0, 3).text(), "已译")

    async def test_explicit_one_not_lost_to_backpressure_or_counted_against_auto_budget(self):
        self.start()
        self.cue("冒頭")
        self.w._one.click()
        self.w._one.click()
        self.w._translate.click()
        for i in range(8):
            self.cue(str(i))
        await self.w._task
        self.assertEqual([c.args[0] for c in self.api.translate_caption.await_args_list],
                         ["冒頭", "5", "6", "7"])
        self.assertEqual(self.w._remaining, self.w._limit.value() - 3)
        self.assertEqual(self.w._history.item(1, 3).text(), "翻译")

    async def test_failure_allows_retry_even_when_auto_is_off(self):
        self.api.translate_caption.side_effect = [RuntimeError("offline"), "重试"]
        self.start()
        self.cue("前")
        self.w._one.click()
        await self.w._task
        self.assertTrue(self.w._one.isEnabled())
        self.assertFalse(self.w._translate.isChecked())
        self.w._one.click()
        await self.w._task
        self.assertEqual(self.w._cues[0].zh, "重试")

    async def test_round_cap_pauses_auto_until_explicit_reenable(self):
        self.w._limit.setValue(1)
        self.start()
        self.w._translate.click()
        self.cue("一")
        await self.w._task
        self.assertFalse(self.w._translate.isChecked())
        self.cue("二")
        self.assertIsNone(self.w._task)
        self.w._translate.click()
        self.cue("三")
        await self.w._task
        self.assertEqual([c.args[0] for c in self.api.translate_caption.await_args_list], ["一", "三"])

    async def test_stop_or_target_change_fences_one_shot_even_with_auto_off(self):
        started = asyncio.Event()

        async def late(*args, **kwargs):
            started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                return "过时"
        self.api.translate_caption.side_effect = late
        self.start()
        self.cue("台詞")
        self.w._one.click()
        task = self.w._task
        await asyncio.wait_for(started.wait(), 2)
        self.target.return_value = (1456, 333333333)
        self.w.target_changed()
        await task
        self.assertIsNone(self.w._task)
        self.assertEqual(self.w._cues[0].zh, "")
        self.w._translate_one(0)
        self.assertFalse(self.w._one.isEnabled())
        self.assertIsNone(self.w._task)


if __name__ == "__main__":
    unittest.main()
