"""Explicit, short-lived single-cue speech review with no device or network access."""
from __future__ import annotations

import asyncio
import base64
import os
import unittest
from unittest.mock import AsyncMock, Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PyQt6.QtWidgets import QApplication

from voice_window import Cue, VoiceWindow, as_srt


# 750 ms of deterministic 16-bit, 16 kHz mono data. Use different bytes for
# neighboring rows so an accidental whole-buffer or off-by-one upload fails.
AUDIO = b"\x10\x02" * 12_000
OTHER = b"\x22\x01" * 12_000
PROPOSAL = ("おはようございます。", "早上好。")


class ClipReviewControls(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        cls.app.setQuitOnLastWindowClosed(False)

    def setUp(self):
        self.target = Mock(return_value=(777, 123456789))
        self.api = Mock(can_review_voice=True, review_voice=AsyncMock(return_value=PROPOSAL),
                        translate_caption=AsyncMock(return_value="普通翻译"), caption_batch_size=8)
        self.enterContext(patch("whisper_local.available", return_value=True))
        self.child = self.enterContext(patch("voice_window.QProcess")).return_value
        self.child.readAllStandardOutput.return_value = b""
        self.w = VoiceWindow(self.api, self.target)
        self.w.show()
        self.app.processEvents()

    def tearDown(self):
        if self.w._process is not None:
            self.w._finished(self.child, 0)
        self.w.shutdown()
        self.w.close()
        self.w.deleteLater()
        self.app.processEvents()

    async def until(self, ready):
        async with asyncio.timeout(2):
            while not ready():
                self.app.processEvents()
                await asyncio.sleep(0.005)

    def start(self, *, keep=True, scope="app", file=None):
        if keep:
            self.w._keep_audio.click()
            self.assertTrue(self.w._keep_audio.isChecked())
        if scope != "app":
            self.w._scope.setCurrentIndex(self.w._scope.findData(scope))
        if file:
            self.w._request(file)
        else:
            self.w._live.click()
        self.child.start.assert_called_once()
        if self.w._compact.isChecked():
            self.w._compact.click()
        self.app.processEvents()
        return self.child.start.call_args.args[1][1:]

    def cue(self, text="原文", pcm=AUDIO):
        t = len(self.w._cues) * 1000
        event = dict(type="cue", start=t, end=t + 750, text=text)
        if pcm is not None:
            event["audio"] = base64.b64encode(pcm).decode("ascii")
        self.w._event(event)

    def stop_listening(self):
        self.w._stop.click()
        self.w._event(dict(type="done"))
        self.w._finished(self.child, 0)
        self.app.processEvents()

    def select(self, row=0):
        self.w._history.selectRow(row)
        self.app.processEvents()

    def confirm_prompt(self, row=0):
        self.select(row)
        self.assertTrue(self.w._review_btn.isEnabled())
        self.w._review_btn.click()
        self.app.processEvents()
        self.assertTrue(self.w._review_accept.isVisible())
        self.assertTrue(self.w._review_cancel.isVisible())
        self.assertIn("原声", self.w._review_text.text())
        self.assertIn("计费", self.w._review_text.text())
        self.api.review_voice.assert_not_called()

    async def get_proposal(self):
        self.w._review_accept.click()
        await self.until(lambda: self.api.review_voice.await_count and self.w._review_accept.isEnabled())
        self.assertTrue(self.w._review_accept.isVisible())

    def test_default_never_requests_or_retains_pcm_even_if_worker_sends_it(self):
        self.assertFalse(self.w._keep_audio.isChecked())
        self.assertNotIn("--review-buffer", self.start(keep=False))
        self.cue()
        self.stop_listening()
        self.assertEqual(self.w._clips, {})
        self.assertEqual(self.w._cues, [Cue(0, 750, "原文")])
        self.select()
        self.assertFalse(self.w._review_btn.isEnabled())
        self.api.review_voice.assert_not_called()

    def test_opt_in_sends_only_selected_process_flag_after_model(self):
        self.assertEqual(self.start(), ["--model", "whisper", "--review-buffer",
                                        "--process", "777", "123456789"])
        self.assertFalse(self.w._keep_audio.isVisible() and self.w._keep_audio.isEnabled())
        self.cue()
        self.assertEqual(self.w._clips, {0: AUDIO})
        self.api.review_voice.assert_not_called()

    def test_system_audio_never_gets_buffer_flag_or_retains_unexpected_audio(self):
        args = self.start(scope="system")
        self.assertIn("--live", args)
        self.assertNotIn("--review-buffer", args)
        self.cue()
        self.stop_listening()
        self.assertFalse(self.w._clips)
        self.select()
        self.assertFalse(self.w._review_btn.isEnabled())
        self.api.review_voice.assert_not_called()

    def test_file_never_gets_buffer_flag_or_retains_unexpected_audio(self):
        args = self.start(file="字幕.mov")
        self.assertIn("--file", args)
        self.assertNotIn("--review-buffer", args)
        self.cue()
        self.stop_listening()
        self.assertFalse(self.w._clips)
        self.select()
        self.assertFalse(self.w._review_btn.isEnabled())
        self.api.review_voice.assert_not_called()

    def test_missing_api_configuration_cannot_submit(self):
        self.api.can_review_voice = False
        self.w._refresh()
        self.assertFalse(self.w._keep_audio.isVisible() and self.w._keep_audio.isEnabled())
        self.w._keep_audio.setChecked(True)  # A stale control must not bypass the configuration check.
        self.assertNotIn("--review-buffer", self.start(keep=False))
        self.cue()
        self.stop_listening()
        self.select()
        self.assertFalse(self.w._review_btn.isEnabled())
        self.api.review_voice.assert_not_called()

    def test_only_last_24_recordings_survive_but_all_text_is_exportable(self):
        self.start()
        for n in range(27):
            self.cue(f"台詞{n}", n.to_bytes(2, "little") * 12000)
        self.stop_listening()
        self.assertEqual(set(self.w._clips), set(range(3, 27)))
        self.assertEqual(self.w._clips[3], b"\x03\x00" * 12000)
        self.assertEqual(self.w._history.rowCount(), 27)
        self.select(1)
        self.assertFalse(self.w._review_btn.isEnabled())
        self.select(26)
        self.assertTrue(self.w._review_btn.isEnabled())
        exported = as_srt(self.w._cues, True)
        self.assertIn("台詞0\n", exported)
        self.assertIn("台詞26\n", exported)
        self.assertNotIn(base64.b64encode(self.w._clips[3]).decode(), exported)
        self.api.review_voice.assert_not_called()

    def test_audio_size_and_pcm_alignment_are_checked(self):
        self.start()
        self.cue("上限", bytes(320_000))
        self.assertEqual(len(self.w._clips[0]), 320_000)
        for audio in (bytes(320_002), bytes(23_999), b"", None):
            self.cue("別の台詞", audio)
        self.assertEqual(set(self.w._clips), {0})
        self.api.review_voice.assert_not_called()

    async def test_auto_mode_and_single_text_translation_do_not_review_audio(self):
        self.start()
        self.w._translate.click()
        self.cue("最初")
        await self.w._task
        self.w._translate.click()
        self.cue("次", OTHER)
        self.w._one.click()
        await self.w._task
        self.assertEqual(self.api.translate_caption.await_count, 2)
        self.assertEqual([c.args[0] for c in self.api.translate_caption.await_args_list], ["最初", "次"])
        self.assertEqual(self.w._clips, {0: AUDIO, 1: OTHER})
        self.api.review_voice.assert_not_called()

    async def test_two_confirmations_send_one_clip_then_replace_only_its_row(self):
        self.start()
        self.cue()
        self.cue("後の台詞", OTHER)
        self.stop_listening()
        self.confirm_prompt(0)
        await self.get_proposal()
        self.api.review_voice.assert_awaited_once_with(AUDIO)
        self.assertEqual(self.w._cues[0], Cue(0, 750, "原文"))
        self.w._review_accept.click()
        self.assertEqual(self.w._cues, [Cue(0, 750, *PROPOSAL), Cue(1000, 1750, "後の台詞")])
        self.assertEqual(self.w._history.item(0, 1).text(), PROPOSAL[0])
        self.assertEqual(self.w._history.item(0, 2).text(), PROPOSAL[1])
        self.assertEqual(self.w._translated, 1)
        self.assertEqual(self.w._jp.text(), "後の台詞")
        self.assertIn("00:00:00,000 --> 00:00:00,750\n" + "\n".join(PROPOSAL),
                      as_srt(self.w._cues, True))
        self.api.review_voice.assert_awaited_once_with(AUDIO)
        self.api.translate_caption.assert_not_called()

    async def test_reviewing_latest_translated_line_preserves_counts_and_updates_live_caption(self):
        self.start()
        self.w._translate.click()
        self.cue()
        await self.w._task
        self.stop_listening()
        self.confirm_prompt()
        await self.get_proposal()
        self.assertEqual(self.w._cues[0].zh, "普通翻译")
        self.w._review_accept.click()
        self.assertEqual(self.w._translated, 1)
        self.assertEqual((self.w._jp.text(), self.w._zh.text()), PROPOSAL)
        self.assertTrue(self.w._dirty)

    def test_cancelling_cost_prompt_does_not_send_anything(self):
        self.start()
        self.cue()
        self.stop_listening()
        self.confirm_prompt()
        self.w._review_cancel.click()
        self.assertFalse(self.w._review_accept.isVisible())
        self.assertEqual(self.w._cues, [Cue(0, 750, "原文")])
        self.api.review_voice.assert_not_called()

    async def test_rejecting_proposal_keeps_japanese_and_existing_translation(self):
        self.start()
        self.w._translate.click()
        self.cue()
        await self.w._task
        self.stop_listening()
        self.confirm_prompt()
        await self.get_proposal()
        self.w._review_cancel.click()
        self.assertEqual(self.w._cues, [Cue(0, 750, "原文", "普通翻译")])
        self.assertEqual(self.w._translated, 1)
        self.api.review_voice.assert_awaited_once_with(AUDIO)

    def test_profile_change_drops_audio_and_keeps_text(self):
        self.start()
        self.cue()
        self.stop_listening()
        self.w.stop()
        self.assertFalse(self.w._clips)
        self.assertEqual(self.w._cues, [Cue(0, 750, "原文")])
        self.select()
        self.assertFalse(self.w._review_btn.isEnabled())

    def test_pre_start_opt_in_never_transfers_to_another_game(self):
        self.w._keep_audio.click()
        self.assertTrue(self.w._keep_audio.isChecked())
        self.target.return_value = (888, 99999999)
        self.w.target_changed()
        self.assertFalse(self.w._keep_audio.isChecked())
        self.assertNotIn("--review-buffer", self.start(keep=False))

    def test_process_exit_without_overlay_signal_expires_all_clips(self):
        self.start()
        self.cue()
        self.target.return_value = None
        self.w._finished(self.child, 1)
        self.assertFalse(self.w._clips)
        self.assertEqual(self.w._cues, [Cue(0, 750, "原文")])
        self.api.review_voice.assert_not_called()

    def test_gpu_startup_retry_preserves_opt_in_only_for_same_process(self):
        self.start()
        self.w._event(dict(type="status", stage="gpu_init", text="加载"))
        self.w._finished(self.child, 1)
        self.assertEqual(self.child.start.call_count, 2)
        self.assertEqual(self.child.start.call_args.args[1][1:], ["--review-buffer", "--process", "777", "123456789"])
        self.cue()
        self.assertEqual(self.w._clips, {0: AUDIO})
        self.api.review_voice.assert_not_called()

    def test_changing_source_invalidates_buffer(self):
        self.start()
        self.cue()
        self.stop_listening()
        self.w._scope.setCurrentIndex(self.w._scope.findData("system"))
        self.assertFalse(self.w._clips)
        self.select()
        self.assertFalse(self.w._review_btn.isEnabled())
        self.api.review_voice.assert_not_called()

    def test_closing_window_clears_pcm_and_cannot_retain_late_worker_output(self):
        self.start()
        self.cue()
        self.w.close()
        self.assertFalse(self.w._clips)
        self.cue("遅延", OTHER)
        self.assertFalse(self.w._clips)
        self.api.review_voice.assert_not_called()

    def test_manually_corrected_japanese_is_protected(self):
        self.start()
        self.cue()
        self.stop_listening()
        self.w._history.item(0, 1).setText("校正した文")
        self.select()
        self.assertFalse(self.w._review_btn.isEnabled())
        self.assertEqual(self.w._cues[0].jp, "校正した文")
        self.api.review_voice.assert_not_called()

    def test_recheck_selected_process_before_spending_even_without_a_window_signal(self):
        self.start()
        self.cue()
        self.stop_listening()
        self.confirm_prompt()
        self.target.return_value = (777, 999999999)
        self.w._review_accept.click()
        self.assertFalse(self.w._review_accept.isVisible())
        self.api.review_voice.assert_not_called()

    def test_draft_never_enters_review_cache(self):
        self.start()
        self.w._event(dict(type="partial", text="未確定", audio=base64.b64encode(AUDIO).decode("ascii")))
        self.assertFalse(self.w._clips)
        self.assertFalse(self.w._cues)
        self.api.review_voice.assert_not_called()

    def test_eviction_closes_open_prompt_without_sending_another_clip(self):
        self.start()
        self.cue()
        self.confirm_prompt()
        for n in range(24):
            self.cue(str(n), OTHER)
        self.assertNotIn(0, self.w._clips)
        self.assertFalse(self.w._review_accept.isVisible())
        self.api.review_voice.assert_not_called()

    async def test_manual_correction_invalidates_unapplied_proposal(self):
        self.start()
        self.cue()
        self.stop_listening()
        self.confirm_prompt()
        await self.get_proposal()
        self.w._history.item(0, 2).setText("手动修改")
        self.assertFalse(self.w._review_accept.isVisible())
        self.assertEqual(self.w._cues[0], Cue(0, 750, "原文", "手动修改"))

    async def test_review_and_normal_translation_cannot_both_queue_for_same_row(self):
        self.start()
        self.cue()
        self.confirm_prompt()
        self.w._translate_one(0)
        self.assertIsNone(self.w._task)
        await self.get_proposal()
        self.api.translate_caption.assert_not_called()
        self.w._review_cancel.click()
        self.w._translate_one(0)
        await self.w._task
        self.api.translate_caption.assert_awaited_once()
        self.api.review_voice.assert_awaited_once_with(AUDIO)

    async def test_review_failure_preserves_original_text_and_never_retries_without_confirmation(self):
        self.api.review_voice.side_effect = RuntimeError("private provider error")
        self.start()
        self.cue()
        self.stop_listening()
        self.confirm_prompt()
        self.w._review_accept.click()
        await self.until(lambda: self.api.review_voice.await_count and self.w._review_task is None)
        self.assertNotIn("private provider error", self.w._review_text.text())
        self.w._review_cancel.click()
        self.assertEqual(self.w._cues, [Cue(0, 750, "原文")])
        self.api.review_voice.assert_awaited_once_with(AUDIO)

    async def check_late(self, switch_target):
        started, release, returned = asyncio.Event(), asyncio.Event(), asyncio.Event()

        async def late(pcm):
            started.set()
            try:
                await release.wait()
            except asyncio.CancelledError:
                pass
            returned.set()
            return PROPOSAL

        self.api.review_voice.side_effect = late
        self.start()
        self.cue()
        self.stop_listening()
        self.confirm_prompt()
        self.w._review_accept.click()
        await asyncio.wait_for(started.wait(), 2)
        self.assertFalse(self.w._review_accept.isEnabled())
        if switch_target:
            self.target.return_value = (777, 123456790)
            self.w.target_changed()
            self.assertFalse(self.w._clips)
        else:
            self.w._review_cancel.click()
        release.set()
        await asyncio.wait_for(returned.wait(), 2)
        self.app.processEvents()
        self.assertFalse(self.w._review_accept.isVisible())
        self.assertEqual(self.w._cues, [Cue(0, 750, "原文")])
        self.api.review_voice.assert_awaited_once_with(AUDIO)

    async def test_cancellation_fences_late_model_result(self):
        await self.check_late(switch_target=False)

    async def test_pid_reuse_fences_late_model_result_and_clears_clips(self):
        await self.check_late(switch_target=True)


if __name__ == "__main__":
    unittest.main()
