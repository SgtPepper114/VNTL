"""Network-free coverage for manual image routing, extraction and compact context."""
import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import AsyncMock, Mock, patch

from PIL import Image

import main
from compact_context import select_facts, terms_for
from config import Config
from context_manager import ContextManager, DialogueLine
from local_ocr import OCRResult
from manual_reader import ManualReader, Frame, _only_text_changed
from story_library import StoryLibrary
from translator import Translator


def make_frame(jp="ミオ：返して。", confirmed=False):
    return Frame(Image.new("RGB", (640, 360)), OCRResult(jp, .95, ((23, 240, 245, 277),)), confirmed)


def reply(jp="ミオ：返して。", zh="ミオ：还给我。"):
    return json.dumps({"japanese": jp, "scene": "图书馆", "chinese": zh})


class EvidenceTests(unittest.TestCase):
    def test_preserves_relevant_names_and_events_without_inventing_ranges(self):
        detail = "美春には双子の姉がいる。"
        old = "\n".join(f"第{i}天在书架查阅第{i}册借阅记录。" for i in range(400))
        facts = select_facts("1. 人物\n" + detail + "\n2. 当前情境\n在旧书店等人。\n3. 旧事\n" + old,
                             "美春：お姉ちゃん？", 100)
        self.assertIn(detail, facts)
        self.assertIn("在旧书店等人。", facts)
        self.assertEqual(facts.count("借阅记录"), 1)
        self.assertLessEqual(len(facts), 100)
        self.assertNotIn("第0天", facts)

    def test_long_terms_take_precedence_and_are_never_sent_unmatched(self):
        self.assertEqual(list(terms_for("東=东\n東の書庫→东藏书室\n犬→小狗", "東の書庫")), ["東の書庫", "東"])

    def test_same_scene_requires_unchanged_background_and_valid_horizontal_boxes(self):
        a, b = make_frame(), make_frame()
        b.image.putpixel((40, 260), (4, 54, 77))
        self.assertTrue(_only_text_changed(a, b))
        b.image.putpixel((323, 122), (0, 1, 0))
        self.assertFalse(_only_text_changed(a, b))
        b = Frame(a.image, OCRResult("字幕", .98, ((42, 71, 179, 116),)))
        self.assertFalse(_only_text_changed(a, b))
        self.assertFalse(_only_text_changed(a, Frame(a.image, OCRResult("字幕", .98, ()))))


class ManualFlowTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.cfg = Config(observation_enabled=False, deepseek_api_key="dummy", game_title="図書館")
        self.ctx = ContextManager()
        with patch.object(Translator, "_build_client", return_value=Mock()):
            self.tr = Translator(self.cfg, self.ctx)
        self.tr._log_call = Mock()
        self.tr._call = AsyncMock(return_value=reply())
        self.tr.read_screen = AsyncMock(return_value=("戻る", "入口"))
        self.inspect = AsyncMock(return_value=make_frame())
        self.reader = ManualReader(self.cfg, self.ctx, self.tr, self.inspect)

    async def read(self):
        return await self.reader.read("JPEG", lambda: True)

    async def test_single_call_and_static_next_page_then_vision_refresh(self):
        jp, scene, zh = await self.read()
        self.assertEqual((jp, scene, zh), ("ミオ：返して。", "图书馆", "ミオ：还给我。"))
        self.assertFalse(self.ctx.history)
        self.ctx.commit_manual(jp, zh, scene)
        self.inspect.return_value = make_frame("ミオ：ありがとう。", True)
        self.tr._call.return_value = "ミオ：谢谢。"
        self.assertEqual(await self.read(), ("ミオ：ありがとう。", scene, "ミオ：谢谢。"))
        self.assertNotIn("image_url", str(self.tr._call.await_args))
        self.tr._call.return_value = reply()
        await self.read()
        self.assertEqual([c.kwargs["role"] for c in self.tr._call.await_args_list],
                         ["screen_translation", "translation", "screen_translation"])

    async def test_short_confident_candidate_never_overrides_visual_result(self):
        self.inspect.return_value = make_frame("田中：明日は休日。")
        jp, _, _ = await self.read()
        self.assertIn("田中：明日は休日。", str(self.tr._call.await_args))
        self.assertEqual(jp, "ミオ：返して。")
        self.assertIsNone(self.reader.previous)
        self.inspect.return_value = make_frame("田中" * 81)
        await self.read()
        self.assertNotIn("本地识字候选", str(self.tr._call.await_args))
        self.inspect.return_value = Frame(Image.new("RGB", (640, 360)),
                                          OCRResult("田中：明日は休日。", .91, ()))
        await self.read()
        self.assertNotIn("田中：明日は休日。", str(self.tr._call.await_args))

    async def test_empty_response_does_not_create_dialogue(self):
        self.tr._call.return_value = reply("", "幻觉")
        self.assertEqual(await self.read(), ("", "图书馆", None))
        self.assertIsNone(self.reader.previous)

    async def test_invalid_combined_result_falls_back_once(self):
        self.tr._call.return_value = '{"japanese":"一","japanese":"二","scene":"x","chinese":"一"}'
        with self.assertLogs("manual_reader", "WARNING") as records:
            self.assertEqual(await self.read(), ("戻る", "入口", None))
        self.assertIn("duplicate", records.output[0])
        self.assertNotIn("japanese", records.output[0])
        self.tr.read_screen.assert_awaited_once()
        self.assertEqual(self.tr._call.await_count, 1)

    async def test_stale_screen_never_triggers_fallback_or_history_write(self):
        self.tr._call.return_value = "not JSON"
        current = Mock(side_effect=[True, False])
        self.assertEqual(await self.reader.read("image", current), ("", "", None))
        self.tr.read_screen.assert_not_called()
        self.assertFalse(self.ctx.history)

    async def test_dictionary_miss_and_missing_options_get_text_only_repair(self):
        self.cfg.glossary = "書庫→藏书室\n試合→比赛"
        self.inspect.side_effect = RuntimeError("OCR disabled")
        self.tr._call.side_effect = [reply("書庫", "书库"), "藏书室", reply("進む\n戻る", "前进"), "前进\n返回"]
        self.assertEqual((await self.read())[2], "藏书室")
        args = self.tr._call.await_args
        self.assertIn("藏书室", str(args))
        self.assertNotIn("比赛", str(args))
        self.assertNotIn("image_url", str(args))
        self.assertEqual((await self.read())[2], "前进\n返回")

    async def test_profile_and_provider_constraints_preserve_split_path(self):
        for key, value in (("translator_system_prompt", "Prompt"), ("descriptor_model", "other"),
                           ("manual_reader", "separate"), ("descriptor_provider", "ollama")):
            with patch.object(self.cfg, key, value):
                self.assertEqual(await self.read(), ("戻る", "入口", None))
        self.tr._call.assert_not_called()
        self.inspect.assert_not_called()

    async def test_ocr_disagreement_and_epoch_change_cannot_seed_reuse(self):
        self.inspect.return_value = make_frame("違う")
        await self.read()
        self.assertIsNone(self.reader.previous)
        self.inspect.return_value = make_frame()
        jp, scene, zh = await self.read()
        self.ctx.commit_manual(jp, zh, scene)
        self.ctx.invalidate_observations()
        await self.read()
        self.inspect.assert_awaited_with("JPEG", None)

    async def test_real_input_loop_commits_once_and_reuses_exact_frame(self):
        requests = asyncio.Queue()
        overlay = Mock()
        done = asyncio.Event()
        overlay.set_busy.side_effect = lambda busy: None if busy else done.set()
        autosave = Mock()
        with patch.object(main, "QApplication", NS(clipboard=lambda: NS(text=lambda: ""))), \
                patch.object(main, "capture_game", AsyncMock(return_value="jpeg")):
            task = asyncio.create_task(main.input_loop(
                self.tr, overlay, NS(is_attached=False), NS(generation=1), self.cfg, self.ctx,
                requests, Mock(), autosave=autosave, manual=self.reader))
            try:
                for _ in range(2):
                    done.clear()
                    main.enqueue(requests, "screen")
                    await asyncio.wait_for(done.wait(), 2)
            finally:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
        self.tr._call.assert_awaited_once()
        autosave.assert_called_once()
        self.assertEqual(len(self.ctx.history), 1)
        self.assertEqual(self.ctx.history[0].scene_description, "图书馆")
        self.assertEqual(self.ctx.history[0].en, "ミオ：还给我。")

    async def test_same_frame_after_edit_reuses_correction_until_explicit_retry(self):
        requests = asyncio.Queue()
        overlay, done = Mock(), asyncio.Event()
        overlay.set_busy.side_effect = lambda busy: None if busy else done.set()

        async def trigger(command="screen", text=""):
            done.clear()
            main.enqueue(requests, command, text)
            await asyncio.wait_for(done.wait(), 2)

        with TemporaryDirectory() as tmp, \
                patch.object(main, "QApplication", NS(clipboard=lambda: NS(text=lambda: ""))), \
                patch.object(main, "capture_game", AsyncMock(return_value="same jpeg")):
            lib = StoryLibrary(self.ctx, self.cfg, Path(tmp))
            task = asyncio.create_task(main.input_loop(
                self.tr, overlay, NS(is_attached=False), NS(generation=1), self.cfg, self.ctx,
                requests, Mock(), autosave=lib.save, manual=self.reader))
            try:
                await trigger()
                lib.edit_line(self.ctx.epoch, self.ctx.history[-1], DialogueLine("返してよ。", "还给我呀。"))
                self.reader.memory_edited()
                await trigger()
                overlay.update_text.assert_called_with("返してよ。", "还给我呀。", replace_last=True)
                self.tr._call.assert_awaited_once()
                lib.edit_line(self.ctx.epoch, self.ctx.history[-1], DialogueLine("返してよ！"))
                self.reader.memory_edited()
                self.tr._call.return_value = "还给我！"
                await trigger()
                self.assertEqual(self.tr._call.await_count, 2)
                self.assertEqual(self.ctx.history[-1].jp, "返してよ！")
                self.assertEqual(self.ctx.history[-1].en, "还给我！")
                self.assertEqual(len(self.ctx.history), 1)
                self.tr._call.return_value = "快还给我！"
                await trigger("retry", "返してよ！")
                self.assertEqual(self.ctx.history[-1].en, "快还给我！")
                self.assertEqual(self.tr._call.await_count, 3)
            finally:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    async def test_failed_joint_request_retries_capture_and_keeps_previous_translation(self):
        self.ctx.add_line("前", "上一页")
        self.tr._call.side_effect = RuntimeError("offline")
        requests = asyncio.Queue()
        overlay = Mock()
        done = asyncio.Event()
        overlay.set_busy.side_effect = lambda busy: None if busy else done.set()
        with patch.object(main, "QApplication", NS(clipboard=lambda: NS(text=lambda: ""))), \
                patch.object(main, "capture_game", AsyncMock(return_value="jpeg")):
            task = asyncio.create_task(main.input_loop(
                self.tr, overlay, NS(is_attached=False), NS(generation=1), self.cfg, self.ctx,
                requests, Mock(), autosave=Mock(), manual=self.reader))
            try:
                main.enqueue(requests, "screen")
                await asyncio.wait_for(done.wait(), 2)
            finally:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
        overlay.hide_retry_button.assert_called_once()
        overlay.show_retry_button.call_args.args[0]()
        self.assertEqual(requests.get_nowait(), ("screen", ""))
        self.assertEqual([line.en for line in self.ctx.history], ["上一页"])

    async def test_voice_batch_has_strict_numbering_and_no_game_evidence_for_files(self):
        self.tr._call.return_value = '[[1,"前进"],[2,"返回"]]'
        answer = await self.tr.translate_captions(["進む", "戻る"], [], game=False)
        self.assertEqual(answer, ["前进", "返回"])
        self.assertNotIn(self.cfg.game_title, str(self.tr._call.await_args))
        for invalid in ('[[1,"前进"]]', '[[2,"返回"],[1,"前进"]]', '[[1,"前进"],[2," "]]'):
            self.tr._call.return_value = invalid
            with self.assertRaises(ValueError):
                await self.tr.translate_captions(["進む", "戻る"], [], game=True)
        self.assertFalse(self.ctx.history)
        self.tr._log_call.assert_not_called()
        self.cfg.translator_system_prompt = "自定义单句译法"
        self.assertEqual(self.tr.caption_batch_size, 1)
