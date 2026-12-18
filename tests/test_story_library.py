"""Legacy imports and per-game state isolation in a disposable directory."""
import asyncio
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import AsyncMock, Mock, patch

import config
from config import Config
from context_manager import ContextManager, chapter_excerpt, recent_window
import main
import model_usage
from story_library import StoryLibrary, path_for
from translator import Translator


class StoryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.ctx = ContextManager(12000, 30)

    def test_auto_import_old_profile_then_switch_back_after_restart(self):
        old_path = self.dir / "自动保存.json"
        old = '{"summary":"旧角色","history":[{"jp":"一行目"}]}'
        old_path.write_text(old, encoding="utf8")
        cfg = Config(game_title="作品Ａ", memory_version=1)
        lib = StoryLibrary(self.ctx, cfg, self.dir)
        self.assertEqual(cfg.memory_version, 2)
        self.assertEqual(self.ctx.history[0].jp, "一行目")
        before = self.ctx.epoch
        lib.switch("作品Ｂ")
        self.assertGreater(self.ctx.epoch, before)
        self.assertIsNone(self.ctx.summary)
        self.assertFalse(self.ctx.history)
        self.ctx.add_line("二", "第二")
        lib.save()
        cfg.game_title = "作品Ｂ"
        other = ContextManager()
        reopened = StoryLibrary(other, cfg, self.dir)
        self.assertEqual(other.history[0].jp, "二")
        reopened.switch("作品Ａ")
        self.assertEqual(other.summary, "旧角色")
        self.assertEqual(old_path.read_text("utf8"), old)
        opened = ContextManager()
        StoryLibrary(opened, Config(game_title="作品Ｃ"), self.dir)
        self.assertIsNone(opened.summary)

    def test_invalid_other_route_does_not_mutate_current_session(self):
        lib = StoryLibrary(self.ctx, Config(game_title="A"), self.dir)
        self.ctx.add_line("旧", "旧")
        before = self.ctx.to_dict()
        lib.save()
        target = path_for(self.dir, "B")
        target.write_text('{"history":[{"jp":3}]}', encoding="utf8")
        with self.assertRaises(ValueError):
            lib.switch("B")
        self.assertEqual(self.ctx.to_dict(), before)
        self.assertEqual(lib.title, "A")
        self.assertEqual(target.read_text("utf8"), '{"history":[{"jp":3}]}')

    def test_names_cannot_escape_and_lookalikes_do_not_collide(self):
        names = ["..\\CON", "A/B", "A:B", "A_B", "", "NUL", "一" * 200, "一" * 199 + "二"]
        paths = {path_for(self.dir, title) for title in names}
        self.assertEqual(len(names), len(paths))
        self.assertTrue(all(p.parent == self.dir / "作品" for p in paths))

    def test_only_original_default_triple_migrates(self):
        path = self.dir / "config.json"
        data = dict(context_summarize_tokens=10000, context_min_recent_lines=30,
                    summary_max_tokens=5000, observation_enabled=False)
        with patch.object(config, "CONFIG_PATH", str(path)):
            for updates, expected in (({}, (12000, 1500)), ({"memory_version": 2}, (10000, 5000)),
                                      ({"summary_max_tokens": 2500}, (10000, 2500))):
                path.write_text(json.dumps(data | updates), encoding="utf8")
                cfg = config.load_config()
                self.assertEqual((cfg.context_summarize_tokens, cfg.summary_max_tokens), expected)
                self.assertFalse(cfg.observation_enabled)

    def test_protected_automatic_files_and_manual_restore_points(self):
        lib = StoryLibrary(self.ctx, Config(game_title="A"), self.dir)
        self.ctx.add_line("最初", "最先")
        lib.save()
        with self.assertRaises(ValueError):
            lib.export(path_for(self.dir, "B"))
        with self.assertRaises(ValueError):
            lib.replace(path_for(self.dir, "A"))
        self.assertEqual(self.ctx.history[0].jp, "最初")
        external = self.dir / "manual.json"
        lib.export(external)
        self.ctx.add_line("続く", "后续")
        lib.replace(external)
        self.assertEqual(len(self.ctx.history), 1)
        backups = list((self.dir / "备份").glob("*.json"))
        self.assertEqual(len(backups), 1)
        self.assertEqual(len(json.loads(backups[0].read_text("utf8"))["history"]), 2)
        lib.replace()
        self.assertEqual(len(self.ctx.history), 0)

    def test_invalid_config_stops_writes_and_bad_numeric_setting_is_local(self):
        path = self.dir / "config.json"
        with patch.object(config, "CONFIG_PATH", str(path)):
            path.write_text("{", encoding="utf8")
            with self.assertRaises(ValueError):
                config.load_config(strict=True)
            self.assertEqual(path.read_text("utf8"), "{")
            path.write_text(json.dumps(dict(game_title="图书馆", scene_change_threshold=[])), encoding="utf8")
            loaded = config.load_config(strict=True)
            self.assertEqual(loaded.game_title, "图书馆")
            self.assertEqual(loaded.scene_change_threshold, 5.)

    def test_chapter_sections_and_recent_scene_limits(self):
        summary = "\n".join(f"{i}. 标题{i}\n" + "事实" * 1500 for i in range(1, 5))
        excerpt = chapter_excerpt(summary)
        for i in range(1, 5):
            self.assertIn(f"标题{i}", excerpt)
        self.assertLessEqual(len(excerpt), 1800)
        uneven = "1. 人物\n" + "A" * 5000 + "最新角色\n2. 目前\n" + "B" * 500 + "新线索"
        excerpt = chapter_excerpt(uneven)
        self.assertIn("最新角色", excerpt)
        self.assertIn("B" * 500 + "新线索", excerpt)
        self.assertEqual(len(excerpt), 1800)
        for i in range(45):
            self.ctx.observe(f"台词{i}", f"场景{i}")
        lines = recent_window(self.ctx.history)
        self.assertEqual(len(lines), 12)
        self.assertEqual(sum(bool(l.scene_description) for l in lines), 2)
        self.assertEqual(self.ctx.history[-3].scene_description, "场景42")
        self.assertEqual(recent_window(self.ctx.history, budget=1), [])

    def test_usage_keeps_unknown_fields_and_handles_anthropic(self):
        counters = {}
        model_usage.record(counters, "voice", "openai", NS(), "stop")
        self.assertEqual(counters["openai", "voice"].measured, 0)
        usage = NS(input_tokens=20, output_tokens=9, cache_read_input_tokens=6, cache_creation_input_tokens=4)
        model_usage.record(counters, "summary", "anthropic", NS(usage=usage), "max_tokens")
        row = counters["anthropic", "summary"]
        self.assertEqual((row.prompt, row.hit, row.miss, row.truncated), (30, 6, 24, 1))


class RequestTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.cfg = Config(game_title="图书馆", glossary="星の栞 → 星笺\n星=星星\n書庫\t藏书室\n犬=>小狗")
        self.ctx = ContextManager(min_recent_lines=1)
        with patch.object(Translator, "_build_client", return_value=object()):
            self.tr = Translator(self.cfg, self.ctx)
        self.tr._log_call = Mock()
        self.tr._call = AsyncMock(return_value="星笺")

    async def test_terms_only_on_matching_source_and_old_summary(self):
        await self.tr.translate("星の栞")
        system = self.tr._call.await_args.args[2]
        self.assertIn("星笺", system)
        self.assertLess(system.index("星笺"), system.index("星星"))
        self.assertNotIn("小狗", system)
        self.ctx.summary = "書庫の旧訳"
        self.ctx.add_line("最近の文", "最近的句子")
        await self.tr._summarize_context()
        self.assertIn("藏书室", self.tr._call.await_args.args[2])

    async def test_voice_context_is_read_only_and_media_is_separate(self):
        self.ctx.summary = "旧剧情记忆"
        self.ctx.add_line("小鳥", "小鸟")
        before = self.ctx.to_dict()
        for game in (True, False):
            await self.tr.translate_caption("星の栞", [("本", "书")], game=game)
            call = self.tr._call.await_args
            self.assertEqual(call.kwargs["role"], "voice")
            self.assertEqual("星笺" in call.args[2], game)
            text = call.args[3][-1]["content"]
            self.assertEqual("旧剧情记忆" in text, game)
            self.assertEqual("小鳥" in text, game)
            self.assertIn("本 → 书", text)
            self.assertTrue(text.endswith("[TRANSLATE THIS:]\n星の栞"))
        self.assertEqual(self.ctx.to_dict(), before)
        self.tr._log_call.assert_not_called()

    async def test_identical_frame_reuses_result_but_retry_and_epoch_change_bypass(self):
        cfg = self.cfg
        cfg.deepseek_api_key = "placeholder"
        cfg.observation_enabled = False
        self.tr.read_screen = AsyncMock(return_value=("星の栞", "桌上"))
        overlay = Mock()
        done = asyncio.Event()
        overlay.set_busy.side_effect = lambda busy: None if busy else done.set()
        requests = asyncio.Queue()
        app = NS(clipboard=lambda: NS(text=lambda: ""))
        with patch.object(main, "QApplication", app), patch.object(
                main, "capture_game", AsyncMock(return_value="image")):
            task = asyncio.create_task(main.input_loop(
                self.tr, overlay, NS(is_attached=False), NS(generation=0), cfg,
                self.ctx, requests, Mock(), autosave=Mock()))
            try:
                for i, command in enumerate(["screen", "screen", "retry", "screen", "screen"]):
                    if i == 4:
                        self.ctx.invalidate_observations()
                    done.clear()
                    main.enqueue(requests, command, "星の栞" if command == "retry" else "")
                    await asyncio.wait_for(done.wait(), 2)
                self.assertEqual(self.tr.read_screen.await_count, 3)
                self.assertEqual(self.tr._call.await_count, 4)
                self.assertEqual(overlay.update_text.call_count, 5)
                self.assertEqual(len(self.ctx.history), 1)
            finally:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
