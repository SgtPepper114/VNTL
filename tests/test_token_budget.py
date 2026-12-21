"""Offline regressions for long-running manual screen translation."""
from types import SimpleNamespace as NS
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, Mock, patch

from config import Config
from context_manager import ContextManager
from summary_worker import BackgroundSummarizer
from translator import Translator


class TokenBudgetTests(IsolatedAsyncioTestCase):
    def setUp(self):
        self.ctx = ContextManager(10_000, 30)
        self.ctx.summary = "已读事实" * 2000
        for i in range(30):
            self.ctx.add_line(f"原文{i}", f"译文{i}")
        self.create = AsyncMock()
        client = NS(chat=NS(completions=NS(create=self.create)))
        with patch.object(Translator, "_build_client", return_value=client):
            self.tr = Translator(Config(game_notes="保留本名"), self.ctx)
        self.tr._log_call = Mock()

    def reply(self, reason, text="不能提交的半句"):
        self.create.return_value = NS(
            choices=[NS(message=NS(content=text), finish_reason=reason)],
            usage=NS(prompt_tokens=100, completion_tokens=54,
                     prompt_cache_hit_tokens=80, prompt_cache_miss_tokens=20),
        )

    def add(self, count):
        for _ in range(count):
            self.ctx.add_line("次", "下一句")

    async def test_structured_output_only_for_default_deepseek_update(self):
        self.ctx.summary = "### 1. 人物\n无\n### 2. 当前情境\n书店\n### 3. 已读剧情\n无\n### 4. 术语与译法\n无"
        self.add(24)
        self.reply("stop", '{"人物":null,"当前情境":"图书馆","已读剧情":null,"术语与译法":null}')
        self.assertTrue(await self.tr._summarize_context())
        self.assertEqual(self.create.await_args.kwargs["response_format"], {"type": "json_object"})
        self.add(24)
        self.tr._cfg.summarizer_system_prompt = "写成一段文字"
        self.reply("stop", "已读内容。")
        self.assertTrue(await self.tr._summarize_context())
        self.assertNotIn("response_format", self.create.await_args.kwargs)

    def test_batch_even_when_summary_alone_exceeds_threshold(self):
        for i in range(1, 13):
            self.add(1)
            self.assertEqual(self.ctx.needs_summarization(), i == 12)
            self.assertEqual(self.ctx.prepare_summarization().count, i)
        self.ctx.apply_summarization(self.ctx.summary)
        self.assertEqual(len(self.ctx.history), 30)
        self.add(1)
        self.assertFalse(self.ctx.needs_summarization())

    def test_large_eligible_page_bypasses_count_limit(self):
        self.ctx.history[0].jp = "長" * 4000
        self.add(1)
        self.assertTrue(self.ctx.needs_summarization())

    async def test_ocr_keeps_recent_cues_and_translation_uses_bounded_view(self):
        self.reply("stop", '{"japanese":"次","scene":"空地"}')
        await self.tr.read_screen("jpeg")
        request = self.create.await_args.kwargs["messages"]
        self.assertNotIn(self.ctx.summary, str(request))
        self.assertIn("原文20", str(request))
        self.assertNotIn("原文19", str(request))
        self.assertIn("保留本名", str(request))
        self.assertIn("base64,jpeg", str(request))
        self.reply("stop", "下一句")
        self.ctx.current_scene_description = "空地"
        await self.tr.translate("次")
        request = self.create.await_args.kwargs["messages"]
        self.assertIn("已读事实", str(request))
        self.assertNotIn(self.ctx.summary, str(request))
        self.assertNotIn("原文0", str(request))
        self.assertIn("原文29", str(request))
        self.assertEqual(len(self.ctx.summary), 8000)
        self.assertEqual(len(self.ctx.history), 31)
        self.assertIn("空地", str(request))

    async def test_truncation_preserves_memory_and_defers_until_next_batch(self):
        self.add(12)
        before = self.ctx.to_dict()
        self.reply("length")
        with self.assertLogs("translator", "INFO") as captured:
            self.assertFalse(await self.tr._summarize_context())
        log = " ".join(captured.output)
        self.assertIn("role=summary", log)
        self.assertIn("prompt=100 completion=54 cache_hit=80 cache_miss=20 finish=length", log)
        self.assertNotIn("不能提交的半句", log)
        self.assertEqual(self.ctx.to_dict(), before)
        self.add(11)
        self.assertFalse(self.ctx.needs_summarization())
        self.add(1)
        self.assertTrue(self.ctx.needs_summarization())

    async def test_default_deepseek_summary_output_ceiling(self):
        cfg = self.tr._cfg
        self.add(12)
        self.reply("length")
        for target, cap, prompt, expected in (
            (1500, 8192, "", 2250), (500, 8192, "", 1536),
            (1500, 1024, "", 1024), (1500, 8192, "自定", 8192),
        ):
            cfg.summary_max_tokens = target
            cfg.summarizer_max_tokens = cap
            cfg.summarizer_system_prompt = prompt
            with self.assertLogs("translator", "WARNING"):
                self.assertFalse(await self.tr._summarize_context())
            self.assertEqual(self.create.await_args.kwargs["max_tokens"], expected)

    async def test_manual_request_bypasses_deferred_retry(self):
        self.add(1)
        self.reply("length")
        worker = BackgroundSummarizer(self.tr, self.ctx, Mock())
        try:
            self.assertFalse(worker.request())
            self.assertTrue(worker.request(force=True))
            await worker._task
            self.reply("stop", "完整摘要")
            self.assertTrue(worker.request(force=True))
            await worker._task
            self.assertEqual(self.ctx.summary, "完整摘要")
            self.assertEqual(len(self.ctx.history), 30)
        finally:
            await worker.aclose()

    async def test_late_truncation_does_not_block_another_route(self):
        self.add(12)
        self.reply("length")

        def switch(**kwargs):
            self.ctx.load_from_dict(self.ctx.to_dict())
            return self.create.return_value

        self.create.side_effect = switch
        self.assertFalse(await self.tr._summarize_context())
        self.assertFalse(self.tr.last_compact_error)
        self.assertTrue(self.ctx.needs_summarization())

    async def test_anthropic_max_tokens_preserves_source(self):
        self.add(12)
        self.tr._cfg.summarizer_provider = "anthropic"
        self.tr._clients["anthropic"] = NS(messages=NS(create=AsyncMock(
            return_value=NS(stop_reason="max_tokens", content=[NS(type="text", text="半句")]))))
        before = self.ctx.to_dict()
        self.assertFalse(await self.tr._summarize_context())
        self.assertEqual(self.ctx.to_dict(), before)
        self.assertFalse(self.ctx.needs_summarization())
