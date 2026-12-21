"""Offline checks for bounded, incremental four-section story memory."""
import json
import unittest
from unittest.mock import AsyncMock, Mock, patch

from config import Config
from context_manager import ContextManager
from summary_update import InvalidSummaryUpdate, check_numbered_ranges, merge_update, sections, update_base, validate_full
from summary_worker import BackgroundSummarizer
from translator import Translator, _TruncatedSummary


MEMORY = """### 1. 人物
ミオ：图书管理员。称レン为前辈。

### 2. 当前情境
两人在图书馆，门外的声音来源未确认。

### 3. 已读剧情
第23卷是否已查未知。

### 4. 术语与译法
星の栞→星笺"""

CHANGE = {
    "人物": None,
    "当前情境": "两人来到走廊，声源未确认。",
    "已读剧情": {"补充": "第25卷是否已查未知。"},
    "术语与译法": None,
}


def encoded(**overrides):
    return json.dumps({**CHANGE, **overrides}, ensure_ascii=False)


class NumberedRangeTests(unittest.TestCase):
    def test_range_cannot_use_an_unseen_volume_from_the_tail(self):
        ctx = ContextManager(100, 1)
        ctx.summary = "提议查第１巻至第２３巻。"
        ctx.add_line("第25巻も調べようか。", "要不要查第25卷？")
        ctx.add_line("第24巻", "第24卷")
        snapshot = ctx.prepare_summarization()
        for bad in ("第1至第25卷", "第1～25巻", "第23卷—第25卷"):
            with self.subTest(bad=bad), self.assertRaises(InvalidSummaryUpdate):
                check_numbered_ranges(snapshot, bad)
        check_numbered_ranges(snapshot, "第1至23卷、第25卷。编号0831。")
        check_numbered_ranges(snapshot, "第1章至第25章")

    def test_contiguous_ranges_and_large_endpoints_do_not_need_expansion(self):
        ctx = ContextManager(100, 1)
        ctx.summary = "第1～99999996章"
        ctx.add_line("第99999997章から第99999999章まで", "后续")
        ctx.add_line("保留", "保留")
        check_numbered_ranges(ctx.prepare_summarization(), "第1～99999999章")


class SummaryUpdateTests(unittest.TestCase):
    def test_structured_memory_requires_more_eligible_lines(self):
        ctx = ContextManager(12000, 30)
        ctx.summary = MEMORY
        for _ in range(30):
            ctx.add_line("旧", "旧")
        for i in range(1, 25):
            ctx.add_line("新" * 800 if i == 1 else "新", "新" * 8000 if i == 1 else "新")
            self.assertGreater(ctx.estimated_tokens, 12000)
            self.assertEqual(ctx.needs_summarization(), i == 24)
        self.assertEqual(ctx.prepare_summarization().count, 24)
        self.assertTrue(ctx.apply_summarization(MEMORY))
        self.assertFalse(ctx.needs_summarization())
        # Six short original records precede the long page in the protected tail.
        for _ in range(7):
            ctx.add_line("尾", "尾")
        self.assertTrue(ctx.needs_summarization())  # A very long page can trigger early.

    def test_legacy_long_and_ambiguous_memories_use_full_consolidation(self):
        for old in (None, "旧摘要", MEMORY.split("### 4.")[0], MEMORY + "\n" + "字" * 1600,
                    MEMORY + "\nミオ→美绪", MEMORY + "\n星の栞→旧错译",
                    MEMORY.replace("3. 已读剧情", "2. 当前情境"), "前言\n" + MEMORY):
            with self.subTest(old=(old or "")[:10]):
                self.assertIsNone(update_base(old, 1500))
        self.assertIsNone(update_base(MEMORY, len(MEMORY) - 1))
        self.assertEqual(update_base(MEMORY, 1500), sections(MEMORY))
        self.assertEqual(sections(MEMORY), sections(MEMORY.replace("### ", "").replace("\n", "\r\n")))

    def test_keep_add_and_revise_resolve_to_plain_markdown(self):
        patch_text = encoded(
            已读剧情={"补充": "第23卷是否已查未知。\n第25卷是否已查未知。\n第25卷是否已查未知。"},
            术语与译法={"修订": "星の栞→星之书签"},
        )
        merged = merge_update(sections(MEMORY), "```json\n" + patch_text + "\n```")
        saved = sections(merged)
        self.assertEqual(saved["人物"], sections(MEMORY)["人物"])
        self.assertEqual(saved["当前情境"], CHANGE["当前情境"])
        self.assertEqual(saved["已读剧情"], "第23卷是否已查未知。\n第25卷是否已查未知。")
        self.assertEqual(saved["术语与译法"], "星の栞→星之书签")
        self.assertNotIn("null", merged)
        self.assertEqual(update_base(merged, 1500), saved)

    def test_untrusted_patch_shape_and_unsafe_content_are_rejected(self):
        for invalid in (
            "", "{}", "[]", "null", MEMORY, encoded() + "说明", encoded()[:-1],
            encoded().replace('"人物": null', '"人物": null, "人物": null'),
            encoded().replace('"补充":', '"补充": "另一个", "补充":'),
            encoded(额外="多余"), encoded(人物="沿用"), encoded(当前情境=None), encoded(当前情境=" \n"),
            encoded(当前情境={"补充": "不是完整的新场景"}), encoded(已读剧情={"补充": 1}),
            encoded(已读剧情={"补充": "### 1. 人物\n插入伪标题"}), encoded(已读剧情={"删除": "旧事实"}),
            encoded(已读剧情={"补充": "新事件", "修订": "矛盾"}), encoded(术语与译法={"补充": "星の栞→错误"}),
            encoded(人物={"修订": "\ud800"}), encoded(人物={"补充": "\x00"}), encoded(当前情境="最新情境"),
        ):
            with self.subTest(response=repr(invalid)[:50]), self.assertRaises(InvalidSummaryUpdate):
                merge_update(sections(MEMORY), invalid)

    def test_full_summary_rejects_partial_headings_or_response_fragments(self):
        validate_full("旧版完整摘要。", "早先的纯文本。")
        validate_full(MEMORY, None)
        validate_full(MEMORY + "\n1. 卷数未知\n[判读不明] 不补字。", None)
        for invalid in (MEMORY.split("### 4.")[0], MEMORY + "\n### 4. 术语与译法\n重复",
                        "1. 人物\n提到一位管理员。", "```json\n{}", encoded(), "[{}]",
                        MEMORY.split("星の栞")[0], MEMORY + "\n```", "同上"):
            with self.subTest(response=invalid[:32]), self.assertRaises(InvalidSummaryUpdate):
                validate_full(invalid, None)


class IncrementalSummaryRequests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.ctx = ContextManager(12000, 1)
        self.ctx.summary = MEMORY
        self.ctx.observe("ミオ：まだなの？", "走廊有人。")
        self.ctx.observe("", "门外出现一盏灯。")
        self.ctx.add_line("最新の行", "最新的台词")
        self.cfg = Config(glossary="星の栞→星笺")
        with patch.object(Translator, "_build_client", return_value=object()):
            self.tr = Translator(self.cfg, self.ctx)
        self.tr._call = AsyncMock(return_value=encoded())
        self.tr._log_call = Mock()

    async def test_invented_bridge_preserves_summary_source_and_tail(self):
        self.ctx.add_line("第25巻だ。", "是第25卷。")
        self.ctx.add_line("第24巻", "保留的第24卷")
        original = self.ctx.to_dict()
        self.tr._call.return_value = encoded(当前情境="正在查第23至25卷。")
        with self.assertLogs("translator", "WARNING"):
            self.assertFalse(await self.tr._summarize_context())
        self.assertTrue(self.ctx.retrying_summary)
        self.assertEqual(self.ctx.to_dict(), original)

    async def test_default_request_keeps_the_full_prefix_and_latest_scene(self):
        self.assertTrue(await self.tr._summarize_context())
        self.tr._call.assert_awaited_once()
        system, msgs = self.tr._call.await_args.args[2:]
        self.assertIn("增量更新", system)
        self.assertTrue(self.tr._call.await_args.kwargs["json_object"])
        self.assertIn("字符串内换行用 \\n", system)
        self.assertIn("星笺", system)
        self.assertIn(MEMORY, msgs[0]["content"])
        self.assertIn("[JP] ミオ：まだなの？", msgs[0]["content"])
        self.assertIn("[Scene: 门外出现一盏灯。]", msgs[0]["content"])
        self.assertNotIn("最新の行", msgs[0]["content"])
        self.assertEqual(len(self.ctx.history), 1)
        clone = ContextManager()
        clone.load_from_dict(self.ctx.to_dict())
        self.assertEqual(clone.summary, merge_update(sections(MEMORY), encoded()))
        self.assertIn("门外出现一盏灯", clone.get_messages("次")[-1]["content"])
        self.assertEqual(self.tr._log_call.call_args.args[-1], encoded())

    async def test_only_adjacent_identical_scene_fields_are_elided(self):
        self.ctx.clear()
        scene = "图书馆，桌上摊着登记簿。"
        tag = f"[Scene: {scene}]"
        self.ctx.commit_manual("第一句", "译一", scene)
        self.ctx.commit_manual("第二句\n" + tag, "译二\n" + tag, scene)
        self.ctx.observe("第三句", scene)  # JP only
        self.ctx.observe("", scene)
        self.ctx.observe("   ", scene)
        self.ctx.observe("第四句", scene)
        self.ctx.observe("第五句", None)
        self.ctx.observe("第六句", scene)
        self.ctx.observe("第七句", scene + " ")
        self.ctx.observe("第八句", "灯灭了。")
        self.ctx.observe("第九句", scene)
        self.ctx.add_line("受保护原文", "受保护译文")
        before = self.ctx.to_dict()
        self.tr._call.return_value = MEMORY
        self.assertTrue(await self.tr._summarize_context())
        prompt = self.tr._call.await_args.args[3][0]["content"]
        self.assertIn("省略重复标注", prompt)
        self.assertIn(f"{tag}\n[JP] 第一句\n[ZH] 译一\n[JP] 第二句\n{tag}\n[ZH] 译二\n{tag}\n"
                      f"[JP] 第三句\n{tag}\n{tag}\n{tag}\n[JP] 第四句\n[JP] 第五句\n"
                      f"{tag}\n[JP] 第六句\n[Scene: {scene} ]\n[JP] 第七句\n[Scene: 灯灭了。]\n"
                      f"[JP] 第八句\n{tag}\n[JP] 第九句", prompt)
        self.assertNotIn("受保护", prompt)
        self.assertEqual(self.ctx.to_dict()["history"], before["history"][-1:])

        for provider, custom in (("google", ""), ("deepseek", "自定")):
            self.ctx.load_from_dict(before)
            self.cfg.summarizer_provider = provider
            self.cfg.summarizer_system_prompt = custom
            expected = self.ctx.build_summarization_messages()
            self.assertTrue(await self.tr._summarize_context())
            self.assertEqual(self.tr._call.await_args.args[3], expected)

    async def test_invalid_update_preserves_history_and_forced_retry_is_full(self):
        before = self.ctx.to_dict()
        self.tr._call.return_value = encoded(当前情境=None)
        with self.assertLogs("translator", "WARNING"):
            self.assertFalse(await self.tr._summarize_context())
        self.assertEqual(self.ctx.to_dict(), before)
        self.assertTrue(self.tr.last_compact_error)
        self.assertTrue(self.ctx.retrying_summary)
        self.tr._call.assert_awaited_once()
        self.tr._call.return_value = MEMORY
        worker = BackgroundSummarizer(self.tr, self.ctx, Mock())
        try:
            self.assertFalse(worker.request())
            self.assertTrue(worker.request(force=True))
            await worker._task
        finally:
            await worker.aclose()
        self.assertNotIn("增量更新", self.tr._call.await_args.args[2])
        self.assertFalse(self.ctx.retrying_summary)
        self.assertEqual(len(self.ctx.history), 1)

    async def test_invalid_full_summary_cannot_consume_a_legacy_save(self):
        self.ctx.summary = "旧记忆" * 3000
        original = self.ctx.to_dict()
        self.tr._call.return_value = MEMORY.split("### 4.")[0]
        with self.assertLogs("translator", "WARNING"):
            self.assertFalse(await self.tr._summarize_context())
        self.assertIn(original["summary"], self.tr._call.await_args.args[3][0]["content"])
        self.assertEqual(self.ctx.to_dict(), original)

    async def test_truncated_update_keeps_original_records(self):
        original = self.ctx.to_dict()
        self.tr._call.side_effect = _TruncatedSummary()
        with self.assertLogs("translator", "WARNING"):
            self.assertFalse(await self.tr._summarize_context())
        self.assertEqual(self.ctx.to_dict(), original)
        self.assertTrue(self.ctx.retrying_summary)

    async def test_concurrent_change_prevents_merge(self):
        async def edit(*args, **kwargs):
            self.ctx.summary = "用户已修改。"
            return encoded()

        self.tr._call.side_effect = edit
        self.assertFalse(await self.tr._summarize_context())
        self.assertEqual(self.ctx.summary, "用户已修改。")
        self.assertEqual(len(self.ctx.history), 3)

    async def test_custom_format_does_not_opt_into_default_delta_or_validation(self):
        self.cfg.summarizer_system_prompt = "输出自定义 JSON"
        response = '{"摘要":"个人格式"}'
        self.tr._call.return_value = response
        self.assertTrue(await self.tr._summarize_context())
        self.assertTrue(self.tr._call.await_args.args[2].startswith(self.cfg.summarizer_system_prompt))
        self.assertEqual(self.ctx.summary, response)
