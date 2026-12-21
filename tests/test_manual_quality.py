"""Simulated model replies only. No dialogue, keys or images from a game."""
import json
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock

from PIL import Image

from config import Config
from context_manager import ContextManager, DialogueLine
from local_ocr import OCRResult
from manual_quality import review
from manual_reader import Frame, ManualReader
from translator import Translator


def check(jp, zh, **kwargs):
    params = dict(scene="书架前", terms={}, notes="", history=[])
    return review(jp, zh, **(params | kwargs))


class LocalQualityTests(unittest.TestCase):
    def test_repeated_speaker_preserves_name_but_not_an_old_alias(self):
        prior = DialogueLine("ミオ\n帰ろう。", "米奥\n回去吧。")
        result = check("ミオ\nいいえ、ミオも行きます。", "美绪\n不，米奥也去。", history=[prior])
        self.assertEqual(result.text, "ミオ\n不，米奥也去。")
        self.assertFalse(result.issues)

    def test_clearly_marked_names_and_delimiters(self):
        for jp, zh, expected in (
            ("ユキ・レン\nありがとう。", "雪·莲\n谢谢。", "ユキ・レン\n谢谢。"),
            ("Dr.ロイ\n聞いて。", "Dr.洛伊\n听我说。", "Dr.ロイ\n听我说。"),
            ("ミオ：行こう", "美绪:走吧", "ミオ：走吧"),
            ("優子\n「いい？」", "优子\n「可以吗？」", "優子\n「可以吗？」"),
            ("ミオ・ユキ\nどうした？", "美绪·雪：怎么了？", "ミオ・ユキ\n怎么了？"),
        ):
            with self.subTest(jp=jp):
                result = check(jp, zh)
                self.assertEqual(result.text, expected)
                self.assertFalse(result.issues)

    def test_do_not_guess_at_choices_menu_titles_prose_or_missing_slots(self):
        for jp, zh, scene in (
            ("セーブ：保存しますか？", "保存：要保存吗？", ""),
            ("ミオ\n「進みますか？」", "美绪\n「前进吗？」", "菜单上有多个按钮"),
            ("キャラクター\n1.選びますか？\n2.戻る", "角色\n1.选择吗？\n2.返回", ""),
            ("アリス\nあの子はどこ？", "爱丽丝\n那女孩在哪？", ""),
            ("ミオ\n探しているの？", "米奥\n你在找吗？", "书架前"),
            ("彼女は\n「帰ろう」と言った。", "她\n「回去吧」她说。", ""),
            ("彼女は\n「帰ろう」と言った。", "她\n说了声「回去吧」。", ""),
            ("ミオ・ユキ\n今日は\nどうしたの？", "为什么\n今天这样？", ""),
            ("ミオ・ユキ\nこんにちは。", "你好。", ""),
            ("ミオは待っている。", "美绪在等。", ""),
        ):
            with self.subTest(jp=jp):
                self.assertEqual(check(jp, zh, scene=scene).text, zh)
        previous = [DialogueLine("ミオ\n帰ろう。", "ミオ\n回去吧。")]
        self.assertEqual(check("ミオ\n本当なの？", "你真的\n这样想吗？", history=previous).text,
                         "你真的\n这样想吗？")

    def test_explicit_alias_overrides_default_and_does_not_replace_body(self):
        result = check("ミオ\n帰ろう。", "美绪\n回去吧。", terms={"ミオ": "小米"}, sent={})
        self.assertEqual(result.text, "小米\n回去吧。")
        self.assertFalse(result.issues)
        self.assertIn("unsent", check("ミオ\nミオだよ。", "美绪\n我是小米。",
                                     terms={"ミオ": "小米"}, sent={}).issues)

    def test_user_instructions_and_partial_glossary_override_default(self):
        jp, zh = "ミオ・ユキ\n帰ろう。", "米奥·雪\n回去吧。"
        self.assertEqual(check(jp, zh, notes="姓名改用官方中文译名").text, zh)
        self.assertEqual(check(jp, zh, terms={"ユキ": "雪"}).text, zh)
        result = check(jp, zh, terms={"ユキ": "小雪", "ミオ・ユキ": "米奥·雪"})
        self.assertFalse(result.issues)

    def test_explicit_preservation_with_previous_label_and_scoped_exception(self):
        previous = [DialogueLine("レン：行こう。", "レン：走吧。")]
        jp, zh = "レン：ここで待つ？", "莲：在这里等吗？"
        for notes in ("游戏角色名保留日语，现实人物按通用译名。", "游戏内人名保留日文原样。"):
            self.assertEqual(check(jp, zh, notes=notes, history=previous).text, "レン：在这里等吗？")
        for notes in ("不要让人名保留日文", "角色名保留日文，但レン译成莲", "姓名改成中文"):
            self.assertEqual(check(jp, zh, notes=notes, history=previous).text, zh)

    def test_line_restore_needs_matching_punctuation_in_order(self):
        self.assertEqual(check("ミオ\nいい？\n帰ろう。", "ミオ\n可以吗?回去吧。").text,
                         "ミオ\n可以吗?\n回去吧。")
        self.assertEqual(check("はい、\n行きます。\nいい？", "好，我去。可以吗？").text,
                         "好，\n我去。\n可以吗？")
        for jp, zh in (
            ("一緒に\n行こう。", "一起走吧。"),
            ("ここは？\nいいよ。", "这里。可以吗？"),
            ("選ぶ\n戻る", "选择返回"),
            ("はい。\n進む。\n戻る。", "是。\n\n返回。"),
            ("①行く？\n②戻る？", "①走吗？②回去吗？"),
        ):
            with self.subTest(jp=jp):
                result = check(jp, zh)
                self.assertEqual(result.text, zh)
                self.assertIn("lines", result.issues)

    def test_uncertainty_markers_are_counted(self):
        self.assertIn("unclear", check("[判读不明]と[判读不明]。", "[辨认不清]和另一个。").issues)


class ManualRepairTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.cfg = Config(game_title="图书馆")
        self.ctx = ContextManager()
        self.call = AsyncMock()
        translator = SimpleNamespace(_call=self.call, _image_content=Mock(return_value={}),
                                     _parse_screen_result=Translator._parse_screen_result)
        self.inspect = AsyncMock(return_value=None)
        self.reader = ManualReader(self.cfg, self.ctx, translator, self.inspect)

    async def read(self, jp, zh, retry=None):
        self.call.side_effect = [json.dumps(dict(japanese=jp, chinese=zh, scene="书架前")), retry]
        return (await self.reader.read("IMAGE", lambda: True))[2]

    async def test_local_format_and_label_fix_saves_second_request(self):
        self.cfg.glossary = "ミオ→美绪"
        zh = await self.read("ミオ\nはい。\n行こう。", "ミオ\n好。走吧。")
        self.assertEqual(zh, "美绪\n好。\n走吧。")
        self.assertEqual(self.call.await_count, 1)

    async def test_repair_rechecks_names_and_leaves_no_dialogue_in_logs(self):
        with self.assertLogs("manual_reader", level="INFO") as logs:
            zh = await self.read("ミオ・ユキ\n急いで\n行こう。", "美绪·雪\n快走吧。", "美绪·雪\n快点\n走吧。")
        self.assertEqual(zh, "ミオ・ユキ\n快点\n走吧。")
        self.assertEqual(self.call.await_count, 2)
        self.assertIn("3 行", self.call.await_args.args[2])
        self.assertIn("lines", str(logs.output))
        self.assertNotIn("ミオ", str(logs.output))
        self.assertNotIn("美绪", str(logs.output))

    async def test_failed_second_attempt_never_spends_a_third_request(self):
        with self.assertLogs("manual_reader", level="INFO") as logs:
            zh = await self.read("はい。\n[判读不明]", "是，[辨认不清]", "是。\n绝对。")
        self.assertEqual(zh, "是，[辨认不清]")
        self.assertIn("unresolved", str(logs.output))
        self.assertEqual(self.call.await_count, 2)
        self.assertFalse(self.ctx.history)

    async def test_retry_that_loses_more_rows_does_not_replace_the_first_attempt(self):
        zh = await self.read("選ぶ\n戻る\n続ける", "选择\n返回", "选择")
        self.assertEqual(zh, "选择\n返回")
        self.assertEqual(self.call.await_count, 2)

    async def test_do_not_return_empty_response_to_trigger_another_model(self):
        with self.assertRaises(RuntimeError):
            await self.read("待って。", "", "  ")
        self.assertEqual(self.call.await_count, 2)

    async def test_confirmed_text_only_screen_is_checked_too(self):
        frame = Frame(Image.new("RGB", (320, 180)), OCRResult("ミオ：急いで。", .99, ()), True)
        self.ctx.commit_manual("ミオ：行こう。", "ミオ：走吧。", "书架前")
        self.reader.previous = self.ctx.epoch, "ミオ：行こう。", "书架前", frame
        self.inspect.return_value = frame
        self.call.return_value = "米奥：快点。"
        jp, scene, zh = await self.reader.read("IMAGE", lambda: True)
        self.assertEqual((jp, scene, zh), ("ミオ：急いで。", "书架前", "ミオ：快点。"))
        self.assertEqual(self.call.await_count, 1)
        self.assertEqual(self.call.await_args.kwargs["role"], "translation")
