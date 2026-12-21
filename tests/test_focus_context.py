"""Manual prompt budgets and evidence selection, without live requests."""
from types import SimpleNamespace
import unittest

from compact_context import evidence
from context_manager import ContextManager


class FocusTests(unittest.TestCase):
    def setUp(self):
        self.cfg = SimpleNamespace(game_title="図書館", game_notes="保留编号", glossary="資料室→资料室")
        self.ctx = ContextManager()
        for i in range(6):
            self.ctx.current_scene_description = "图书馆，能看见柜台。"
            self.ctx.add_line(("資料室" if i == 1 else "新聞") + f"の記録は{i}件。", f"记录有{i}条。")
        self.ctx.summary = (
            "1. 人物\nミオ负责管理借书证。\n2. 当前情境\n两人仍在等管理员回来。"
            "\n3. 已读剧情\n資料室的大门已经锁上。\n"
            + "\n".join(f"ミオ曾负责{chr(0x4e00+i)}区的日常登记和临时借阅工作。" for i in range(55)))

    def test_focused_budget_retains_source_related_fact_scene_terms_and_recent_pairs(self):
        before = self.ctx.to_dict()
        fields, sent = evidence(self.cfg, self.ctx, "ミオ\n明日の朝、資料室に行こう。")
        self.assertIn("資料室的大门已经锁上。", fields["已读线索"])
        self.assertIn("两人仍在等管理员回来。", fields["已读线索"])
        self.assertLessEqual(len(fields["已读线索"]), 340)
        self.assertEqual([len(row) for row in fields["近期原文和旧译"]], [1, 2, 1, 2, 2, 2])
        self.assertEqual(fields["用户要求"], self.cfg.game_notes)
        self.assertEqual(sent, {"資料室": "资料室"})
        self.assertEqual(fields["场景参考"], self.ctx.history[-1].scene_description)
        self.assertEqual(before, self.ctx.to_dict())

    def test_unknown_short_or_ambiguous_readings_keep_bilingual_context(self):
        for query, reliable in [("", True), ("ミオ・ユキ\nううん。", True),
                                ("ミオ\nそれを明日の朝までに調べよう。", True),
                                ("明日の朝、資料室に行こう。", False)]:
            fields, _ = evidence(self.cfg, self.ctx, query, focus_hint=reliable)
            self.assertEqual([len(row) for row in fields["近期原文和旧译"]], [2] * 6)
            self.assertGreater(len(fields["已读线索"]), 340)

    def test_voice_has_no_scene_and_its_own_history_limits(self):
        fields, _ = evidence(self.cfg, self.ctx, "明日の朝、資料室に行こう。", voice=True)
        self.assertNotIn("场景参考", fields)
        self.assertEqual([len(row) for row in fields["近期原文和旧译"]], [2] * 3)
        self.assertLessEqual(len(fields["已读线索"]), 300)
