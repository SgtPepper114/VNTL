"""Offline editing of disposable per-game memory, including concurrent completions."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from context_manager import ContextManager, DialogueLine
from story_library import StoryEditConflict, StoryLibrary, path_for, read_story


class StoryEditTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.directory = Path(folder.name)
        self.cfg = SimpleNamespace(game_title="书店", memory_version=2)
        self.ctx = ContextManager(min_recent_lines=1)
        self.lib = StoryLibrary(self.ctx, self.cfg, self.directory)
        self.path = path_for(self.directory, self.cfg.game_title)

    def backups(self):
        return sorted((self.directory / "备份").glob("*.json"))

    def assert_persisted(self):
        reopened = ContextManager()
        StoryLibrary(reopened, self.cfg, self.directory)
        self.assertEqual(reopened.to_dict(), self.ctx.to_dict())
        self.assertEqual(reopened.estimated_tokens, self.ctx.estimated_tokens)

    def test_summary_markdown_and_fallback_scene_can_be_cleared_independently(self):
        summary = "  **人物**  \n北村是店员。\n"
        self.ctx.observe("")  # Empty, in-flight scene placeholder.
        self.assertTrue(self.lib.edit_summary(self.ctx.epoch, None, None, summary, "收银台"))
        self.assertEqual(self.ctx.summary, summary)
        self.assertEqual(self.backups(), [])
        self.assert_persisted()
        self.lib.edit_summary(self.ctx.epoch, summary, "收银台", "  ", "收银台")
        self.assertIsNone(self.ctx.summary)
        self.assertIn("收银台", self.ctx.get_messages("次は？")[-1]["content"])
        self.assert_persisted()
        self.lib.edit_summary(self.ctx.epoch, None, "收银台", summary, "")
        self.assertIsNone(self.ctx.summary_scene_description)
        self.assertNotIn("收银台", self.ctx.get_messages("次は？")[-1]["content"])
        self.assertEqual(read_story(self.backups()[-1])["summary_scene_description"], "收银台")
        self.assert_persisted()

    def test_edit_by_id_keeps_newer_records_and_merges_async_fields(self):
        first = self.ctx.observe("次は？")
        original = replace(self.ctx.observe("次は？"))
        epoch = self.ctx.epoch
        self.ctx.commit_translation(first.observation_id, first.revision, "接下来呢？")
        self.ctx.attach_scene(original.observation_id, original.revision, "门口")
        last = self.ctx.observe("またね。")
        snapshot = self.ctx.prepare_summarization()
        before = self.ctx.to_dict()
        edited = DialogueLine("次の人は？", "下一位呢？", observation_id="ignored", revision=777)
        self.assertTrue(self.lib.edit_line(epoch, original, edited))
        self.assertEqual(self.ctx.history, [
            first, replace(original, jp=edited.jp, en=edited.en, scene_description="门口", revision=2), last])
        self.assertEqual(read_story(self.backups()[0]), before)
        self.assertGreater(self.ctx.epoch, epoch)
        self.assertFalse(self.ctx.commit_translation(original.observation_id, original.revision, "迟到的旧译"))
        self.assertFalse(self.ctx.apply_summarization("过期的摘要", snapshot))
        self.assertIn("下一位呢？", str(self.ctx.get_messages("はい。")))
        self.assert_persisted()

    def test_late_translation_is_not_paired_with_corrected_source(self):
        original = replace(self.ctx.observe("雨だ。"))
        self.ctx.commit_translation(original.observation_id, original.revision, "下雨了。")
        self.ctx.attach_scene(original.observation_id, original.revision, "窗边")
        self.lib.edit_line(self.ctx.epoch, original, DialogueLine("雪だ。"))
        self.assertEqual(self.ctx.history, [replace(original, jp="雪だ。", scene_description="窗边", revision=2)])
        self.assert_persisted()

    def test_append_and_delete_then_restore_backup(self):
        draft = DialogueLine("", scene_description="窗外下雨", observation_id="forged", revision=77)
        self.lib.edit_line(self.ctx.epoch, None, draft)
        scene = self.ctx.history[0]
        self.assertNotEqual(scene.observation_id, draft.observation_id)
        self.assertEqual(scene.revision, 1)
        self.lib.edit_line(self.ctx.epoch, None, DialogueLine("雨だ。"))
        original = replace(self.ctx.history[-1])
        self.ctx.commit_translation(original.observation_id, original.revision, "下雨了。")
        self.lib.edit_line(self.ctx.epoch, original, replace(original, scene_description="门外"))
        self.assertEqual(self.ctx.history[-1].en, "下雨了。")
        before = self.ctx.to_dict()
        self.assertTrue(self.lib.edit_line(self.ctx.epoch, scene, None))
        self.assertEqual(self.ctx.history, [replace(original, en="下雨了。", scene_description="门外", revision=2)])
        self.assert_persisted()
        self.lib.replace(self.backups()[-1])
        self.assertEqual(self.ctx.to_dict(), before)

    def test_conflicting_edits_and_deletion_do_not_overwrite_new_content(self):
        original = replace(self.ctx.observe("本だ。"))
        epoch = self.ctx.epoch
        self.ctx.commit_translation(original.observation_id, original.revision, "是书。")
        self.ctx.attach_scene(original.observation_id, original.revision, "桌面")
        before = self.ctx.to_dict()
        for draft in (None, replace(original, en="别的译文"), replace(original, scene_description="门口")):
            with self.subTest(draft=draft), self.assertRaises(StoryEditConflict):
                self.lib.edit_line(epoch, original, draft)
        self.assertEqual(self.ctx.to_dict(), before)
        self.ctx.observe("本だよ。", replace_id=original.observation_id)
        with self.assertRaises(StoryEditConflict):
            self.lib.edit_line(epoch, original, original)
        self.ctx.observe("雪だ。")
        self.assertTrue(self.ctx.apply_summarization("整理后的摘要"))
        with self.assertRaises(StoryEditConflict):
            self.lib.edit_summary(epoch, None, None, "旧草稿", "")
        with self.assertRaises(StoryEditConflict):
            self.lib.edit_line(epoch, original, None)
        self.assertEqual(self.ctx.summary, "整理后的摘要")
        self.assertFalse(self.path.exists())
        self.assertEqual(self.backups(), [])

    def test_switch_invalidates_even_an_editor_for_empty_memory(self):
        epoch = self.ctx.epoch
        self.lib.switch("另一作品")
        with self.assertRaises(StoryEditConflict):
            self.lib.edit_summary(epoch, None, None, "旧作摘要", "")
        with self.assertRaises(StoryEditConflict):
            self.lib.edit_line(epoch, None, DialogueLine("旧作"))
        self.assertFalse(path_for(self.directory, self.lib.title).exists())

    def test_invalid_or_unmodified_input_never_writes_or_interrupts_background_work(self):
        original = replace(self.ctx.observe("窓", ""))
        epoch = self.ctx.epoch
        self.assertFalse(self.lib.edit_line(epoch, original, DialogueLine("窓")))
        self.assertFalse(self.lib.edit_summary(epoch, None, None, "", " "))
        self.ctx.summary = ""
        self.assertFalse(self.lib.edit_summary(epoch, "", None, "", ""))
        for draft in (None, DialogueLine(" ", " ", "\n"), DialogueLine("", "无原文", "场景")):
            with self.subTest(draft=draft), self.assertRaises(ValueError):
                self.lib.edit_line(epoch, None, draft)
        self.assertEqual(self.ctx.epoch, epoch)
        self.assertEqual(self.ctx.history, [original])
        self.assertFalse(self.path.exists())
        self.assertEqual(self.backups(), [])

    def test_backup_and_target_failures_keep_live_context_and_save(self):
        original = self.ctx.observe("本だ。")
        self.lib.save()
        before, epoch = self.ctx.to_dict(), self.ctx.epoch
        replace_file = Path.replace

        for failing_directory in ("备份", "作品"):
            def fail_one_write(source, target):
                if target.parent.name == failing_directory:
                    raise PermissionError()
                return replace_file(source, target)

            with self.subTest(failing_directory=failing_directory), patch.object(Path, "replace", fail_one_write):
                with self.assertRaises(PermissionError):
                    self.lib.edit_line(epoch, original, None)
                self.assertEqual(self.ctx.to_dict(), before)
                self.assertEqual(read_story(self.path), before)
                self.assertEqual(self.ctx.epoch, epoch)
