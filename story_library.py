"""Atomic per-title saves, including a one-time, non-destructive legacy import."""
from __future__ import annotations

from dataclasses import asdict
from datetime import datetime
import hashlib
import json
import re
from pathlib import Path

from context_manager import ContextManager, DialogueLine


class StoryEditConflict(ValueError):
    """The editor's snapshot no longer describes the same memory."""


def _optional_text(value: str | None) -> str | None:
    if value is not None and not isinstance(value, str):
        raise ValueError("记忆内容必须是文本。")
    # Keep Markdown indentation and hard line breaks in non-empty text.
    return value if value and value.strip() else None


def save_context_file(context: ContextManager, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(context.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def path_for(directory: Path, title: str) -> Path:
    title = title.strip()
    # No path components or Windows device names can be supplied by game text.
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", title[:42]) or "未命名"
    digest = hashlib.sha256(title.encode("utf-8")).hexdigest()[:16]
    return directory / "作品" / f"记忆-{name}-{digest}.json"


def read_story(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict) or not ("history" in data or "summary" in data):
        raise ValueError("无效的剧情记忆文件")
    if not isinstance(data.get("history", []), list):
        raise ValueError("剧情记忆中的记录格式错误")
    return data


class StoryLibrary:
    def __init__(self, context: ContextManager, cfg, directory: Path):
        self.context = context
        self.directory = directory
        self.title = cfg.game_title
        path = path_for(directory, self.title)
        if path.exists():
            context.load_from_dict(read_story(path))
        elif cfg.memory_version < 2:
            for name in ("自动保存.json", "黄昏症候群_自动保存.json"):
                old = directory / name
                if old.exists():
                    context.load_from_dict(read_story(old))
                    self.save()
                    break
        cfg.memory_version = 2

    def save(self):
        save_context_file(self.context, path_for(self.directory, self.title))

    def _manual_path(self, path) -> Path:
        path = Path(path).resolve()
        if path.is_relative_to((self.directory / "作品").resolve()):
            raise ValueError("请在游戏设置中切换作品。自动存档目录不能用作手动导入或导出的目标。")
        return path

    def export(self, path):
        save_context_file(self.context, self._manual_path(path))

    def replace(self, path=None):
        """Validate an import before backing up the current route and committing."""
        self._commit(read_story(self._manual_path(path)) if path is not None else {})

    def _commit(self, data: dict) -> None:
        incoming = ContextManager()
        incoming.load_from_dict(data)
        target = path_for(self.directory, self.title)
        # A pending scene placeholder alone would produce an empty backup.
        if self.context.summary or self.context.summary_scene_description or self.context.to_dict()["history"]:
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
            save_context_file(self.context, self.directory / "备份" / f"{stamp}-{target.name}")
        save_context_file(incoming, target)
        self.context.load_from_dict(incoming.to_dict())

    def _check_epoch(self, epoch: int) -> None:
        if epoch != self.context.epoch:
            raise StoryEditConflict("作品或记忆已切换，请重新打开编辑窗口。")

    def edit_summary(self, epoch: int, old_summary: str | None, old_scene: str | None,
                     summary: str | None, scene: str | None) -> bool:
        self._check_epoch(epoch)
        if (old_summary, old_scene) != (self.context.summary, self.context.summary_scene_description):
            raise StoryEditConflict("剧情摘要已更新，请重新打开编辑窗口核对。")
        summary, scene = _optional_text(summary), _optional_text(scene)
        if (summary, scene) == (_optional_text(old_summary), _optional_text(old_scene)):
            return False
        data = self.context.to_dict()
        data.update(summary=summary, summary_scene_description=scene)
        self._commit(data)
        return True

    def edit_line(self, epoch: int, original: DialogueLine | None,
                  replacement: DialogueLine | None) -> bool:
        """Patch the latest saved fields by ID so other live changes survive."""
        self._check_epoch(epoch)
        data = self.context.to_dict()
        history = data["history"]
        current = None
        if original is not None:
            current = next((item for item in history if item["observation_id"] == original.observation_id
                            and item["revision"] == original.revision), None)
            if current is None or current["jp"] != original.jp:
                raise StoryEditConflict("该记录已更新或整理，请重新打开编辑窗口核对。")

        if replacement is None:
            if original is None:
                raise ValueError("请先选择要删除的记录。")
            if current != asdict(original):
                raise StoryEditConflict("该记录已有新内容，请核对后再删除。")
            history.remove(current)
        else:
            if not isinstance(replacement.jp, str) or not isinstance(replacement.en, str):
                raise ValueError("原文和译文必须是文本。")
            fields = dict(jp=_optional_text(replacement.jp) or "", en=_optional_text(replacement.en) or "",
                          scene_description=_optional_text(replacement.scene_description))
            # A translation or scene may arrive without bumping the source
            # revision. Keep it unless both writers changed that same field.
            if current is not None:
                for key in ("en", "scene_description"):
                    old = getattr(original, key)
                    if key == "en" and fields["jp"] != original.jp:
                        # A late translation belongs to the old source. Keep
                        # exactly the pair reviewed in the editor instead.
                        continue
                    if _optional_text(fields[key]) == _optional_text(old):
                        fields[key] = current[key]
                    elif current[key] != old and fields[key] != current[key]:
                        raise StoryEditConflict("译文或场景已更新，请重新打开编辑窗口核对。")
            if not fields["jp"] and fields["en"].strip():
                raise ValueError("填写译文时请一并填写日文原文。")
            if not fields["jp"] and not _optional_text(fields["scene_description"]):
                raise ValueError("请填写日文原文或场景描述。")
            if current is None:
                history.append(asdict(DialogueLine(**fields)))
            else:
                if all(current[key] == value for key, value in fields.items()):
                    return False
                current.update(fields, revision=current["revision"] + 1)
        self._commit(data)
        return True

    def switch(self, title: str):
        if title == self.title:
            return
        path = path_for(self.directory, title)
        data = read_story(path) if path.exists() else {}
        self.save()
        # load_from_dict validates before mutation and invalidates in-flight jobs.
        self.context.load_from_dict(data)
        self.title = title
