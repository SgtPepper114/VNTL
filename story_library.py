"""Atomic per-title saves, including a one-time, non-destructive legacy import."""
from __future__ import annotations

from datetime import datetime
import hashlib
import json
import re
from pathlib import Path

from context_manager import ContextManager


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
        incoming = ContextManager()
        if path is not None:
            incoming.load_from_dict(read_story(self._manual_path(path)))
        target = path_for(self.directory, self.title)
        if self.context.history or self.context.summary:
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
            save_context_file(self.context, self.directory / "备份" / f"{stamp}-{target.name}")
        save_context_file(incoming, target)
        self.context.load_from_dict(incoming.to_dict())

    def switch(self, title: str):
        if title == self.title:
            return
        path = path_for(self.directory, title)
        data = read_story(path) if path.exists() else {}
        self.save()
        # load_from_dict validates before mutation and invalidates in-flight jobs.
        self.context.load_from_dict(data)
        self.title = title
