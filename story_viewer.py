"""Preview and edit the current work's story without mutating live drafts."""
from __future__ import annotations

from dataclasses import replace

from PyQt6.QtCore import Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QKeySequence, QShortcut
from PyQt6.QtWidgets import (
    QApplication, QHBoxLayout, QLabel, QPlainTextEdit, QPushButton,
    QScrollArea, QTabWidget, QTextEdit, QVBoxLayout, QWidget,
)

from config import OverlayConfig
from context_manager import DialogueLine
from ruby_label import RubyLabel
from story_library import StoryLibrary


_STYLE = """
    QWidget#memory { background: #171922; color: #e2e7f3; }
    QTabWidget::pane { border: 0; }
    QTabBar::tab { color: #b3bed4; padding: 10px 14px; border-bottom: 2px solid transparent; }
    QTabBar::tab:selected { color: #ffffff; border-color: #8adfd1; }
    QLabel { color: #c3cde0; }
    QLabel#heading { color: #f0f4ff; font-size: 17px; font-weight: 600; }
    QLabel#notice { color: #8adfd1; padding: 4px; }
    QPlainTextEdit { background: #202432; color: #f0f4ff; border: 1px solid #384158;
        border-radius: 5px; padding: 5px; selection-background-color: #435980; }
    QPlainTextEdit:focus { border-color: #8adfd1; }
    QPushButton { background: #2b3245; color: #dce5f7; padding: 6px 13px;
        border: 1px solid transparent; border-radius: 5px; }
    QPushButton:hover { background: #37435e; }
    QPushButton:focus { border-color: #a7baf2; }
    QPushButton#primary { background: #88dfce; color: #102826; font-weight: 600; }
    QPushButton#primary:hover { background: #a0ebdd; }
    QPushButton#danger { color: #ffadad; }
    QPushButton#danger:hover { background: #572e39; }
"""


class StoryEditor(QWidget):
    """One plain-text draft, independent of incoming translations and summary updates."""

    finished = pyqtSignal(bool)

    def __init__(self, stories: StoryLibrary, is_busy, *, summary=False, line=None):
        super().__init__()
        self._stories = stories
        self._is_busy = is_busy
        ctx = stories.context
        self._epoch = ctx.epoch
        self._original = replace(line) if line else None
        self._summary = summary
        self._confirming = False
        self._fields = {}
        layout = QVBoxLayout(self)
        layout.setSpacing(9)
        layout.setContentsMargins(10, 10, 10, 10)
        heading = QLabel("编辑剧情摘要" if summary else "编辑近期记录" if line else "添加近期记录")
        heading.setObjectName("heading")
        layout.addWidget(heading)

        def field(label, value, placeholder, stretch=1):
            edit = QPlainTextEdit()
            edit.setAccessibleName(label)
            edit.setTabChangesFocus(True)
            edit.setPlainText(value or "")
            edit.setPlaceholderText(placeholder)
            edit.setMinimumHeight(54)
            font = edit.font()
            font.setPointSize(11)
            edit.setFont(font)
            layout.addWidget(QLabel(label))
            layout.addWidget(edit, stretch)
            # Qt normalizes line separators and some spaces on import. A save
            # of a different field must leave the untouched source verbatim.
            self._fields[edit] = (edit.toPlainText(), value or "")
            return edit

        if summary:
            self._base = ctx.summary, ctx.summary_scene_description
            self.summary = field("剧情摘要", ctx.summary, "输入已读剧情、人物关系或术语，支持 Markdown。", 4)
            self.scene = field("摘要中的最后场景", ctx.summary_scene_description,
                               "近期记录没有场景时，可用这里的描述作为参考。")
        else:
            self.jp = field("日文原文", line.jp if line else "", "只记录场景时，原文和译文都留空。")
            self.zh = field("中文译文", line.en if line else "", "暂时不填可保留为待译原文。")
            self.scene = field("场景描述", line.scene_description if line else "", "可选，记录画面中的线索。")

        self.message = QLabel("保存前会自动备份本作品已有的记忆。")
        self.message.setTextFormat(Qt.TextFormat.PlainText)
        self.message.setWordWrap(True)
        layout.addWidget(self.message)
        actions = QHBoxLayout()
        layout.addLayout(actions)
        if line:
            self.delete = QPushButton("删除这条")
            self.delete.setObjectName("danger")
            self.delete.clicked.connect(self._delete)
            actions.addWidget(self.delete)
        actions.addStretch()
        self.cancel = QPushButton("取消")
        self.cancel.clicked.connect(self._cancel)
        actions.addWidget(self.cancel)
        self.save = QPushButton("保存")
        self.save.setObjectName("primary")
        self.save.setToolTip("保存到当前作品 (Ctrl+S)")
        self.save.clicked.connect(self._save)
        actions.addWidget(self.save)
        QShortcut(QKeySequence.StandardKey.Save, self, self._save)
        QShortcut(QKeySequence(Qt.Key.Key_Escape), self, self._cancel)
        self.setFocusProxy(next(iter(self._fields)))

    def _value(self, field):
        initial, raw = self._fields[field]
        text = field.toPlainText()
        return raw if text == initial else text

    def can_close(self):
        if any(field.toPlainText() != initial for field, (initial, _) in self._fields.items()):
            self._warn("还有未保存的修改。请保存，或点“取消”放弃修改。")
            return False
        return True

    def _warn(self, text):
        self.message.setStyleSheet("color: #ffbc98;")
        self.message.setText(text)

    def _delete(self):
        if self._confirming:
            self._save(deleting=True)
            return
        self._confirming = True
        self._warn("确定删除整条记录？原文、译文和场景都会移除。")
        self.delete.setText("确认删除")
        self.save.hide()
        self.cancel.setText("返回编辑")
        for field in self._fields:
            field.setReadOnly(True)
        self.cancel.setFocus()

    def _cancel(self):
        if not self._confirming:
            self.finished.emit(False)
            return
        self._confirming = False
        self.delete.setText("删除这条")
        self.save.show()
        self.cancel.setText("取消")
        self.message.setStyleSheet("")
        self.message.setText("保存前会自动备份本作品已有的记忆。")
        for field in self._fields:
            field.setReadOnly(False)
        self.setFocus()

    def _save(self, *, deleting=False):
        if self._confirming != deleting:
            return
        if self._is_busy():
            self._warn("当前台词正在翻译，请等翻译结束后再保存。")
            return
        try:
            if self._summary:
                changed = self._stories.edit_summary(
                    self._epoch, *self._base, self._value(self.summary), self._value(self.scene))
            else:
                updated = None if deleting else DialogueLine(
                    self._value(self.jp), self._value(self.zh), self._value(self.scene))
                changed = self._stories.edit_line(self._epoch, self._original, updated)
        except OSError:
            self._warn("无法写入记忆或备份。已保留草稿，请检查磁盘空间和目录权限后重试。")
            return
        except ValueError as exc:
            self._warn(str(exc))
            return
        self.finished.emit(changed)


class ContextViewerWindow(QWidget):
    """
    Tabbed window showing stored story memory before request budgeting:
    - Summary tab: the compressed story/character reference produced by the summarizer.
    - History tab: recent Japanese and Chinese lines with visual cues.
    """

    def __init__(self, ov_cfg: OverlayConfig, parent=None, *, stories: StoryLibrary | None = None,
                 on_edited=None, is_busy=lambda: False) -> None:
        super().__init__(parent, Qt.WindowType.Window | Qt.WindowType.WindowStaysOnTopHint)
        self.setWindowTitle("剧情记忆")
        self.setObjectName("memory")
        self.setStyleSheet(_STYLE)
        self.resize(560, 620)
        self._stories = stories
        self._on_edited = on_edited
        self._is_busy = is_busy
        self._editor: StoryEditor | None = None
        self.copied_in_editor = False
        QApplication.clipboard().dataChanged.connect(self._clipboard_changed)
        self._ov_cfg = ov_cfg
        self._history_entries: list[tuple[QLabel | None, RubyLabel, QLabel]] = []
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 4, 8, 8)

        self._tabs = QTabWidget(self)
        layout.addWidget(self._tabs)

        # --- Summary tab ---
        summary_widget = QWidget()
        summary_layout = QVBoxLayout(summary_widget)
        summary_layout.setContentsMargins(0, 0, 0, 0)
        self._summary_edit = QTextEdit()
        self._summary_edit.setReadOnly(True)
        self._summary_edit.document().setDocumentMargin(12)
        self._summary_edit.setPlaceholderText(
            "还没有剧情摘要。\n\n"
            "近期记录达到阈值后会自动在后台整理，也可以右键选择“整理剧情摘要”。"
        )
        summary_layout.addWidget(self._summary_edit)
        self._summary_scene = QTextEdit()
        self._summary_scene.setReadOnly(True)
        self._summary_scene.setMaximumHeight(92)
        self._summary_scene.setStyleSheet("background: #202432; color: #becce2; border: 0; padding: 6px;")
        self._summary_scene.hide()
        summary_layout.addWidget(self._summary_scene)
        self._tabs.addTab(summary_widget, "剧情摘要")

        # --- History tab ---
        history_widget = QWidget()
        history_layout = QVBoxLayout(history_widget)
        history_layout.setContentsMargins(0, 0, 0, 0)
        self._history_scroll = QScrollArea()
        self._history_scroll.setWidgetResizable(True)
        self._history_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._history_container = QWidget()
        self._history_inner = QVBoxLayout(self._history_container)
        self._history_inner.setContentsMargins(10, 8, 10, 8)
        self._history_inner.setSpacing(2)
        self._history_inner.addStretch()
        self._history_scroll.setWidget(self._history_container)
        history_layout.addWidget(self._history_scroll)
        self._tabs.addTab(history_widget, "近期记录")

        if self._stories is not None:
            self._action = QPushButton("编辑摘要")
            self._action.clicked.connect(self._edit_tab)
            self._tabs.setCornerWidget(self._action)
            self._tabs.currentChanged.connect(
                lambda index: self._action.setText("添加记录" if index else "编辑摘要"))
        self._notice = QLabel("已保存到当前作品")
        self._notice.setObjectName("notice")
        self._notice.hide()
        layout.addWidget(self._notice)
        self._notice_timer = QTimer(self)
        self._notice_timer.setSingleShot(True)
        self._notice_timer.timeout.connect(self._notice.hide)
        self._apply_style()

    @property
    def editing(self):
        return self._editor is not None

    def _clipboard_changed(self):
        # The input loop may next poll only after the editor has closed.
        self.copied_in_editor = self.editing

    def refresh(self):
        if self._stories is not None and not self.editing:
            ctx = self._stories.context
            self.set_summary(ctx.summary)
            self.set_history(ctx.history)

    def _edit_tab(self):
        self._edit(summary=self._tabs.currentIndex() == 0)

    def _edit(self, *, summary=False, line=None):
        if self.editing:
            return
        self._notice.hide()
        self._tabs.hide()
        self._editor = StoryEditor(self._stories, self._is_busy, summary=summary, line=line)
        self.layout().addWidget(self._editor)
        self._editor.finished.connect(self._finish)
        self._editor.show()
        self._editor.setFocus()

    def _finish(self, changed):
        editor, self._editor = self._editor, None
        editor.hide()
        editor.deleteLater()
        if changed and self._on_edited:
            self._on_edited(editor._original)
        self.refresh()
        self._tabs.show()
        if changed:
            self._notice.show()
            self._notice_timer.start(2400)
            if self._tabs.currentIndex() == 1 and editor._original is None:
                bar = self._history_scroll.verticalScrollBar()
                QTimer.singleShot(0, lambda: bar.setValue(bar.maximum()))

    def closeEvent(self, event):
        if self.editing:
            # A second click on Σ should not silently throw away a draft.
            if not self._editor.can_close():
                event.ignore()
                self.raise_()
                return
            self._finish(False)
        super().closeEvent(event)

    def _apply_style(self) -> None:
        ov = self._ov_cfg
        r, g, b, a = ov.bg_color
        er, eg, eb, ea = ov.en_color
        bg_css = f"rgba({r},{g},{b},{a})"
        en_css = f"rgba({er},{eg},{eb},{ea})"
        self._summary_edit.setStyleSheet(
            f"QTextEdit {{"
            f"  background: {bg_css};"
            f"  color: {en_css};"
            f"  font-family: '{ov.en_font_family}';"
            f"  font-size: {ov.en_font_size}pt;"
            f"  border: none;"
            f"}}"
        )
        self._history_scroll.setStyleSheet(
            f"QScrollArea {{ background: {bg_css}; border: none; }}"
        )
        self._history_container.setObjectName("records")
        self._history_container.setStyleSheet(f"QWidget#records {{background: {bg_css};}}")
        for scene_lbl, jp_lbl, en_lbl in self._history_entries:
            self._style_entry(scene_lbl, jp_lbl, en_lbl)

    def _style_entry(
        self,
        scene_lbl: QLabel | None,
        jp_lbl: RubyLabel,
        en_lbl: QLabel,
    ) -> None:
        ov = self._ov_cfg
        jp_lbl.setFuriganaEnabled(ov.jp_furigana_enabled)
        if scene_lbl is not None:
            jr, jg, jb, ja = ov.jp_color
            er, eg, eb, ea = ov.en_color
            scene_size = max(8, int(ov.en_font_size * 0.85))
            scene_lbl.setStyleSheet(
                f"color: rgba({(jr+er)//2},{(jg+eg)//2},{(jb+eb)//2},{(ja+ea)//2});"
                f" font-style: italic;"
                f" font-family: '{ov.en_font_family}'; font-size: {scene_size}pt;"
            )
        jr, jg, jb, ja = ov.jp_color
        jp_lbl.setStyleSheet(
            f"color: rgba({jr},{jg},{jb},{ja});"
            f" font-family: '{ov.jp_font_family}'; font-size: {ov.en_font_size}pt;"
        )
        er, eg, eb, ea = ov.en_color
        en_lbl.setStyleSheet(
            f"color: rgba({er},{eg},{eb},{ea});"
            f" font-family: '{ov.en_font_family}'; font-size: {ov.en_font_size}pt;"
        )

    def set_summary(self, text: str | None) -> None:
        if self._stories is not None:
            title = f"剧情记忆 · {self._stories.title or '未命名'}"
            if self.windowTitle() != title:
                self._notice.hide()
                self.setWindowTitle(title)
            scene = self._stories.context.summary_scene_description
            self._summary_scene.setPlainText(f"摘要中的最后场景　{scene}" if scene else "")
            self._summary_scene.setVisible(bool(scene))
        if text == getattr(self, "_rendered_summary", None):
            return
        self._rendered_summary = text
        if text:
            self._summary_edit.setMarkdown(text)
        else:
            self._summary_edit.clear()

    def set_history(self, lines: list[DialogueLine]) -> None:
        # Empty slots reserve a place for an in-flight scene request.
        lines = [line for line in lines if line.jp or line.en or line.scene_description]
        self._tabs.setTabText(1, f"近期记录 ({len(lines)})")
        while self._history_inner.count() > 1:
            row = self._history_inner.takeAt(0).widget()
            row.hide()
            row.deleteLater()
        self._history_entries.clear()
        if not lines:
            empty = QLabel("还没有近期记录。可添加台词或场景。")
            self._history_inner.insertWidget(0, empty)

        for i, line in enumerate(lines):
            row = QWidget(self._history_container)
            row.setObjectName("record")
            row.setStyleSheet("QWidget#record {border-bottom: 1px solid #343745;}")
            content = QHBoxLayout(row)
            content.setContentsMargins(0, 8, 0, 10)
            body = QVBoxLayout()
            body.setSpacing(3)
            content.addLayout(body, 1)
            if self._stories is not None:
                edit = QPushButton("编辑")
                edit.setAccessibleName(f"编辑第 {i + 1} 条记录")
                edit.clicked.connect(lambda checked=False, entry=line: self._edit(line=entry))
                content.addWidget(edit, 0, Qt.AlignmentFlag.AlignTop)
            self._history_inner.insertWidget(i, row)

            _selectable = (
                Qt.TextInteractionFlag.TextSelectableByMouse
                | Qt.TextInteractionFlag.TextSelectableByKeyboard
            )
            scene_lbl: QLabel | None = None
            if line.scene_description:
                scene_lbl = QLabel(f"场景观察：{line.scene_description}", row)
                scene_lbl.setTextFormat(Qt.TextFormat.PlainText)
                scene_lbl.setWordWrap(True)
                scene_lbl.setTextInteractionFlags(_selectable)
                body.addWidget(scene_lbl)

            jp_lbl = RubyLabel(line.jp, row,
                               furigana_enabled=self._ov_cfg.jp_furigana_enabled)
            jp_lbl.setWordWrap(True)
            jp_lbl.setTextInteractionFlags(_selectable)
            if not line.jp:
                jp_lbl.hide()
            translation = line.en or ("原文待译" if line.jp else "场景观察（无台词）")
            en_lbl = QLabel(translation, row)
            en_lbl.setTextFormat(Qt.TextFormat.PlainText)
            en_lbl.setWordWrap(True)
            en_lbl.setTextInteractionFlags(_selectable)
            body.addWidget(jp_lbl)
            body.addWidget(en_lbl)

            self._history_entries.append((scene_lbl, jp_lbl, en_lbl))
            self._style_entry(scene_lbl, jp_lbl, en_lbl)

    def refresh_appearance(self, ov_cfg: OverlayConfig) -> None:
        self._ov_cfg = ov_cfg
        self._apply_style()
