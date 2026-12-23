"""Japanese speech subtitles. Optional per-line review is limited to selected-app audio."""
from __future__ import annotations

import asyncio
import base64
from collections import deque
from dataclasses import dataclass
import json
import logging
from pathlib import Path
import sys

from PyQt6.QtCore import QEvent, QIODevice, QProcess, QRect, QSaveFile, QSignalBlocker, Qt, QTimer
from PyQt6.QtGui import QColor
from PyQt6.QtWidgets import (
    QAbstractItemView, QApplication, QCheckBox, QComboBox, QFileDialog, QGridLayout, QHBoxLayout, QLayout, QSizeGrip,
    QHeaderView, QLabel, QPushButton, QScrollArea, QSizePolicy, QSpinBox,
    QStyledItemDelegate, QStyleOptionViewItem,
    QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from shortcut_keys import DEFAULT_VOICE

logger = logging.getLogger(__name__)


@dataclass
class Cue:
    start: int
    end: int
    jp: str
    zh: str = ""


def timestamp(ms: int) -> str:
    seconds, millis = divmod(ms, 1000)
    minutes, sec = divmod(seconds, 60)
    hours, minute = divmod(minutes, 60)
    return f"{hours:02}:{minute:02}:{sec:02},{millis:03}"


def as_srt(cues: list[Cue], bilingual: bool) -> str:
    """Keep the Japanese line even when translation was disabled or interrupted."""
    blocks = []
    for i, cue in enumerate(cues, 1):
        lines = [cue.jp, cue.zh] if bilingual else [cue.jp]
        text = "\n".join(row.strip() for s in lines for row in s.splitlines() if row.strip())
        blocks.append(f"{i}\n{timestamp(cue.start)} --> {timestamp(cue.end)}\n{text}\n\n")
    return "".join(blocks)


Target = tuple[int, int]  # PID plus creation FILETIME. Never trust a recycled PID.


def worker_command(source: str | None, target: Target | None = None) -> tuple[str, list[str]]:
    entry = "--voice-worker" if getattr(sys, "frozen", False) else str(Path(__file__).with_name("voice_worker.py"))
    if source is not None:
        args = ["--file", source]
    elif target is not None:
        args = ["--process", str(target[0]), str(target[1])]
    else:
        args = ["--live"]
    return sys.executable, [entry, *args]


class _WrappedText(QStyledItemDelegate):
    """Reserve the two 4px cell insets when measuring wrapped CJK text."""

    def sizeHint(self, option, index):
        style = QStyleOptionViewItem(option)
        style.rect.adjust(0, 0, -8, 0)
        return super().sizeHint(style, index)


class VoiceWindow(QWidget):
    """One isolated ASR child, one serial translation queue, one exportable session."""

    def __init__(self, translator, get_target=None, get_bounds=None):
        super().__init__(None, Qt.WindowType.Window | Qt.WindowType.WindowStaysOnTopHint)
        self.setWindowTitle("语音字幕 · VNTL")
        self._translator = translator
        self._get_bounds = get_bounds
        self._dock_timer = QTimer(self, interval=450)
        self._dock_timer.timeout.connect(self._dock)
        self._drag = None
        self._attached = False
        self._expanded_geometry = None
        self._partial = ""
        self._translate_on_final = False
        self._worker_status = ""
        self._narrow = None
        self._controls_width = None
        self._clips: dict[int, bytes] = {}
        self._buffering = False
        self._review_task = None
        self._review_row = None
        self._proposal = None
        self._manual: deque[int] = deque()
        self._inflight: set[int] = set()
        self._get_target = get_target or (lambda: None)
        self._selected_target = self._read_target()
        self._target: Target | None = None
        self._next_target: Target | None = None
        self._process: QProcess | None = None
        self._stop_timer = QTimer(self)
        self._stop_timer.setSingleShot(True)
        self._stop_timer.timeout.connect(self._force_stop)
        self._stopping = False
        self._failed = False
        self._done = False
        self._buffer = bytearray()
        self._gpu_loading = False
        self._source: str | None = None
        self._cues: list[Cue] = []
        self._pending: deque[int] = deque()
        self._task: asyncio.Task | None = None
        self._generation = 0
        self._remaining = 0
        self._translated = 0
        self._translate_note = ""
        self._can_fill = True
        self._history_available = True
        self._dirty = False
        self._next_source: str | None = None
        self._build_ui()
        self._refresh()
        self.resize(850, 508)

    def _build_ui(self):
        self.setObjectName("speech")
        self.setStyleSheet("""
            QWidget#speech, QScrollArea, QWidget#caption {background:#171922}
            QLabel, QCheckBox {color:#d7dce8}
            QLabel#hint {color:#a7b1c6; font-size:12px}
            QLabel#state {color:#8adfd1; font-size:13px}
            QLabel#jp {font: 14pt "Yu Gothic"; color:#e9edfa}
            QLabel#jp[preview="true"] {color:#adc3dd}
            QLabel#scopeTag {font-size:12px; color:#b2c6ed}
            QLabel#zh {font: bold 16pt "Microsoft YaHei UI"; color:#ffffff}
            QLabel#zh[preview="true"] {font: 12pt "Microsoft YaHei UI"; color:#a7b4ca}
            QLabel#jp[small="true"] {font-size:12pt}
            QLabel#zh[small="true"] {font-size:13pt}
            QScrollArea {border:1px solid #343949; border-radius:6px}
            QPushButton, QComboBox, QSpinBox {
                background:#2a3040; border:1px solid #41495d; border-radius:5px;
                padding:6px 10px; color:#eff1f9; min-height:18px
            }
            QPushButton:hover {background:#374059}
            QPushButton#auto {font-weight:bold}
            QPushButton#auto:checked {background:#75dbca; border-color:#75dbca; color:#122428}
            QPushButton#one {color:#8ce6d4; border-color:#37675e}
            QPushButton#one:disabled {color:#727b91; border-color:#292d3c}
            QPushButton#auto:checked:disabled {color:#9baebb; background:#254340}
            QPushButton[small="true"] {padding:3px 7px}
            QPushButton#live, QPushButton#resume {background:#75dbca; border-color:#75dbca; color:#122428; font-weight:bold}
            QPushButton#live:hover, QPushButton#resume:hover {background:#95efdd}
            QPushButton#stop {background:#592d3a; color:#ffd8da; border-color:#864452}
            QPushButton:disabled, QPushButton#live:disabled, QPushButton#resume:disabled, QPushButton#stop:disabled,
            QSpinBox:disabled {background:#202331; border-color:#292d3c; color:#727b91}
            QComboBox QAbstractItemView {background:#2a3040; color:white; selection-background-color:#485270}
            QTableWidget {background:#1b1f2c; alternate-background-color:#202433;
                color:#e0e4f1; border:0; selection-background-color:#374764}
            QTableWidget::item {padding:4px}
            QTableWidget QLineEdit {background:#111722; color:#fff; border:1px solid #75dbca}
            QHeaderView::section {background:#292e3e; color:#adb9cf; border:0; padding:6px}
        """)
        layout = QVBoxLayout(self)
        layout.setSizeConstraint(QLayout.SizeConstraint.SetNoConstraint)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(9)

        def button(text, slot):
            widget = QPushButton(text)
            widget.clicked.connect(slot)
            widget.setCursor(Qt.CursorShape.PointingHandCursor)
            return widget

        self._scope = QComboBox()
        self._scope.addItem("所选应用", "app")
        self._scope.addItem("系统全部声音", "system")
        self._scope.setToolTip("仅所选进程及其子进程，或手动选择默认设备的全部声音。")
        self._scope.currentIndexChanged.connect(self._scope_changed)
        self._scope_tag = QLabel()
        self._scope_tag.setObjectName("scopeTag")
        self._scope_tag.setContentsMargins(0, 0, 6, 0)
        self._live = button("开始听写", lambda: self._request(None))
        self._live.setObjectName("live")
        self._file = button("导入音视频…", self._choose_file)
        self._stop = button("停止", self._stop_clicked)
        self._stop.setObjectName("stop")
        self._resume = button("开始听写", self._resume_app)
        self._resume.setObjectName("resume")
        self._resume.setAccessibleName("开始听写所选应用")
        self._resume.hide()
        self._compact = QPushButton("精简")
        self._compact.setCursor(Qt.CursorShape.PointingHandCursor)
        self._compact.setCheckable(True)
        self._compact.toggled.connect(self._toggle_compact)
        self._compact.setToolTip("切换底部字幕与完整记录")
        self._translate = QPushButton("自动翻译  关")
        self._translate.setObjectName("auto")
        self._translate.setToolTip("开启后自动翻译接下来听写的句子，可能产生 API 费用。关闭时取消排队翻译。")
        self._translate.setCursor(Qt.CursorShape.PointingHandCursor)
        self._translate.setCheckable(True)
        self._translate.toggled.connect(self._on_translate)
        self._one = button("译这句", self._translate_current)
        self._one.setObjectName("one")
        self.set_translation_hotkey(DEFAULT_VOICE)
        self._state = QLabel("准备就绪")
        self._state.setObjectName("state")
        self._state.setTextFormat(Qt.TextFormat.PlainText)
        self._state.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self._top = QGridLayout()
        self._top.setSpacing(6)
        for control in (self._translate, self._one, self._compact, self._stop, self._resume):
            control.setProperty("small", True)
        layout.addLayout(self._top)
        self._options = QWidget()
        self._opts = QGridLayout(self._options)
        self._opts.setContentsMargins(0, 0, 0, 0)
        self._opts.setSpacing(6)
        self._limit_label = QLabel("每轮上限")
        self._limit = QSpinBox()
        self._limit.setRange(1, 500)
        self._limit.setValue(80)
        self._limit.setMaximumWidth(94)
        self._limit.setSuffix(" 句")
        self._limit.setToolTip("每轮最多请求此数量的中文翻译。到达上限后仍保留日文。")
        self._fill = button("补译缺失", self._fill_missing)
        self._fill.setToolTip("另开一批翻译请求，按上限从头补齐尚无中文的字幕。")
        self._model = QComboBox()
        from whisper_local import available
        if available():
            self._model.addItem("Whisper 混合 · GPU", "whisper")
        self._model.addItem("ReazonSpeech · CPU", "reazon")
        self._model.addItem("SenseVoice · CPU", "sensevoice")
        self._model.setToolTip("Whisper Turbo 使用 NVIDIA 显卡识别较长片段，短句用 ReazonSpeech。"
                               "显存不足或游戏受影响时可选 CPU。")
        self._model.currentIndexChanged.connect(self._refresh)
        self._budget = QWidget()
        limits = QHBoxLayout(self._budget)
        limits.setContentsMargins(0, 0, 0, 0)
        limits.addStretch(1)
        limits.addWidget(self._limit_label)
        limits.addWidget(self._limit, 1)
        limits.addWidget(self._fill)
        self._arrange(850)
        layout.addWidget(self._options)
        self._hint = QLabel()
        self._privacy = "自动翻译和点译只发送文字，可能计费。GPT 复听需配置 OpenAI 密钥并单独确认发送原声。"
        self._hint.setObjectName("hint")
        self._hint_short = ""
        self._hint_full = ""
        self._hint.setWordWrap(True)
        layout.addWidget(self._hint)
        self._keep_audio = QCheckBox("保留最近 24 句原声供 GPT 复听")
        self._keep_audio.setToolTip("仅所选应用，仅在内存暂存。需在设置中填写 OpenAI 密钥。逐句确认才上传并计费。")
        layout.addWidget(self._keep_audio)
        self._confirm = QWidget()
        confirm = QHBoxLayout(self._confirm)
        confirm.setContentsMargins(0, 0, 0, 0)
        warning = QLabel("新任务会替换未导出的字幕。")
        warning.setWordWrap(True)
        confirm.addWidget(warning, 1)
        confirm.addWidget(button("保留字幕", self._cancel_new))
        confirm.addWidget(button("替换并开始", self._replace))
        self._confirm.hide()
        layout.addWidget(self._confirm)

        self._screen = QScrollArea()
        self._screen.setWidgetResizable(True)
        self._screen.setMinimumHeight(94)
        caption = QWidget()
        caption.setObjectName("caption")
        self._caption = caption
        lines = QVBoxLayout(caption)
        lines.setContentsMargins(9, 5, 9, 5)
        lines.setSpacing(2)
        lines.setAlignment(Qt.AlignmentFlag.AlignVCenter)
        self._jp = QLabel("点「开始听写」接收字幕，或导入音视频")
        self._zh = QLabel()
        for name, label in (("jp", self._jp), ("zh", self._zh)):
            label.setObjectName(name)
            label.setTextFormat(Qt.TextFormat.PlainText)
            label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            label.setWordWrap(True)
            lines.addWidget(label)
        self._zh.hide()
        self._screen.setWidget(caption)
        layout.addWidget(self._screen, 2)

        self._history = QTableWidget(0, 4)
        self._history.setHorizontalHeaderLabels(["时间", "日语原文", "中文翻译", "单句"])
        self._history.setItemDelegate(_WrappedText(self._history))
        self._history.setMouseTracking(True)
        self._history.cellClicked.connect(self._click_cell)
        self._history.cellActivated.connect(self._click_cell)
        self._history.cellEntered.connect(self._hover_cell)
        self._history.verticalHeader().hide()
        self._history.setAlternatingRowColors(True)
        self._history.setShowGrid(False)
        self._history.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self._history.itemChanged.connect(self._edited)
        self._edit_help = "点任意行右侧的「翻译」可单独翻译这一句。停止后双击文字可校对，修改日文会清空原译文。"
        self._history.setToolTip(self._edit_help)
        self._history.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self._history.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Fixed)
        self._history.setColumnWidth(0, 83)
        self._history.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.Fixed)
        self._history.setColumnWidth(3, 75)
        self._history.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self._reflow = QTimer(self, singleShot=True)
        self._reflow.timeout.connect(self._history.resizeRowsToContents)
        self._history.horizontalHeader().sectionResized.connect(self._columns_changed)
        layout.addWidget(self._history, 3)

        self._review_bar = QWidget()
        review = QHBoxLayout(self._review_bar)
        review.setContentsMargins(0, 0, 0, 0)
        self._review_text = QLabel()
        self._review_text.setTextFormat(Qt.TextFormat.PlainText)
        self._review_text.setWordWrap(True)
        self._review_text.setMaximumHeight(112)
        self._review_text.setToolTip("")
        self._review_text.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self._review_btn = button("GPT 复听所选句…", self._ask_review)
        self._review_accept = button("确认发送", self._confirm_review)
        self._review_cancel = button("取消", self._cancel_review)
        for control in (self._review_btn, self._review_accept, self._review_cancel):
            control.setProperty("small", True)
        review.addWidget(self._review_text, 1)
        review.addWidget(self._review_btn)
        review.addWidget(self._review_accept)
        review.addWidget(self._review_cancel)
        layout.addWidget(self._review_bar)
        self._history.currentCellChanged.connect(self._show_review_controls)

        self._bottom = QWidget()
        footer = QHBoxLayout(self._bottom)
        footer.setContentsMargins(0, 0, 0, 0)
        self._count = QLabel()
        self._count.setWordWrap(True)
        self._count.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        footer.addWidget(self._count, 1)
        self._format = QComboBox()
        self._format.addItems(["日中双语", "仅日语"])
        self._export = button("导出 SRT…", self._save)
        footer.addWidget(self._format)
        footer.addWidget(self._export)
        layout.addWidget(self._bottom)

        self._grip = QSizeGrip(self)
        self._grip.setFixedSize(self._grip.sizeHint())
        self._grip.setToolTip("拖动调整字幕大小")
        self._grip.hide()
        for w in (caption, self._jp, self._zh, self._state, self._scope_tag, self._grip):
            w.installEventFilter(self)
        self.setMinimumSize(300, 400)

    def _show_review_controls(self):
        ready = getattr(self._translator, "can_review_voice", False) is True
        expanded = not self._compact.isChecked() and self._confirm.isHidden()
        self._keep_audio.setVisible(expanded and ready and self._scope.currentData() == "app"
                                    and not self._process and self._review_row is None)
        self._keep_audio.setText("下次听写保留原声供 GPT 复听" if self._clips else "保留最近 24 句原声供 GPT 复听")
        self._review_bar.setVisible(expanded and ready and bool(self._clips))
        choosing = self._review_row is None
        if expanded:
            self._fit_controls()
        self._review_btn.setVisible(choosing)
        self._review_accept.setVisible(not choosing)
        self._review_cancel.setVisible(not choosing)
        if choosing:
            row = self._history.currentRow()
            ok = row in self._clips and not self._progress(row) and not self._stopping
            self._review_btn.setEnabled(ok)
            self._review_text.setText(f"第 {row + 1} 句 · 单次付费" if ok else "选中最近 24 句中的一行，可用 GPT 复听。")

    def _ask_review(self):
        row = self._history.currentRow()
        if (row not in self._clips or self._review_row is not None or self._progress(row)
                or not self._can_fill or self._stopping or not self._confirm.isHidden()):
            return
        self._review_row = row
        self._fill.setEnabled(False)
        seconds = len(self._clips[row]) / 32000
        self._review_text.setText(
            f"第 {row + 1} 句 · 将 {seconds:.1f} 秒游戏原声（含前后余音）及作品名发给 OpenAI GPT-6.3，按次计费。")
        self._review_text.setToolTip(self._review_text.text())
        self._review_accept.setText("确认发送")
        self._review_accept.setEnabled(True)
        self._show_review_controls()
        self._refresh_one()

    def _confirm_review(self):
        row = self._review_row
        if row is None or self._review_task is not None:
            return
        if (row not in self._clips or not self._can_fill or self._stopping or self._progress(row)
                or not self._target or self._target != self._read_target()
                or self._translator.can_review_voice is not True):
            self._cancel_review()
            self._status("原声或应用已变化，请重新选择。")
            return
        if self._proposal is None:
            self._review_accept.setEnabled(False)
            self._review_text.setText(f"正在复听第 {row + 1} 句…")
            self._review_task = asyncio.get_running_loop().create_task(self._review(row))
            return
        cue = self._cues[row]
        self._translated += int(not cue.zh)
        cue.jp, cue.zh = self._proposal
        with QSignalBlocker(self._history):
            self._history.item(row, 1).setText(cue.jp)
            self._history.item(row, 2).setText(cue.zh)
        self._history.resizeRowToContents(row)
        self._dirty = True
        self._clips.pop(row)
        self._cancel_review()
        self._row_action(row)
        if row == len(self._cues) - 1:
            self._display(cue.jp, cue.zh)
        self._refresh()

    async def _review(self, row):
        task = asyncio.current_task()
        try:
            jp, zh = await self._translator.review_voice(self._clips[row])
        except asyncio.CancelledError:
            return
        except Exception as exc:
            if task is self._review_task:
                from speech_review import ReviewError
                logger.warning("Review failed (%s)", type(exc).__name__)
                self._review_text.setText(str(exc) if isinstance(exc, ReviewError)
                                          else "复听失败，请取消后检查 OpenAI 密钥、额度或网络。")
            return
        finally:
            current = task is self._review_task
            if current:
                self._review_task = None
        if current and self._review_row == row:
            self._proposal = (jp, zh)
            self._review_text.setText(f"第 {row + 1} 句 · {jp}\n{zh}")
            self._review_text.setToolTip(self._review_text.text())
            self._review_accept.setText("采用")
            self._review_accept.setEnabled(True)

    def _cancel_review(self):
        if self._review_task is not None:
            self._review_task.cancel()
            self._review_task = None
        self._proposal = self._review_row = None
        self._review_text.setToolTip("")
        self._refresh()

    def _clear_audio(self):
        self._buffering = False
        self._clips.clear()
        self._keep_audio.setChecked(False)
        self._cancel_review()

    def _arrange(self, width):
        """Reflow the commands before Qt clamps the window to a single long row."""
        narrow = width < 510
        if narrow != self._narrow:
            self._narrow = narrow
            while self._top.count():
                self._top.takeAt(0)
            self._top.addWidget(self._scope_tag, 0, 0)
            self._top.addWidget(self._state, 0, 1, 1, 3 if narrow else 1)
            self._top.setColumnStretch(1, int(not narrow))
            for i, button in enumerate((self._translate, self._one, self._compact, self._stop)):
                self._top.addWidget(button, int(narrow), i if narrow else i + 2)
            # Share the existing stop slot so even the 300px strip can restart.
            self._top.addWidget(self._resume, int(narrow), 3 if narrow else 5)
            self._resume.setText("听写" if narrow else "开始听写")

        rows = 3 if width < 505 else 2 if width < 815 else 1
        if rows == self._controls_width:
            return
        self._controls_width = rows
        while self._opts.count():
            self._opts.takeAt(0)
        self._opts.addWidget(self._scope, 0, 0)
        self._opts.addWidget(self._live, 0, 1)
        self._opts.addWidget(self._file, 0, 2)
        if rows == 1:
            self._opts.addWidget(self._model, 0, 3)
            self._opts.addWidget(self._budget, 0, 4)
        else:
            self._opts.addWidget(self._model, 1, 0, 1, 2 if rows == 2 else 3)
            if rows == 2:
                self._opts.addWidget(self._budget, 1, 2)
            else:
                self._opts.addWidget(self._budget, 2, 0, 1, 3)

    def _columns_changed(self, index, old_width, width):
        # Wait for both stretched columns to settle before measuring wrapped text.
        if index in (1, 2) and not self._compact.isChecked():
            self._reflow.start(0)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._arrange(self.width())
        for label in (self._jp, self._zh):
            self._set_flag(label, "small", self._narrow)
        self._grip.move(self.width() - self._grip.width(), self.height() - self._grip.height())
        self._history.setColumnHidden(0, self.width() < 458)
        if not self._compact.isChecked():
            self._fit_controls()

    def _fit_controls(self):
        if self._compact.isChecked():
            return
        # Reclaim rows from inactive controls on a small monitor so that the
        # history and the per-row action stay usable, even during recognition.
        busy = self._process is not None or self._review_row is not None
        cramped = self._narrow or self.height() < 455
        self._options.setVisible(self._confirm.isHidden() and not (cramped and busy))
        self._hint.setVisible(not (cramped and (self._review_row is not None or self._clips)))
        self._live.setText("听写" if self.width() < 340 else "开始听写")
        self._file.setText("导入…" if self.width() < 340 else "导入音视频…")
        self._hint.setText(self._hint_short if self._narrow or self.height() < 455 else self._hint_full)
        if self._narrow:
            self.layout().setContentsMargins(9, 8, 9, 8)
            self.layout().setSpacing(6)
            self._screen.setMinimumHeight(56)
        else:
            self.layout().setContentsMargins(14, 12, 14, 12)
            self.layout().setSpacing(9)
            self._screen.setMinimumHeight(94)

    def _toggle_compact(self, compact):
        visible = self.isVisible()
        if compact:
            self._expanded_geometry = self.geometry()
        flags = Qt.WindowType.Window | Qt.WindowType.WindowStaysOnTopHint
        if compact:
            flags |= Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowDoesNotAcceptFocus
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, compact)
        self.setWindowFlags(flags)
        self._attached = compact
        self._drag = None
        for widget in (self._options, self._hint, self._history, self._bottom):
            widget.setVisible(not compact)
        self._compact.setText("历史" if compact else "精简")
        self._refresh_capture_buttons()
        self._grip.setVisible(compact)
        if compact:
            self._grip.raise_()
            self._screen.setMinimumHeight(38)
            self.setMinimumSize(300, 98)
            self.layout().setContentsMargins(10, 6, 10, 7)
            self.layout().setSpacing(5)
            self._caption.setToolTip("拖动移动字幕，双击恢复底部跟随")
            self._dock()
            self._dock_timer.start()
        else:
            self._dock_timer.stop()
            self.setMinimumSize(300, 400)
            self.setGeometry(self._expanded_geometry)
            self._fit_controls()
            self._caption.setToolTip("")
        self._show_review_controls()
        self.layout().activate()
        if visible:
            self.show()
        if not compact:
            self._history.resizeRowsToContents()
            self._history.scrollToBottom()

    def _dock(self):
        """Snap to the selected game's *logical* client rectangle, never change focus."""
        if not self._attached:
            return
        bounds = None
        if self._target and self._get_bounds:
            try:
                bounds = self._get_bounds()
            except Exception as exc:
                logger.debug("Cannot locate caption anchor (%s)", type(exc).__name__)
        if not isinstance(bounds, QRect) or not bounds.isValid():
            bounds = self.screen().availableGeometry()
        screen = QApplication.screenAt(bounds.center()) or self.screen()
        room = screen.availableGeometry()
        bounds = bounds.intersected(room)
        if not bounds.isValid():
            bounds = room
        width = max(300, min(960, bounds.width() - 24))
        self._arrange(width)
        for label in (self._jp, self._zh):
            self._set_flag(label, "small", self._narrow)
        # Handle one-line quips and longer bilingual turns without a jumping
        # baseline. Very long passages can be scrolled or read in the history.
        text_height = sum(max(label.fontMetrics().height(), label.heightForWidth(width - 48))
                          for label in (self._jp, self._zh) if not label.isHidden())
        height = max(100, min(248, text_height + (87 if self._narrow else 63)))
        left = max(room.left(), min(bounds.x() + (bounds.width() - width) // 2, room.right() + 1 - width))
        # Prefer the space directly below the game. Only overlay the bottom
        # of the client when the monitor does not have enough free space.
        top = bounds.bottom() + 7
        if top + height > room.bottom() + 1:
            top = max(room.top(), bounds.bottom() + 1 - height - 12)
        self.setGeometry(left, top, width, height)

    def eventFilter(self, obj, event):
        if not self._compact.isChecked():
            return False
        kind = event.type()
        if kind == QEvent.Type.MouseButtonDblClick and event.button() == Qt.MouseButton.LeftButton:
            self._drag = None
            self._attached = True
            self._dock()
            return True
        if kind == QEvent.Type.MouseButtonPress and event.button() == Qt.MouseButton.LeftButton:
            if obj is self._grip:
                self._attached = False
                return False
            self._drag = event.globalPosition().toPoint() - self.pos()
            return True
        if kind == QEvent.Type.MouseMove and self._drag is not None and event.buttons() & Qt.MouseButton.LeftButton:
            self._attached = False
            self.move(event.globalPosition().toPoint() - self._drag)
            return True
        if kind == QEvent.Type.MouseButtonRelease and self._drag is not None:
            self._drag = None
            return True
        return False

    def _status(self, text):
        self._state.setText(text)
        self._state.setToolTip(text)

    def _read_target(self) -> Target | None:
        try:
            value = self._get_target()
        except Exception as exc:
            logger.warning("Cannot identify selected audio process (%s)", type(exc).__name__)
            return None
        if (isinstance(value, tuple) and len(value) == 2
                and all(type(x) is int and x > 0 for x in value)):
            return value
        return None

    def _scope_changed(self):
        # An opt-in for one app must not turn into paid system-wide transcription.
        self._clear_audio()
        self._translate.setChecked(False)
        self._selected_target = self._read_target()
        self._refresh()

    def target_changed(self):
        """Called by the overlay. A pending or active app session cannot transfer."""
        previous = self._selected_target
        self._selected_target = self._read_target()
        if previous != self._selected_target:
            self._keep_audio.setChecked(False)
        if (previous != self._selected_target and self._scope.currentData() == "app"
                and not (self._source is not None and (self._process or self._task))):
            self._translate.setChecked(False)
        if self._next_target is not None:
            self._cancel_new()
            self._status("应用已切换，请重新开始听写。")
        if self._target is not None and self._target != self._selected_target:
            self._clear_audio()
            self._can_fill = False
            if self._process is not None or self._task is not None:
                self._stop_clicked()
        if (previous != self._selected_target and self._scope.currentData() == "app"
                and self._source is None and self._process is None and not self._cues):
            self._display("点「开始听写」接收字幕" if self._selected_target else "请先在主浮窗选择游戏窗口", "")
        self._refresh()

    def _refresh_capture_buttons(self):
        active = self._process is not None or self._task is not None
        show_start = (self._compact.isChecked() and not active and not self._stopping
                      and self._scope.currentData() == "app" and self._source is None)
        self._stop.setVisible(not show_start)
        self._stop.setEnabled(active and not self._stopping)
        self._resume.setVisible(show_start)
        self._resume.setEnabled(show_start and self._selected_target is not None and self._confirm.isHidden())
        self._resume.setToolTip("仅听写所选应用，未导出的字幕会先请求确认。"
                                if self._selected_target else "请先在主浮窗选择游戏窗口。")

    def _resume_app(self):
        if (not self._compact.isChecked() or self._scope.currentData() != "app"
                or self._source is not None or not self._resume.isEnabled()):
            return
        # Show the existing replacement prompt where users can read and export
        # their previous cues. _request rechecks the process identity as usual.
        if self._dirty:
            self._compact.setChecked(False)
        self._request(None)

    def _refresh(self):
        active = self._process is not None or self._task is not None
        blocked = active or not self._confirm.isHidden()
        editing = bool(self._cues) and not blocked
        triggers = QAbstractItemView.EditTrigger
        self._history.setEditTriggers((triggers.DoubleClicked | triggers.EditKeyPressed)
                                      if editing else triggers.NoEditTriggers)
        app_mode = self._scope.currentData() == "app"
        self._scope.setEnabled(not blocked)
        self._model.setEnabled(not blocked)
        self._live.setEnabled(not blocked and (not app_mode or self._selected_target is not None))
        if active and self._source is not None:
            tag, info = "文件音轨", "仅识别所导入文件的音轨，不采集播放设备。"
        elif (self._target is not None if active else app_mode):
            target = self._target if active else self._selected_target
            tag = f"应用 PID {target[0]}" if target else "未选应用"
            info = ("只听写所选应用及其子进程的声音。切换游戏窗口后请重新开始听写。"
                    if target else "请先在主浮窗点「选择游戏窗口」，再开始听写。也可直接导入音视频文件。")
        else:
            tag, info = "全部系统声音", "将听写默认播放设备的全部声音，包括其他应用的通话和通知。"
        self._scope_tag.setText(tag)
        self._scope_tag.setStyleSheet("color:#ffbf88" if tag == "全部系统声音" else "color:#b2c6ed")
        model_note = ("长句用显卡，短句用 CPU。" if self._model.currentData() == "whisper"
                      else "首次下载约 164–170 MB。")
        self._hint_full = info + model_note + "\n" + self._privacy + ("\n" + self._edit_help if editing else "")
        if active and self._source is not None:
            self._hint_short = "本地识别文件。翻译会发送文字，可能计费。"
        elif not app_mode:
            self._hint_short = "听写全部应用声音。翻译会发出文字，可能计费。"
        elif not self._selected_target:
            self._hint_short = "请先选择游戏窗口，或导入音视频。"
        else:
            self._hint_short = "仅听写所选应用。翻译会发送文字，可能计费。"
        self._hint.setToolTip(self._hint_full)
        self._file.setEnabled(not blocked)
        self._refresh_capture_buttons()
        self._compact.setEnabled(self._confirm.isHidden())
        self._limit.setEnabled(not blocked)
        # While listening the switch remains operable in *both* directions.
        self._translate.setEnabled(self._confirm.isHidden() and not self._stopping and (self._can_fill or not active))
        self._translate.setText("自动翻译  开" if self._translate.isChecked() else "自动翻译  关")
        available = self._can_fill and self._confirm.isHidden() and not self._stopping
        if available != self._history_available:
            self._history_available = available
            for row in range(len(self._cues)):
                self._row_action(row)
        self._refresh_one()
        self._show_review_controls()
        self._fill.setEnabled(self._review_row is None and not blocked and self._can_fill and self._translate.isChecked()
                              and self._translated < len(self._cues))
        self._export.setEnabled(bool(self._cues))
        self._count.setText(f"已识别 {len(self._cues)} 句   ·   已翻译 {self._translated} 句   {self._translate_note}")

    def _progress(self, row):
        if row in self._inflight:
            return "翻译中"
        if row in self._pending or row in self._manual:
            return "排队中"
        return ""

    def set_translation_hotkey(self, label):
        self._one.setToolTip(f"{label} · 只翻译当前台词。听写中按下会等待本句定稿，可能计费。")

    def translate_visible_caption(self):
        """Use the visible one-shot button, including its pending and billing guards."""
        if (self.isVisible() and not self.isMinimized() and self._review_row is None
                and self._history.state() != QAbstractItemView.State.EditingState):
            self._one.click()

    def _translate_current(self):
        if self._partial:
            # Only arm the current draft. It can be revised several times,
            # withdrawn without a cue, or cancelled by a source change.
            self._translate_on_final = True
            self._refresh_one()
        else:
            self._translate_one(len(self._cues) - 1)

    def _refresh_one(self):
        if self._partial:
            self._one.setText("待定稿" if self._translate_on_final else "译这句")
            self._one.setEnabled(self._history_available and self._process is not None
                                 and not self._translate.isChecked() and not self._translate_on_final)
            return
        row = len(self._cues) - 1
        waiting = self._progress(row) if row >= 0 else ""
        self._one.setText(waiting or "译这句")
        self._one.setEnabled(self._history_available and not waiting
                             and row >= 0 and self._review_row != row and not self._cues[row].zh)

    def _row_action(self, row):
        """A dedicated column distinguishes a paid click from selection or editing."""
        item = self._history.item(row, 3)
        if item is None:
            return
        if self._cues[row].zh:
            label, color = "已译", "#8796ae"
        elif not self._history_available:
            label, color = "—", "#8796ae"
        elif waiting := self._progress(row):
            label, color = waiting, "#ffc785"
        else:
            label, color = "翻译", "#82e8d5"
        with QSignalBlocker(self._history):
            item.setText(label)
            item.setForeground(QColor(color))
            item.setToolTip("只翻译本行，可能计费。" if label == "翻译" else "")

    def _hover_cell(self, row, col):
        item = self._history.item(row, col)
        clickable = col == 3 and item is not None and item.text() == "翻译"
        self._history.viewport().setCursor(Qt.CursorShape.PointingHandCursor if clickable else Qt.CursorShape.ArrowCursor)

    def _click_cell(self, row, col):
        if col == 3:
            self._translate_one(row)

    def _translate_one(self, row):
        """One explicit request, independent of future auto mode or its batch limit."""
        if not (self._can_fill and self._confirm.isHidden() and not self._stopping
                and row != self._review_row and 0 <= row < len(self._cues)
                and not self._cues[row].zh and not self._progress(row)):
            return
        self._manual.append(row)
        if self._process is not None and self._worker_status and not self._failed:
            self._status(self._worker_status)
        self._translate_note = ""
        self._row_action(row)
        self._schedule()
        self._refresh()

    def _choose_file(self):
        name, _ = QFileDialog.getOpenFileName(
            self, "选取音视频文件", "", "音视频 (*.mp4 *.mkv *.mov *.webm *.avi *.mp3 *.wav *.flac *.m4a *.ogg *.aac *.opus);;所有文件 (*)")
        if name:
            self._request(name)

    def _request(self, source):
        if self._process or self._task or not self._confirm.isHidden():
            return
        target = None
        if source is None and self._scope.currentData() == "app":
            target = self._read_target()
            if target is None or target != self._selected_target:
                self.target_changed()
                self._status("请确认主浮窗的游戏窗口后重试。")
                return
        self._cancel_review()
        if self._dirty:
            self._next_source = source
            self._next_target = target
            self._confirm.show()
            self._refresh()
        else:
            self._start(source, target)

    def _cancel_new(self):
        self._next_source = None
        self._next_target = None
        self._confirm.hide()
        self._refresh()

    def _replace(self):
        if self._confirm.isHidden():
            return
        source, target = self._next_source, self._next_target
        self._cancel_new()
        self._start(source, target)

    def _start(self, source, target):
        if source is None and self._scope.currentData() != "system":
            if target is None or target != self._read_target():
                self.target_changed()
                self._status("应用已变化，请重新确认游戏窗口。")
                return
        opted_in = (target is not None and source is None and self._keep_audio.isChecked()
                    and getattr(self._translator, "can_review_voice", False) is True)
        self._clear_audio()
        self._buffering = opted_in
        self._target = target
        self._source = source
        self._translate_on_final = False
        self._partial = ""
        self._gpu_loading = False
        self._cues.clear()
        self._history.setRowCount(0)
        self._translated = 0
        self._dirty = self._failed = self._done = self._stopping = False
        self._can_fill = True
        self._remaining = self._limit.value()
        self._translate_note = ""
        self._buffer.clear()
        self._display("等待日语语音", "")
        self._worker_status = "正在启动本地识别…"
        self._status(self._worker_status)
        proc = QProcess(self)
        self._process = proc
        proc.setStandardErrorFile(QProcess.nullDevice())
        proc.readyReadStandardOutput.connect(lambda: self._read(proc))
        proc.finished.connect(lambda code, status: self._finished(proc, code))
        proc.errorOccurred.connect(lambda error: self._process_error(proc, error))
        self._refresh()
        program, arguments = worker_command(source, target)
        if self._buffering:
            arguments[1:1] = ["--review-buffer"]
        if self._model.currentData() != "reazon":
            arguments[1:1] = ["--model", self._model.currentData()]
        if source is None and target is not None and self.isVisible() and not self._compact.isChecked():
            self._compact.setChecked(True)
        logger.info("ASR starting (%s, %s)", "file" if source else "app" if target else "system",
                    self._model.currentData())
        proc.start(program, arguments)

    def _process_error(self, proc, error):
        if proc is self._process and error == QProcess.ProcessError.FailedToStart:
            self._failed = True
            self._status("无法启动语音识别进程，请检查程序安装。")
            self._finished(proc, 1)

    def _read(self, proc, final=False):
        if proc is not self._process:
            return
        self._buffer.extend(bytes(proc.readAllStandardOutput()))
        if final and self._buffer:
            self._buffer.extend(b"\n")
        while b"\n" in self._buffer:
            line, _, self._buffer = self._buffer.partition(b"\n")
            if not line.strip() or self._failed:
                continue
            try:
                event = json.loads(line)
                self._event(event)
            except (ValueError, KeyError, TypeError, RecursionError):
                logger.warning("Invalid ASR worker response")
                self._failed = True
                self._status("识别进程返回无效数据，已停止。")
                self._stop_clicked()

    def _event(self, event):
        kind = event["type"]
        if kind == "done":
            self._done = True
            return
        text = event["text"]
        if not isinstance(text, str):
            raise ValueError
        if kind == "error":
            self._failed = True
            self._status(text)
        elif kind == "status":
            self._gpu_loading = event.get("stage") == "gpu_init"
            if event.get("stage") == "cpu_only":
                self._model.setCurrentIndex(self._model.findData("reazon"))
            if not self._stopping:
                # Input activity must not erase a translation failure or budget notice.
                activity = event.get("stage") == "input"
                show = not activity or self._state.text() == self._worker_status
                self._worker_status = text
                if show:
                    self._status(text)
        elif kind == "partial":
            if self._can_fill and not self._stopping and self._process is not None:
                self._preview(text.strip())
        elif kind == "cue":
            start, end = event["start"], event["end"]
            if type(start) is not int or type(end) is not int or not 0 <= start < end:
                raise ValueError
            if text.strip() and self._can_fill:
                if self._buffering and self._target is not None and self._source is None:
                    row = len(self._cues)
                    if self._review_row == row - 24:
                        self._cancel_review()
                    self._clips.pop(row - 24, None)
                    audio = event.get("audio")
                    if isinstance(audio, str) and 0 < len(audio) <= 426668:
                        pcm = base64.b64decode(audio, validate=True)
                        if 0 < len(pcm) <= 320000 and len(pcm) % 2 == 0:
                            self._clips[row] = pcm
                self._append(Cue(start, end, text.strip()))
        else:
            raise ValueError

    def _finished(self, proc, code):
        if proc is not self._process:
            return
        self._stop_timer.stop()
        self._read(proc, final=True)
        if self._partial:
            self._preview("")
        self._process = None
        if self._target is not None:
            self._selected_target = self._read_target()
            if self._selected_target != self._target:
                self._clear_audio()
        proc.deleteLater()
        logger.info("ASR finished (exit=%s, stopped=%s, failed=%s, cues=%d)",
                    code, self._stopping, self._failed, len(self._cues))
        # Native CUDA initialization can terminate the worker before it can
        # send an error. Only retry before opening an audio source, once, with
        # the exact same file or confirmed process identity and the CPU model.
        if (self._gpu_loading and code and not self._stopping and self._can_fill
                and not self._cues and self._model.currentData() == "whisper"
                and (self._source is not None or self._target == self._selected_target
                     or (self._target is None and self._scope.currentData() == "system"))):
            self._model.setCurrentIndex(self._model.findData("reazon"))
            self._keep_audio.setChecked(self._buffering)
            self._start(self._source, self._target)
            self._status("显卡初始化失败，已切换到 ReazonSpeech。")
            return
        if not self._failed:
            if self._stopping:
                if self._target is not None and self._target != self._selected_target:
                    self._status("应用已切换，请重新开始听写" if self._selected_target else "请重新选择游戏窗口")
                else:
                    self._status("已停止")
            elif code or not self._done:
                self._status("识别中断，请检查声音设备、模型或文件。")
            elif self._task:
                self._status("识别完成，正在翻译…")
            elif self._cues:
                self._status("识别完成")
            else:
                self._status("没有检测到人声")
        if not self._cues:
            self._display(self._state.text(), "")
        self._stopping = False
        self._refresh()

    def _preview(self, text):
        # Partials are ephemeral. Never queue, persist or export a draft.
        self._partial = text
        if not text:
            self._translate_on_final = False
        if self._cues:
            latest = self._cues[-1]
            self._display(latest.jp, latest.zh)
        else:
            self._display("等待日语语音", "")
        self._refresh_one()

    @staticmethod
    def _set_flag(label, prop, value):
        if bool(label.property(prop)) != value:
            label.setProperty(prop, value)
            label.style().unpolish(label)
            label.style().polish(label)
            label.updateGeometry()

    def _display(self, jp, zh):
        draft = bool(self._partial)
        self._set_flag(self._jp, "preview", draft)
        self._set_flag(self._zh, "preview", draft)
        self._jp.setText(self._partial or jp)
        self._zh.setText("上句  ·  " + zh if draft and zh else zh)
        self._zh.setVisible(bool(zh))
        self._screen.verticalScrollBar().setValue(0)
        self._dock()

    def _append(self, cue):
        requested = self._translate_on_final
        self._translate_on_final = False
        self._partial = ""
        index = len(self._cues)
        self._cues.append(cue)
        self._dirty = True
        bar = self._history.verticalScrollBar()
        follow = bar.maximum() - bar.value() < 8
        self._history.insertRow(index)
        with QSignalBlocker(self._history):
            time_item = QTableWidgetItem(timestamp(cue.start)[:-4])
            time_item.setFlags(time_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
            time_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            self._history.setItem(index, 0, time_item)
            self._history.setItem(index, 1, QTableWidgetItem(cue.jp))
            self._history.setItem(index, 2, QTableWidgetItem(cue.zh))
            action = QTableWidgetItem()
            action.setFlags(action.flags() & ~Qt.ItemFlag.ItemIsEditable)
            action.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            self._history.setItem(index, 3, action)
        self._history.resizeRowToContents(index)
        if follow:
            self._history.scrollToBottom()
        self._display(cue.jp, "")
        if requested:
            self._translate_one(index)
        elif self._translate.isChecked() and not self._stopping:
            if not self._source and len(self._pending) >= 3:
                skipped = self._pending.popleft()
                self._row_action(skipped)
                self._translate_note = "积压句保留日文，可稍后补译"
            if len(self._pending) < self._remaining:
                self._pending.append(index)
                self._schedule()
            else:
                self._translate_note = "已达本轮上限"
        self._row_action(index)
        self._refresh()

    def _edited(self, item):
        """Manual corrections never enqueue a translation or change a timestamp."""
        row, col = item.row(), item.column()
        if not (0 <= row < len(self._cues)) or col not in (1, 2):
            return
        cue = self._cues[row]
        value = item.text().strip()
        old = cue.jp if col == 1 else cue.zh
        with QSignalBlocker(self._history):
            if (self._process is not None or self._task is not None
                    or not self._confirm.isHidden() or value == old):
                item.setText(old)
                return
            if col == 1 and not value:
                item.setText(old)
                self._status("日文不能为空，已保留原文。")
                return
            item.setText(value)
            had_translation = bool(cue.zh)
            if col == 1:
                cue.jp, cue.zh = value, ""
                self._history.item(row, 2).setText("")
            else:
                cue.zh = value
        if self._review_row == row:
            self._cancel_review()
        self._clips.pop(row, None)
        self._translated += int(bool(cue.zh)) - int(had_translation)
        self._dirty = True
        self._translate_note = ""
        self._row_action(row)
        self._history.resizeRowToContents(row)
        if row == len(self._cues) - 1:
            self._display(cue.jp, cue.zh)
        if col == 1 and had_translation:
            self._status("已清空旧译文" + ("，可手动补译" if self._can_fill else ""))
        else:
            self._status("字幕已修改")
        self._refresh()

    def _fill_missing(self):
        if not self._fill.isEnabled() or self._review_row is not None:
            return
        self._remaining = self._limit.value()
        for i, cue in enumerate(self._cues):
            if not cue.zh:
                self._pending.append(i)
                self._row_action(i)
                if len(self._pending) == self._remaining:
                    break
        self._translate_note = ""
        self._status("正在补译…")
        self._schedule()
        self._refresh()

    def _schedule(self):
        if self._task is None:
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                self._translate_note = "翻译服务未启动"
                self._disable_translation()
                return
            self._task = loop.create_task(self._drain(self._generation), name="vntl-voice-translation")

    async def _drain(self, generation):
        # A stopped request may still return. Do not update a newer session or
        # let that late coroutine release the newer session's task handle.
        try:
            while (self._manual or self._pending) and self._generation == generation:
                if self._manual:
                    # Explicit row requests are never dropped for a faster new cue,
                    # never merged into the automatic batch and never double billed.
                    i = self._manual.popleft()
                    indices = [i]
                else:
                    batch = getattr(self._translator, "caption_batch_size", 1)
                    if type(batch) is not int or (self._source is None and self._process):
                        batch = 1
                    if batch > 1 and self._process and len(self._pending) < batch:
                        await asyncio.sleep(.25)
                        if generation != self._generation or not self._pending:
                            return
                        if self._manual:
                            continue
                    i = self._pending.popleft()
                    indices = [i]
                    while (self._pending and len(indices) < min(batch, self._remaining)
                           and self._pending[0] == indices[-1] + 1):
                        indices.append(self._pending.popleft())
                    self._remaining -= len(indices)
                self._inflight.update(indices)
                for row in indices:
                    self._row_action(row)
                self._refresh_one()
                recent = [(c.jp, c.zh) for c in self._cues[max(i - 3, 0):i] if c.zh]
                game = self._target is not None
                if len(indices) == 1:
                    translated = [await self._translator.translate_caption(self._cues[i].jp, recent, game=game)]
                else:
                    translated = await self._translator.translate_captions(
                        [self._cues[j].jp for j in indices], recent, game=game)
                if self._generation != generation:
                    return
                if len(translated) != len(indices) or any(not text.strip() for text in translated):
                    raise ValueError("empty translation")
                self._inflight.clear()
                with QSignalBlocker(self._history):
                    for row, text in zip(indices, translated):
                        cue = self._cues[row]
                        cue.zh = text.strip()
                        self._translated += 1
                        self._dirty = True
                        self._history.item(row, 2).setText(cue.zh)
                        self._row_action(row)
                        self._history.resizeRowToContents(row)
                        if row == len(self._cues) - 1:
                            self._display(cue.jp, cue.zh)
                if self._translate.isChecked() and self._remaining == 0 and self._process is not None:
                    # Pause automatically at the per-round cap; a fresh click is
                    # required to start the next round. Keep explicit row requests.
                    with QSignalBlocker(self._translate):
                        self._translate.setChecked(False)
                    self._translate_note = "已达本轮上限"
                    self._status("已达上限，可重新开启自动翻译")
                self._refresh()
                if self._pending and not self._manual:
                    await asyncio.sleep(0.1)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            if generation == self._generation:
                logger.warning("Voice translation paused (%s)", type(exc).__name__)
                self._translate_note = "翻译失败，请检查模型后补译"
                self._disable_translation()
                self._status("翻译暂停，已保留日文")
                self._refresh()
        finally:
            if self._generation == generation:
                self._task = None
                if self._process is None and not self._failed:
                    self._status("已完成")
                self._refresh()

    def _on_translate(self, enabled):
        if enabled:
            # Turning on affects only future cues. Earlier Japanese is available
            # by explicit single-row request or through the bulk fill action.
            if self._remaining == 0:
                self._remaining = self._limit.value()
            self._translate_note = ""
            if self._process is not None and self._worker_status and not self._failed:
                self._status(self._worker_status)
        else:
            self._cancel_translations()
        self._refresh()

    def _disable_translation(self):
        if self._translate.isChecked():
            self._translate.setChecked(False)
        else:
            # A one-shot translation can be in progress with auto mode off.
            self._cancel_translations()

    def _cancel_translations(self):
        self._translate_on_final = False
        self._generation += 1
        rows = self._inflight.union(self._pending, self._manual)
        self._pending.clear()
        self._manual.clear()
        self._inflight.clear()
        for row in rows:
            self._row_action(row)
        task, self._task = self._task, None
        if task is not None:
            try:
                current = asyncio.current_task()
            except RuntimeError:  # QApplication teardown may run after asyncio.
                current = None
            if task is not current:
                task.cancel()
                if self._process is None and not self._failed:
                    self._status("已取消翻译，保留现有字幕")

    def _stop_clicked(self):
        self._cancel_review()
        self._disable_translation()
        if self._partial:
            self._preview("")
        proc = self._process
        if proc is not None and not self._stopping:
            self._stopping = True
            if not self._failed:
                self._status("正在停止…")
            proc.write(b"stop\n")
            proc.closeWriteChannel()
            # WASAPI discovery may still be initializing at the first stop.
            self._stop_timer.start(6000)
        elif proc is None and not self._failed:
            self._status("已停止")
        self._refresh()

    def stop(self):
        """Invalidate the old game/profile even if the worker has audio in flight."""
        self._can_fill = False
        self._clear_audio()
        self._cancel_new()
        self._stop_clicked()

    def _force_stop(self):
        if self._process is not None and self._stopping:
            self._process.kill()

    def shutdown(self):
        self.stop()
        proc = self._process
        if proc is not None and not proc.waitForFinished(500):
            proc.kill()
            proc.waitForFinished(1000)

    def closeEvent(self, event):
        self._clear_audio()
        self._cancel_new()
        self._stop_clicked()
        self._scope.setCurrentIndex(0)
        if self._compact.isChecked():
            self.hide()
            self._compact.setChecked(False)
        super().closeEvent(event)

    def _save(self):
        stem = Path(self._source).stem if self._source else "语音字幕"
        name, _ = QFileDialog.getSaveFileName(self, "导出字幕", stem + ".srt", "SubRip 字幕 (*.srt)")
        if not name:
            return
        if not name.lower().endswith(".srt"):
            name += ".srt"
        bilingual = self._format.currentIndex() == 0
        data = as_srt(self._cues, bilingual).encode("utf-8")
        file = QSaveFile(name)
        if not file.open(QIODevice.OpenModeFlag.WriteOnly) or file.write(data) != len(data) or not file.commit():
            self._status("导出失败，请检查保存位置。")
            return
        self._dirty = not bilingual and self._translated > 0
        self._status(f"已导出 {len(self._cues)} 句")
