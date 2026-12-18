"""Modeless, opt-in Japanese speech subtitles. No audio enters the GUI process."""
from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import dataclass
import json
import logging
from pathlib import Path
import sys

from PyQt6.QtCore import QIODevice, QProcess, QSaveFile, QSignalBlocker, Qt, QTimer
from PyQt6.QtWidgets import (
    QAbstractItemView, QCheckBox, QComboBox, QFileDialog, QHBoxLayout,
    QHeaderView, QLabel, QPushButton, QScrollArea, QSizePolicy, QSpinBox,
    QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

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


def worker_command(source: str | None) -> tuple[str, list[str]]:
    entry = "--voice-worker" if getattr(sys, "frozen", False) else str(Path(__file__).with_name("voice_worker.py"))
    return sys.executable, [entry, *(["--file", source] if source else ["--live"])]


class VoiceWindow(QWidget):
    """One isolated ASR child, one serial translation queue, one exportable session."""

    def __init__(self, translator):
        super().__init__(None, Qt.WindowType.Window | Qt.WindowType.WindowStaysOnTopHint)
        self.setWindowTitle("语音字幕 · VNTL")
        self._translator = translator
        self._process: QProcess | None = None
        self._stop_timer = QTimer(self)
        self._stop_timer.setSingleShot(True)
        self._stop_timer.timeout.connect(self._force_stop)
        self._stopping = False
        self._failed = False
        self._done = False
        self._buffer = bytearray()
        self._source: str | None = None
        self._cues: list[Cue] = []
        self._pending: deque[int] = deque()
        self._task: asyncio.Task | None = None
        self._generation = 0
        self._remaining = 0
        self._translated = 0
        self._translate_note = ""
        self._can_fill = True
        self._dirty = False
        self._next_source: str | None = None
        self._build_ui()
        self._refresh()
        self.resize(790, 508)

    def _build_ui(self):
        self.setObjectName("speech")
        self.setStyleSheet("""
            QWidget#speech, QScrollArea, QWidget#caption {background:#171922}
            QLabel, QCheckBox {color:#d7dce8}
            QLabel#hint {color:#a7b1c6; font-size:12px}
            QLabel#state {color:#8adfd1; font-size:13px}
            QLabel#jp {font: 14pt "Yu Gothic"; color:#d6deee}
            QLabel#zh {font: bold 16pt "Microsoft YaHei UI"; color:#ffffff}
            QScrollArea {border:1px solid #343949; border-radius:6px}
            QPushButton, QComboBox, QSpinBox {
                background:#2a3040; border:1px solid #41495d; border-radius:5px;
                padding:6px 10px; color:#eff1f9; min-height:18px
            }
            QPushButton:hover {background:#374059}
            QPushButton#live {background:#75dbca; border-color:#75dbca; color:#122428; font-weight:bold}
            QPushButton#live:hover {background:#95efdd}
            QPushButton#stop {background:#592d3a; color:#ffd8da; border-color:#864452}
            QPushButton:disabled, QPushButton#live:disabled, QPushButton#stop:disabled,
            QSpinBox:disabled {background:#202331; border-color:#292d3c; color:#727b91}
            QComboBox QAbstractItemView {background:#2a3040; color:white; selection-background-color:#485270}
            QTableWidget {background:#1b1f2c; alternate-background-color:#202433;
                color:#e0e4f1; border:0; selection-background-color:#374764}
            QTableWidget::item {padding:4px}
            QTableWidget QLineEdit {background:#111722; color:#fff; border:1px solid #75dbca}
            QHeaderView::section {background:#292e3e; color:#adb9cf; border:0; padding:6px}
        """)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(9)

        def button(text, slot):
            widget = QPushButton(text)
            widget.clicked.connect(slot)
            widget.setCursor(Qt.CursorShape.PointingHandCursor)
            return widget

        self._live = button("听写系统声音", lambda: self._request(None))
        self._live.setObjectName("live")
        self._file = button("导入音视频…", self._choose_file)
        self._stop = button("停止", self._stop_clicked)
        self._stop.setObjectName("stop")
        self._compact = button("精简", self._toggle_compact)
        self._compact.setCheckable(True)
        self._state = QLabel("准备就绪")
        self._state.setObjectName("state")
        self._state.setTextFormat(Qt.TextFormat.PlainText)
        self._state.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self._state.setWordWrap(True)
        top = QHBoxLayout()
        top.addWidget(self._live)
        top.addWidget(self._file)
        top.addWidget(self._stop)
        top.addWidget(self._state, 1)
        top.addWidget(self._compact)
        layout.addLayout(top)

        self._options = QWidget()
        opts = QHBoxLayout(self._options)
        opts.setContentsMargins(0, 0, 0, 0)
        self._translate = QCheckBox("同时翻译中文（可能计费）")
        self._translate.toggled.connect(self._on_translate)
        self._limit = QSpinBox()
        self._limit.setRange(1, 500)
        self._limit.setValue(80)
        self._limit.setSuffix(" 句")
        self._limit.setToolTip("每轮最多请求此数量的中文翻译。到达上限后仍保留日文。")
        self._fill = button("补译缺失", self._fill_missing)
        self._fill.setToolTip("另开一批翻译请求，按上限从头补齐尚无中文的字幕。")
        opts.addWidget(self._translate)
        opts.addStretch()
        opts.addWidget(QLabel("每批上限"))
        opts.addWidget(self._limit)
        opts.addWidget(self._fill)
        layout.addWidget(self._options)
        self._hint = QLabel("听写默认播放设备的全部声音，不使用麦克风。首次下载约 164 MB 模型。\n"
                            "语音在本机识别，勾选翻译后会将识别文本及上下文发送到翻译模型。")
        self._privacy = self._hint.text()
        self._hint.setObjectName("hint")
        self._hint.setWordWrap(True)
        layout.addWidget(self._hint)
        self._confirm = QWidget()
        confirm = QHBoxLayout(self._confirm)
        confirm.setContentsMargins(0, 0, 0, 0)
        confirm.addWidget(QLabel("新任务将替换本轮未导出的字幕。"))
        confirm.addStretch()
        confirm.addWidget(button("保留字幕", self._cancel_new))
        confirm.addWidget(button("替换并开始", self._replace))
        self._confirm.hide()
        layout.addWidget(self._confirm)

        self._screen = QScrollArea()
        self._screen.setWidgetResizable(True)
        self._screen.setMinimumHeight(94)
        caption = QWidget()
        caption.setObjectName("caption")
        lines = QVBoxLayout(caption)
        lines.setAlignment(Qt.AlignmentFlag.AlignVCenter)
        self._jp = QLabel("等待日语语音")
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

        self._history = QTableWidget(0, 3)
        self._history.setHorizontalHeaderLabels(["时间", "日语原文", "中文翻译"])
        self._history.verticalHeader().hide()
        self._history.setAlternatingRowColors(True)
        self._history.setShowGrid(False)
        self._history.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self._history.itemChanged.connect(self._edited)
        self._edit_help = "双击日文或中文即可修改，回车保存，Esc 取消。修改日文会清空该句旧译文，不会自动翻译。"
        self._history.setToolTip(self._edit_help)
        self._history.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self._history.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Fixed)
        self._history.setColumnWidth(0, 88)
        self._history.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        layout.addWidget(self._history, 3)

        self._bottom = QWidget()
        footer = QHBoxLayout(self._bottom)
        footer.setContentsMargins(0, 0, 0, 0)
        self._count = QLabel()
        self._count.setWordWrap(True)
        footer.addWidget(self._count, 1)
        self._format = QComboBox()
        self._format.addItems(["日中双语", "仅日语"])
        self._export = button("导出 SRT…", self._save)
        footer.addWidget(self._format)
        footer.addWidget(self._export)
        layout.addWidget(self._bottom)

    def _toggle_compact(self, compact):
        if compact:
            self._full_size = self.size()
        for widget in (self._live, self._file, self._options, self._hint, self._history, self._bottom):
            widget.setVisible(not compact)
        self._compact.setText("展开" if compact else "精简")
        self.layout().activate()
        if compact:
            self.resize(self.width(), 166)
        else:
            self.resize(self._full_size)

    def _status(self, text):
        self._state.setText(text)
        self._state.setToolTip(text)

    def _refresh(self):
        active = self._process is not None or self._task is not None
        blocked = active or not self._confirm.isHidden()
        editing = bool(self._cues) and not blocked
        triggers = QAbstractItemView.EditTrigger
        self._history.setEditTriggers((triggers.DoubleClicked | triggers.EditKeyPressed)
                                      if editing else triggers.NoEditTriggers)
        self._hint.setText(self._privacy + ("\n" + self._edit_help if editing else ""))
        self._live.setEnabled(not blocked)
        self._file.setEnabled(not blocked)
        self._stop.setEnabled(active and not self._stopping)
        self._compact.setEnabled(self._confirm.isHidden())
        self._limit.setEnabled(not blocked)
        self._translate.setEnabled(not blocked or (active and self._translate.isChecked()))
        self._fill.setEnabled(not blocked and self._can_fill and self._translate.isChecked()
                              and self._translated < len(self._cues))
        self._export.setEnabled(bool(self._cues))
        self._count.setText(f"已识别 {len(self._cues)} 句   ·   已翻译 {self._translated} 句   {self._translate_note}")

    def _choose_file(self):
        name, _ = QFileDialog.getOpenFileName(
            self, "选取音视频文件", "", "音视频 (*.mp4 *.mkv *.mov *.webm *.avi *.mp3 *.wav *.flac *.m4a *.ogg *.aac *.opus);;所有文件 (*)")
        if name:
            self._request(name)

    def _request(self, source):
        if self._process or self._task:
            return
        if self._dirty:
            self._next_source = source
            self._confirm.show()
            self._refresh()
        else:
            self._start(source)

    def _cancel_new(self):
        self._next_source = None
        self._confirm.hide()
        self._refresh()

    def _replace(self):
        source = self._next_source
        self._cancel_new()
        self._start(source)

    def _start(self, source):
        self._source = source
        self._cues.clear()
        self._history.setRowCount(0)
        self._translated = 0
        self._dirty = self._failed = self._done = self._stopping = False
        self._can_fill = True
        self._remaining = self._limit.value()
        self._translate_note = ""
        self._buffer.clear()
        self._display("等待日语语音", "")
        self._status("正在启动本地识别…")
        proc = QProcess(self)
        self._process = proc
        proc.setStandardErrorFile(QProcess.nullDevice())
        proc.readyReadStandardOutput.connect(lambda: self._read(proc))
        proc.finished.connect(lambda code, status: self._finished(proc, code))
        proc.errorOccurred.connect(lambda error: self._process_error(proc, error))
        self._refresh()
        proc.start(*worker_command(source))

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
            if not self._stopping:
                self._status(text)
        elif kind == "cue":
            start, end = event["start"], event["end"]
            if type(start) is not int or type(end) is not int or not 0 <= start < end:
                raise ValueError
            if text.strip() and self._can_fill:
                self._append(Cue(start, end, text.strip()))
        else:
            raise ValueError

    def _finished(self, proc, code):
        if proc is not self._process:
            return
        self._stop_timer.stop()
        self._read(proc, final=True)
        self._process = None
        proc.deleteLater()
        if not self._failed:
            if self._stopping:
                self._status("已停止")
            elif code or not self._done:
                self._status("识别中断，请检查声音设备、模型或文件。")
            elif self._task:
                self._status("识别完成，正在翻译…")
            elif self._cues:
                self._status("识别完成")
            else:
                self._status("没有检测到人声")
        self._stopping = False
        self._refresh()

    def _display(self, jp, zh):
        self._jp.setText(jp)
        self._zh.setText(zh)
        self._zh.setVisible(bool(zh))
        self._screen.verticalScrollBar().setValue(0)

    def _append(self, cue):
        index = len(self._cues)
        self._cues.append(cue)
        self._dirty = True
        bar = self._history.verticalScrollBar()
        follow = bar.maximum() - bar.value() < 8
        self._history.insertRow(index)
        with QSignalBlocker(self._history):
            time_item = QTableWidgetItem(timestamp(cue.start)[:-4])
            time_item.setFlags(time_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
            self._history.setItem(index, 0, time_item)
            self._history.setItem(index, 1, QTableWidgetItem(cue.jp))
            self._history.setItem(index, 2, QTableWidgetItem(cue.zh))
        self._history.resizeRowToContents(index)
        if follow:
            self._history.scrollToBottom()
        self._display(cue.jp, "")
        if self._translate.isChecked() and not self._stopping:
            if not self._source and len(self._pending) >= 3:
                self._pending.popleft()
                self._translate_note = "积压句保留日文，可稍后补译"
            if len(self._pending) < self._remaining:
                self._pending.append(index)
                self._schedule()
            else:
                self._translate_note = "已达本批翻译上限"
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
        self._translated += int(bool(cue.zh)) - int(had_translation)
        self._dirty = True
        self._translate_note = ""
        self._history.resizeRowToContents(row)
        if row == len(self._cues) - 1:
            self._display(cue.jp, cue.zh)
        if col == 1 and had_translation:
            self._status("已清空旧译文" + ("，可手动补译" if self._can_fill else ""))
        else:
            self._status("字幕已修改")
        self._refresh()

    def _fill_missing(self):
        if not self._fill.isEnabled():
            return
        self._remaining = self._limit.value()
        for i, cue in enumerate(self._cues):
            if not cue.zh:
                self._pending.append(i)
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
                self._translate.setChecked(False)
                return
            self._task = loop.create_task(self._drain(self._generation), name="vntl-voice-translation")

    async def _drain(self, generation):
        # A stopped request may still return. Do not update a newer session or
        # let that late coroutine release the newer session's task handle.
        try:
            while self._pending and self._remaining > 0 and self._generation == generation:
                i = self._pending.popleft()
                cue = self._cues[i]
                recent = [(c.jp, c.zh) for c in self._cues[max(i - 3, 0):i] if c.zh]
                self._remaining -= 1
                zh = await self._translator.translate_caption(cue.jp, recent, game=self._source is None)
                if self._generation != generation:
                    return
                if not zh.strip():
                    raise ValueError("empty translation")
                cue.zh = zh.strip()
                self._translated += 1
                self._dirty = True
                with QSignalBlocker(self._history):
                    self._history.item(i, 2).setText(cue.zh)
                self._history.resizeRowToContents(i)
                if i == len(self._cues) - 1:
                    self._display(cue.jp, cue.zh)
                self._refresh()
                if self._pending:
                    await asyncio.sleep(0.1)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            if generation == self._generation:
                logger.warning("Voice translation paused (%s)", type(exc).__name__)
                self._translate_note = "翻译失败，请检查模型后补译"
                self._status("翻译暂停，已保留日文")
                self._translate.setChecked(False)
        finally:
            if self._generation == generation:
                self._task = None
                if self._process is None and not self._failed:
                    self._status("已完成")
                self._refresh()

    def _on_translate(self, enabled):
        if not enabled:
            self._generation += 1
            self._pending.clear()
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
        self._refresh()

    def _stop_clicked(self):
        self._translate.setChecked(False)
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
        self._cancel_new()
        self._stop_clicked()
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
