"""Session counters for calls that have produced a provider response."""
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtWidgets import (
    QAbstractItemView, QHeaderView, QLabel, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

ROLES = {
    "screen_translation": "识屏合译", "voice_review": "单句语音复听",
    "translation": "日译中", "read_screen": "识屏", "summary": "剧情摘要",
    "viewport": "窗口标定", "scene": "场景观察", "voice": "语音翻译",
}


class UsageWindow(QWidget):
    def __init__(self, usage):
        super().__init__(None, Qt.WindowType.Window | Qt.WindowType.WindowStaysOnTopHint)
        self.setWindowTitle("VNTL · 本次运行用量")
        self.setObjectName("usage")
        self.setStyleSheet("""
            QWidget#usage {background:#171922}
            QLabel {color:#adb9cf}
            QLabel#totals {color:#8adfd1; font-size:16px; font-weight:600}
            QTableWidget {background:#1b1f2c; alternate-background-color:#202433;
                color:#e0e4f1; border:0; selection-background-color:#374764}
            QTableWidget::item {padding:4px}
            QHeaderView::section {background:#292e3e; color:#adb9cf; border:0; padding:6px}
        """)
        self.resize(740, 370)
        self.setMinimumSize(620, 240)
        self.usage = usage
        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 16, 18, 16)
        layout.setSpacing(12)
        self.title = QLabel()
        self.title.setObjectName("totals")
        layout.addWidget(self.title)
        self.table = QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(["任务", "接口", "请求", "输入", "输出", "缓存命中", "截断"])
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setAlternatingRowColors(True)
        self.table.verticalHeader().hide()
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.setShowGrid(False)
        layout.addWidget(self.table)
        self.note = QLabel()
        self.note.setWordWrap(True)
        layout.addWidget(self.note)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.refresh)

    def showEvent(self, event):
        super().showEvent(event)
        self.refresh()
        self.timer.start(1500)

    def hideEvent(self, event):
        self.timer.stop()
        super().hideEvent(event)

    def refresh(self):
        rows = list(self.usage.items())
        self.table.setRowCount(len(rows))
        calls = measured = prompt = output = 0
        for i, ((provider, role), row) in enumerate(rows):
            calls += row.calls
            measured += row.measured
            prompt += row.prompt
            output += row.completion
            values = (ROLES.get(role, role), provider, str(row.calls),
                      f"{row.prompt:,}" if row.measured else "—",
                      f"{row.completion:,}" if row.measured else "—",
                      f"{row.hit:,}" if row.cached_reports else "—", str(row.truncated))
            for j, value in enumerate(values):
                item = QTableWidgetItem(value)
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.table.setItem(i, j, item)
        self.title.setText(f"{calls} 次请求     输入 {prompt:,}     输出 {output:,} tokens")
        self.note.setText(
            f"{measured} / {calls} 次响应返回完整用量。缓存命中已计入输入，缺失字段显示 —。"
            "本地识字、语音识别和重复截图复用无需模型请求。实际扣费以服务商账单为准。"
        )
