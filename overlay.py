from __future__ import annotations

import logging
import os
import sys

from PyQt6 import sip
from PyQt6.QtCore import Qt, QPoint, QSize, QTimer, QEvent
from PyQt6.QtGui import QColor, QFont, QPainter
from PyQt6.QtWidgets import (
    QAbstractItemView, QApplication, QButtonGroup, QDialog, QDialogButtonBox,
    QFileDialog, QFrame, QHeaderView, QHBoxLayout, QLabel, QLineEdit, QListWidget,
    QListWidgetItem, QMessageBox, QPushButton, QRadioButton, QTextEdit,
    QScrollArea, QSizePolicy, QTabWidget, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget,
)

from config import Config, OverlayConfig
from context_manager import DialogueLine
from hooker import HookerService, StreamState
from screenshot_service import ScreenshotService
from ruby_label import RubyLabel
from process_catalog import ProcessEntry, list_process_entries
from background_layer import BackgroundLayer, FOREGROUND_KEY

_NATIVE_WINDOW_OPACITY = sys.platform == "win32"
logger = logging.getLogger(__name__)


class _ResizeGrip(QWidget):
    """Bottom-right resize handle; works on both Wayland and X11."""

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.setCursor(Qt.CursorShape.SizeFDiagCursor)
        self._sizing = False
        self._press_pos: QPoint | None = None
        self._press_size: QSize | None = None

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        if getattr(self.window(), "_background_layer", None) is not None:
            painter.fillRect(self.rect(), QColor(34, 34, 45))
        color = QColor(180, 180, 180, 160)
        painter.setPen(color)
        w, h = self.width(), self.height()
        for offset in (4, 8, 12):
            painter.drawLine(w - offset, h, w, h - offset)
        painter.end()

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._sizing = True
            self._press_pos = event.globalPosition().toPoint()
            self._press_size = self.window().size()

    def mouseMoveEvent(self, event) -> None:
        if self._sizing and event.buttons() & Qt.MouseButton.LeftButton:
            delta = event.globalPosition().toPoint() - self._press_pos
            win = self.window()
            win.resize(
                max(win.minimumWidth(),  self._press_size.width()  + delta.x()),
                max(win.minimumHeight(), self._press_size.height() + delta.y()),
            )

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._sizing = False


class _ContextPopup(QFrame):
    """
    Context menu rendered as a top-level Popup window so it can extend
    beyond the overlay's bounds. Qt auto-dismisses it on click-outside.
    """

    _BTN_STYLE = (
        "QPushButton { background: transparent; color: #e0e0e0; border: none;"
        "  text-align: left; padding: 5px 14px; border-radius: 3px; }"
        "QPushButton:hover { background-color: #2e2e3e; }"
    )

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent, Qt.WindowType.Popup)
        self.setStyleSheet(
            "QFrame { background-color: #141419; border: 1px solid #3a3a4a;"
            "  border-radius: 4px; }"
        )
        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(4, 4, 4, 4)
        self._layout.setSpacing(2)
        self.hide()

    def add_action(self, text: str, callback) -> QPushButton:
        btn = QPushButton(text, self)
        btn.setStyleSheet(self._BTN_STYLE)
        btn.clicked.connect(self.hide)
        btn.clicked.connect(callback)
        self._layout.addWidget(btn)
        return btn

    def add_separator(self) -> None:
        sep = QFrame(self)
        sep.setFrameShape(QFrame.Shape.HLine)
        sep.setStyleSheet("background-color: #2a2a3a; max-height: 1px; margin: 2px 4px;")
        self._layout.addWidget(sep)

    def popup_at(self, pos: QPoint) -> None:
        """Show at local `pos`, converted to global screen coordinates."""
        self.adjustSize()
        p = self.parentWidget()
        global_pos = p.mapToGlobal(pos)
        screen = p.screen()
        if screen:
            sg = screen.availableGeometry()
            x = min(global_pos.x(), sg.right()  - self.width())
            y = min(global_pos.y(), sg.bottom() - self.height())
            global_pos = QPoint(max(sg.left(), x), max(sg.top(), y))
        self.move(global_pos)
        self.show()
        self.raise_()


class BacklogWindow(QWidget):
    """
    In-session backlog showing all translated lines (JP + EN) since launch.
    In-memory only — not persisted to disk.
    """

    def __init__(self, ov_cfg: OverlayConfig, parent=None) -> None:
        super().__init__(parent, Qt.WindowType.Window | Qt.WindowType.WindowStaysOnTopHint)
        self.setWindowTitle("翻译历史")
        self.resize(420, 540)
        self._ov_cfg = ov_cfg
        self._entries: list[tuple[RubyLabel, QLabel]] = []
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self._scroll = QScrollArea(self)
        self._scroll.setWidgetResizable(True)
        self._scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._container = QWidget()
        self._inner = QVBoxLayout(self._container)
        self._inner.setContentsMargins(10, 8, 10, 8)
        self._inner.setSpacing(0)
        self._inner.addStretch()
        self._scroll.verticalScrollBar().rangeChanged.connect(
            lambda _min, _max: self._scroll.verticalScrollBar().setValue(_max)
        )
        self._scroll.setWidget(self._container)
        layout.addWidget(self._scroll)
        self._apply_bg()

    def _apply_bg(self) -> None:
        r, g, b, a = self._ov_cfg.bg_color
        self._scroll.setStyleSheet(
            f"QScrollArea {{ background: rgba({r},{g},{b},{a}); border: none; }}"
        )
        self._container.setStyleSheet(f"background: rgba({r},{g},{b},{a});")

    def append_entry(self, jp: str, en: str) -> None:
        if self._entries:
            sep = QFrame(self._container)
            sep.setFrameShape(QFrame.Shape.HLine)
            sep.setStyleSheet(
                "background-color: rgba(80,80,80,80); max-height: 1px; margin: 4px 0;"
            )
            self._inner.insertWidget(self._inner.count() - 1, sep)

        ov = self._ov_cfg
        _selectable = (
            Qt.TextInteractionFlag.TextSelectableByMouse
            | Qt.TextInteractionFlag.TextSelectableByKeyboard
        )
        jp_lbl = RubyLabel(jp, self._container, furigana_enabled=ov.jp_furigana_enabled)
        r, g, b, a = ov.jp_color
        jp_lbl.setStyleSheet(
            f"color: rgba({r},{g},{b},{a}); "
            f"font-family: '{ov.jp_font_family}'; font-size: {ov.jp_font_size}pt;"
        )
        jp_lbl.setWordWrap(True)
        jp_lbl.setTextInteractionFlags(_selectable)

        en_lbl = QLabel(en, self._container)
        r, g, b, a = ov.en_color
        en_lbl.setStyleSheet(
            f"color: rgba({r},{g},{b},{a}); "
            f"font-family: '{ov.en_font_family}'; font-size: {ov.en_font_size}pt;"
        )
        en_lbl.setWordWrap(True)
        en_lbl.setTextInteractionFlags(_selectable)

        self._inner.insertWidget(self._inner.count() - 1, jp_lbl)
        self._inner.insertWidget(self._inner.count() - 1, en_lbl)
        self._entries.append((jp_lbl, en_lbl))

    def update_last_entry(self, en: str) -> None:
        """Replace the EN text of the most recent backlog entry in-place."""
        if self._entries:
            self._entries[-1][1].setText(en)

    def refresh_appearance(self, ov_cfg: OverlayConfig) -> None:
        self._ov_cfg = ov_cfg
        self._apply_bg()
        for jp_lbl, en_lbl in self._entries:
            jp_lbl.setFuriganaEnabled(ov_cfg.jp_furigana_enabled)
            r, g, b, a = ov_cfg.jp_color
            jp_lbl.setStyleSheet(
                f"color: rgba({r},{g},{b},{a}); "
                f"font-family: '{ov_cfg.jp_font_family}'; font-size: {ov_cfg.jp_font_size}pt;"
            )
            r, g, b, a = ov_cfg.en_color
            en_lbl.setStyleSheet(
                f"color: rgba({r},{g},{b},{a}); "
                f"font-family: '{ov_cfg.en_font_family}'; font-size: {ov_cfg.en_font_size}pt;"
            )


class ContextViewerWindow(QWidget):
    """
    Tabbed window showing stored story memory before request budgeting:
    - Summary tab: the compressed story/character reference produced by the summarizer.
    - History tab: recent Japanese and Chinese lines with visual cues.
    """

    def __init__(self, ov_cfg: OverlayConfig, parent=None) -> None:
        super().__init__(parent, Qt.WindowType.Window | Qt.WindowType.WindowStaysOnTopHint)
        self.setWindowTitle("剧情记忆")
        self.resize(520, 620)
        self._ov_cfg = ov_cfg
        self._history_entries: list[tuple[QLabel | None, RubyLabel, QLabel]] = []
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        self._tabs = QTabWidget(self)
        layout.addWidget(self._tabs)

        # --- Summary tab ---
        self._summary_edit = QTextEdit()
        self._summary_edit.setReadOnly(True)
        self._summary_edit.setPlaceholderText(
            "还没有剧情摘要。\n\n"
            "近期记录达到阈值后会自动在后台整理，也可以右键选择“整理剧情摘要”。"
        )
        self._tabs.addTab(self._summary_edit, "剧情摘要")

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

        self._apply_style()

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
        self._history_container.setStyleSheet(f"background: {bg_css};")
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
        if text:
            self._summary_edit.setMarkdown(text)
        else:
            self._summary_edit.clear()

    def set_history(self, lines: list[DialogueLine]) -> None:
        # Clear existing entries
        for scene_lbl, jp_lbl, en_lbl in self._history_entries:
            for w in (scene_lbl, jp_lbl, en_lbl):
                if w is not None:
                    w.deleteLater()
        # Remove all widgets except the trailing stretch
        while self._history_inner.count() > 1:
            item = self._history_inner.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        self._history_entries.clear()

        for i, line in enumerate(lines):
            if i > 0:
                sep = QFrame(self._history_container)
                sep.setFrameShape(QFrame.Shape.HLine)
                sep.setStyleSheet(
                    "background-color: rgba(80,80,80,80); max-height: 1px; margin: 4px 0;"
                )
                self._history_inner.insertWidget(self._history_inner.count() - 1, sep)

            _selectable = (
                Qt.TextInteractionFlag.TextSelectableByMouse
                | Qt.TextInteractionFlag.TextSelectableByKeyboard
            )
            scene_lbl: QLabel | None = None
            if line.scene_description:
                scene_lbl = QLabel(f"场景观察：{line.scene_description}", self._history_container)
                scene_lbl.setTextFormat(Qt.TextFormat.PlainText)
                scene_lbl.setWordWrap(True)
                scene_lbl.setTextInteractionFlags(_selectable)
                self._history_inner.insertWidget(self._history_inner.count() - 1, scene_lbl)

            jp_lbl = RubyLabel(line.jp, self._history_container,
                               furigana_enabled=self._ov_cfg.jp_furigana_enabled)
            jp_lbl.setWordWrap(True)
            jp_lbl.setTextInteractionFlags(_selectable)
            if not line.jp:
                jp_lbl.hide()
            translation = line.en or ("原文待译" if line.jp else "场景观察（无台词）")
            en_lbl = QLabel(translation, self._history_container)
            en_lbl.setTextFormat(Qt.TextFormat.PlainText)
            en_lbl.setWordWrap(True)
            en_lbl.setTextInteractionFlags(_selectable)
            self._history_inner.insertWidget(self._history_inner.count() - 1, jp_lbl)
            self._history_inner.insertWidget(self._history_inner.count() - 1, en_lbl)

            self._history_entries.append((scene_lbl, jp_lbl, en_lbl))
            self._style_entry(scene_lbl, jp_lbl, en_lbl)

    def refresh_appearance(self, ov_cfg: OverlayConfig) -> None:
        self._ov_cfg = ov_cfg
        self._apply_style()


class OverlayWindow(QWidget):
    """
    Always-on-top, semi-transparent overlay that displays Japanese text
    and its English translation.

    - Frameless, draggable, resizable via a size grip in the bottom-right corner.
    - Gear button (⚙) in the top-right corner opens the settings dialog.
    - Shows a loading indicator while translation is in progress.
    - Can be toggled visible/hidden.
    - Position, size, and colors are saved to Config.
    """

    _HANDLE_SIZE = 16  # Resize grip area in px

    def __init__(self, cfg: Config, save_fn,
                 save_context_fn, load_context_fn,
                 clear_context_fn, compact_context_fn,
                 hooker: HookerService,
                 screenshot_service: ScreenshotService,
                 get_context_fn=None, request_screen_fn=None, translator=None) -> None:
        super().__init__()
        self._cfg = cfg
        self._save_fn = save_fn
        self._save_context_fn = save_context_fn
        self._load_context_fn = load_context_fn
        self._clear_context_fn = clear_context_fn
        self._compact_context_fn = compact_context_fn
        self._hooker = hooker
        self._screenshot_service = screenshot_service
        self._get_context_fn = get_context_fn or (lambda: (None, []))
        self._request_screen_fn = request_screen_fn or (lambda: None)
        self._translator = translator
        self._voice_window = None
        self._usage_window = None
        self._drag_pos: QPoint | None = None
        self._backlog: list[tuple[str, str]] = []
        self._backlog_win: BacklogWindow | None = None
        self._context_viewer: ContextViewerWindow | None = None
        self._retry_fn = None
        self.is_busy = False
        self._observation_status_text = "等待选择游戏窗口"
        self.controller_status_fn = lambda: "手柄监听尚未启动"
        self._settings_dialog = None
        self._background_layer = None

        self._setup_window()
        self._setup_ui()
        self.setGeometry(
            cfg.overlay.x, cfg.overlay.y,
            cfg.overlay.width, cfg.overlay.height,
        )
        if self._native_window_opacity:
            self._background_layer = BackgroundLayer(self)
            self._background_layer.set_color(cfg.overlay.bg_color)
            self._background_layer.enable_foreground()

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------

    def _setup_window(self) -> None:
        self.update_game_title()
        self.setWindowFlags(
            Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowMinimizeButtonHint
            | Qt.WindowType.Window
        )
        self._native_window_opacity = _NATIVE_WINDOW_OPACITY
        if self._native_window_opacity:
            # A color-key foreground and separate native-alpha backdrop preserve
            # capture exclusion while keeping text independent of background alpha.
            self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, False)
            self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground, False)
            self.setWindowOpacity(1.0)
        else:
            self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.setMinimumSize(510, 150)

    def _setup_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 36, 12, 10)
        layout.setSpacing(4)

        # Ruby needs extra vertical space. A scrollable text area keeps every
        # line reachable even in a short floating window or with large fonts.
        self._subtitle_scroll = QScrollArea(self)
        self._subtitle_scroll.setWidgetResizable(True)
        self._subtitle_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._subtitle_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._subtitle_scroll.setStyleSheet("QScrollArea { background: transparent; border: none; }")
        self._subtitle_scroll.viewport().setAutoFillBackground(False)
        self._subtitle_container = QWidget()
        self._subtitle_container.setAutoFillBackground(False)
        self._subtitle_layout = QVBoxLayout(self._subtitle_container)
        self._subtitle_layout.setContentsMargins(0, 0, 0, 0)
        self._subtitle_layout.setSpacing(4)
        self._subtitle_scroll.setWidget(self._subtitle_container)
        # setWidget enables autofill, so turn it off after assigning the child.
        self._subtitle_container.setAutoFillBackground(False)
        self._subtitle_container.setStyleSheet("background: transparent;")
        layout.addWidget(self._subtitle_scroll, 1)

        # Japanese text — small, dimmed
        self._jp_label = RubyLabel("", furigana_enabled=self._cfg.overlay.jp_furigana_enabled)
        r, g, b, a = self._cfg.overlay.jp_color
        self._jp_label.setStyleSheet(
            f"color: rgba({r},{g},{b},{a}); "
            f"font-family: '{self._cfg.overlay.jp_font_family}'; "
            f"font-size: {self._cfg.overlay.jp_font_size}pt;"
        )
        self._jp_label.setWordWrap(True)
        self._jp_label.setAlignment(Qt.AlignmentFlag.AlignLeft)
        self._jp_label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self._subtitle_layout.addWidget(self._jp_label)

        # English translation — larger, bright
        self._en_label = QLabel(
            "先选择游戏或模拟器窗口。开启观察会在后台预译，暂停时按 Ctrl+Alt+T 才识屏。\n"
            "没有文字的对白可用下方「语音字幕」。"
        )
        self._en_label.setTextFormat(Qt.TextFormat.PlainText)
        r, g, b, a = self._cfg.overlay.en_color
        self._en_label.setStyleSheet(
            f"color: rgba({r},{g},{b},{a}); "
            f"font-family: '{self._cfg.overlay.en_font_family}'; "
            f"font-size: {self._cfg.overlay.en_font_size}pt;"
        )
        self._en_label.setWordWrap(True)
        self._en_label.setAlignment(Qt.AlignmentFlag.AlignLeft)
        self._en_label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self._subtitle_layout.addWidget(self._en_label)
        self._subtitle_layout.addStretch()
        self._subtitle_layout_timer = QTimer(self)
        self._subtitle_layout_timer.setSingleShot(True)
        self._subtitle_layout_timer.timeout.connect(self._sync_subtitle_heights)
        self._subtitle_container.installEventFilter(self)
        self._subtitle_scroll.viewport().installEventFilter(self)
        self._subtitle_layout_timer.start(0)

        # Background activity has its own footer and never replaces subtitles.
        self._status_layout = QHBoxLayout()
        self._status_layout.setSpacing(6)
        layout.addLayout(self._status_layout)
        grip = _ResizeGrip(self)
        grip.setFixedSize(self._HANDLE_SIZE, self._HANDLE_SIZE)

        # Gear button — absolutely positioned top-right, NOT in the layout
        self._gear_btn = QPushButton("⚙", self)
        self._gear_btn.setFixedSize(22, 22)
        self._gear_btn.setStyleSheet(
            "QPushButton {"
            "  color: rgba(200,200,200,160);"
            "  background: transparent;"
            "  border: none;"
            "  font-size: 14px;"
            "}"
            "QPushButton:hover { color: rgba(255,255,255,230); }"
        )
        self._gear_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._gear_btn.clicked.connect(self._open_settings)

        self._exit_btn = QPushButton("✕", self)
        self._exit_btn.setFixedSize(22, 22)
        self._exit_btn.setStyleSheet(
            "QPushButton { color: rgba(200,200,200,160); background: transparent;"
            "  border: none; font-size: 13px; }"
            "QPushButton:hover { color: rgba(255,100,100,230); }"
        )
        self._exit_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._exit_btn.clicked.connect(QApplication.instance().quit)

        self._minimize_btn = QPushButton("−", self)
        self._minimize_btn.setFixedSize(22, 22)
        self._minimize_btn.setStyleSheet(self._gear_btn.styleSheet())
        self._minimize_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._minimize_btn.setToolTip("最小化到任务栏（Ctrl+Alt+H 恢复）")
        self._minimize_btn.setAccessibleName("最小化窗口")
        self._minimize_btn.clicked.connect(self.showMinimized)

        self._backlog_btn = QPushButton("≡", self)
        self._backlog_btn.setFixedSize(22, 22)
        self._backlog_btn.setStyleSheet(
            "QPushButton { color: rgba(200,200,200,160); background: transparent;"
            "  border: none; font-size: 15px; }"
            "QPushButton:hover { color: rgba(255,255,255,230); }"
        )
        self._backlog_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._backlog_btn.clicked.connect(self._toggle_backlog)

        self._context_btn = QPushButton("Σ", self)
        self._context_btn.setFixedSize(22, 22)
        self._context_btn.setStyleSheet(
            "QPushButton { color: rgba(200,200,200,160); background: transparent;"
            "  border: none; font-size: 14px; }"
            "QPushButton:hover { color: rgba(255,255,255,230); }"
        )
        self._context_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._context_btn.clicked.connect(self._toggle_context_viewer)

        self._retry_btn = QPushButton("\u21bb", self)
        self._retry_btn.setFixedSize(22, 22)
        self._retry_btn.setStyleSheet(
            "QPushButton { color: rgba(220,100,60,220); background: transparent;"
            "  border: none; font-size: 15px; }"
            "QPushButton:hover { color: rgba(255,140,80,255); }"
        )
        self._retry_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._retry_btn.clicked.connect(self._on_retry_clicked)
        self._retry_btn.hide()
        self._capture_btn = QPushButton("识屏翻译", self)
        self._capture_btn.setGeometry(10, 4, 86, 24)
        self._capture_btn.setToolTip("翻译当前游戏画面（Ctrl+Alt+T）")
        self._capture_btn.setStyleSheet("QPushButton {color: white; background: #424271; border: 0; border-radius: 4px;} QPushButton:hover {background: #5a5a92;}")
        self._capture_btn.clicked.connect(self._request_screen_fn)
        self._window_btn = QPushButton("选择游戏窗口", self)
        self._window_btn.setGeometry(104, 4, 100, 24)
        self._window_btn.setToolTip("选择 DuckStation、ePSXe 等游戏窗口；仅截图，不注入模拟器")
        self._window_btn.setStyleSheet(self._capture_btn.styleSheet())
        self._window_btn.clicked.connect(self._attach_screenshot)
        self._translation_mode_btn = QPushButton(self)
        self._translation_mode_btn.setGeometry(212, 4, 62, 24)
        self._translation_mode_btn.setStyleSheet(self._capture_btn.styleSheet())
        self._translation_mode_btn.clicked.connect(self._toggle_translation_mode)
        self._observation_btn = QPushButton(self)
        self._observation_btn.setGeometry(280, 4, 66, 24)
        self._observation_btn.setStyleSheet(self._capture_btn.styleSheet())
        self._observation_btn.clicked.connect(self._toggle_observation)
        self._position_top_buttons()

        # Legacy scene-change indicator, hidden until the first capture.
        self._scene_diff_label = QLabel("", self)
        self._scene_diff_label.setStyleSheet(
            "color: rgba(150,150,150,130); font-size: 9px; background: transparent;"
        )
        self._scene_diff_label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self._scene_diff_label.hide()

        # Summarization indicator beside the scene-change indicator.
        self._summ_label = QLabel("∑", self)
        self._summ_label.setStyleSheet(
            "color: rgba(220,190,80,230); font-size: 9px; background: transparent;"
        )
        self._summ_label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self._summ_label.hide()
        self._summ_timer = QTimer(self)
        self._summ_timer.setSingleShot(True)
        self._summ_timer.timeout.connect(self._summ_label.hide)

        self._observation_status_label = QLabel(self)
        self._observation_status_label.setTextFormat(Qt.TextFormat.PlainText)
        self._observation_status_label.setStyleSheet(
            "color: rgba(190,190,210,210); font-size: 10px; background: transparent;"
        )
        self._observation_status_label.setMinimumWidth(0)
        self._observation_status_label.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred,
        )
        self._status_layout.addWidget(self._scene_diff_label)
        self._status_layout.addWidget(self._summ_label)
        self._status_layout.addWidget(self._observation_status_label, 1)
        for caption, slot in (("语音字幕", self._open_voice), ("用量", self._open_usage)):
            button = QPushButton(caption, self)
            button.setFixedHeight(19)
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            button.setStyleSheet(
                "QPushButton { background: rgba(100,135,200,42); color: #bfd9ff;"
                "font-size: 11px; border: none; padding: 1px 7px; border-radius: 4px; }"
                "QPushButton:hover { background: #3d5981; color: white; }"
            )
            button.clicked.connect(slot)
            button.setEnabled(self._translator is not None)
            self._status_layout.addWidget(button)
        self._status_layout.addWidget(grip)
        self.update_observation_controls()

        # Inline context popup (right-click menu, Wayland-compatible)
        self._ctx_popup = _ContextPopup(self)
        self._ctx_popup.add_action("识屏翻译当前画面", self._request_screen_fn)
        self._ctx_popup.add_action("选择游戏窗口", self._attach_screenshot)
        self._ctx_popup.add_action("保存剧情记忆…",    self._save_context)
        self._ctx_popup.add_action("载入剧情记忆…",    self._load_context)
        self._ctx_popup.add_action("清空剧情记忆（切换存档／路线）", self._on_clear_context)
        self._ctx_popup.add_action("整理剧情摘要", self._compact_context_fn)
        self._ctx_popup.add_action("连接文字钩子（PC 视觉小说）…", self._attach_process)
        self._streams_btn = self._ctx_popup.add_action(
            "选择文字流…", self._pick_streams
        )
        self._ctx_popup.add_action("显示／隐藏浮窗（Ctrl+Alt+H）", self.toggle_visible)

    def _position_top_buttons(self) -> None:
        exit_x = self.width() - self._exit_btn.width() - 4
        self._exit_btn.move(exit_x, 4)
        minimize_x = exit_x - self._minimize_btn.width() - 4
        self._minimize_btn.move(minimize_x, 4)
        gear_x = minimize_x - self._gear_btn.width() - 4
        self._gear_btn.move(gear_x, 4)
        backlog_x = gear_x - self._backlog_btn.width() - 4
        self._backlog_btn.move(backlog_x, 4)
        context_x = backlog_x - self._context_btn.width() - 4
        self._context_btn.move(context_x, 4)
        self._retry_btn.move(context_x - self._retry_btn.width() - 4, 4)

    def _position_scene_diff_label(self) -> None:
        self._status_layout.invalidate()

    def _position_summ_label(self) -> None:
        self._status_layout.invalidate()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def _open_voice(self):
        if self._voice_window is None:
            from voice_window import VoiceWindow
            self._voice_window = VoiceWindow(self._translator, self._screenshot_service.audio_target)
        else:
            self._voice_window.target_changed()
        self._voice_window.showNormal()
        self._voice_window.raise_()

    def voice_target_changed(self):
        if self._voice_window is not None:
            self._voice_window.target_changed()

    def stop_voice(self, shutdown=False):
        if self._voice_window is not None:
            if shutdown:
                self._voice_window.shutdown()
            else:
                self._voice_window.stop()

    def _open_usage(self):
        if self._usage_window is None:
            from usage_window import UsageWindow
            self._usage_window = UsageWindow(self._translator.usage)
        self._usage_window.showNormal()
        self._usage_window.raise_()

    def update_game_title(self) -> None:
        title = self._cfg.game_title.strip()
        self.setWindowTitle("VNTL 日译中" + (f" · {title}" if title else ""))

    def set_observation_status(self, text: str) -> None:
        """Report background work without changing subtitles or foreground busy state."""
        self._observation_status_text = str(text)
        self.update_observation_controls()

    def update_observation_controls(self) -> None:
        automatic = self._cfg.translation_mode == "auto"
        self._translation_mode_btn.setText("自动显示" if automatic else "手动显示")
        self._translation_mode_btn.setToolTip(
            "新台词译好后自动显示；点击切换为手动显示。" if automatic else
            "后台观察并预译，按翻译键显示中文；点击切换为自动显示。"
        )
        enabled = self._cfg.observation_enabled
        self._observation_btn.setText("观察开启" if enabled else "观察暂停")
        self._observation_btn.setToolTip(
            "点击暂停后台识屏、场景观察和预译。" if enabled else
            "点击恢复后台观察；选择游戏窗口后才会开始。"
        )
        status = self._observation_status_text if enabled else "后台观察已暂停"
        self._observation_status_label.setText(status)
        self._observation_status_label.setToolTip(status)

    def _toggle_translation_mode(self) -> None:
        self._cfg.translation_mode = "manual" if self._cfg.translation_mode == "auto" else "auto"
        self._save_fn(self._cfg)
        self.update_observation_controls()

    def _toggle_observation(self) -> None:
        self._cfg.observation_enabled = not self._cfg.observation_enabled
        if self._cfg.observation_enabled:
            self._observation_status_text = "等待后台观察"
        self._save_fn(self._cfg)
        self.update_observation_controls()

    def set_busy(self, busy: bool) -> None:
        self.is_busy = busy
        for widget in (self._capture_btn, self._window_btn, self._gear_btn,
                       self._ctx_popup, self._retry_btn,
                       self._translation_mode_btn, self._observation_btn):
            widget.setEnabled(not busy)

    def update_text(self, jp: str, en: str, replace_last: bool = False) -> None:
        """Display a new translated line."""
        self._jp_label.setText(jp)
        self._en_label.setText(en)
        self._subtitle_scroll.verticalScrollBar().setValue(0)
        r, g, b, a = self._cfg.overlay.en_color
        self._en_label.setStyleSheet(
            f"color: rgba({r},{g},{b},{a}); "
            f"font-family: '{self._cfg.overlay.en_font_family}'; "
            f"font-size: {self._cfg.overlay.en_font_size}pt;"
        )
        if replace_last and self._backlog:
            self._backlog[-1] = (jp, en)
            if self._backlog_win is not None:
                self._backlog_win.update_last_entry(en)
        else:
            self._backlog.append((jp, en))
            if self._backlog_win is not None:
                self._backlog_win.append_entry(jp, en)

    def show_loading(self, message: str = "正在翻译…") -> None:
        """Show a status indicator while an async LLM call is in flight."""
        self._retry_btn.setEnabled(False)
        self._en_label.setText(message)
        self._en_label.setStyleSheet(
            f"color: rgba(180, 180, 180, 180); "
            f"font-family: '{self._cfg.overlay.en_font_family}'; "
            f"font-size: {self._cfg.overlay.en_font_size}pt;"
        )

    def toggle_visible(self) -> None:
        if self.settings_open:
            return  # Keep the editor (or its color picker) in place.
        if self.isMinimized():
            self.showNormal()
        elif self.isVisible():
            self.hide()
        else:
            self.show()

    def show_compact_indicator(self) -> None:
        """Flash the summarization indicator for 3 seconds (clears any error state)."""
        self._summ_label.setStyleSheet(
            "color: rgba(220,190,80,230); font-size: 9px; background: transparent;"
        )
        self._position_summ_label()
        self._summ_label.show()
        self._summ_timer.start(3000)

    def show_compact_error(self) -> None:
        """Show ∑ persistently in red to signal summarization failure."""
        self._summ_timer.stop()
        self._summ_label.setStyleSheet(
            "color: rgba(220,80,80,230); font-size: 9px; background: transparent;"
        )
        self._position_summ_label()
        self._summ_label.show()

    def restore_display(self) -> None:
        """Re-display the last backlog entry after a loading state."""
        self._retry_btn.setEnabled(True)
        if self._backlog:
            jp, en = self._backlog[-1]
            self._jp_label.setText(jp)
            r, g, b, a = self._cfg.overlay.en_color
            self._en_label.setText(en)
            self._en_label.setStyleSheet(
                f"color: rgba({r},{g},{b},{a}); "
                f"font-family: '{self._cfg.overlay.en_font_family}'; "
                f"font-size: {self._cfg.overlay.en_font_size}pt;"
            )

    def show_error_text(self, jp: str, message: str) -> None:
        """Display an error message without adding it to the backlog."""
        self._jp_label.setText(jp)
        self._en_label.setText(message)
        r, g, b, a = self._cfg.overlay.en_color
        self._en_label.setStyleSheet(
            f"color: rgba({r},{g},{b},{a}); "
            f"font-family: '{self._cfg.overlay.en_font_family}'; "
            f"font-size: {self._cfg.overlay.en_font_size}pt;"
        )

    def show_retry_button(self, retry_fn, is_error: bool = False) -> None:
        """Show the ↻ retry button; retry_fn is a zero-arg callable."""
        self._retry_fn = retry_fn
        if is_error:
            self._retry_btn.setStyleSheet(
                "QPushButton { color: rgba(220,100,60,220); background: transparent;"
                "  border: none; font-size: 15px; }"
                "QPushButton:hover { color: rgba(255,140,80,255); }"
            )
        else:
            self._retry_btn.setStyleSheet(
                "QPushButton { color: rgba(200,200,200,160); background: transparent;"
                "  border: none; font-size: 15px; }"
                "QPushButton:hover { color: rgba(255,255,255,230); }"
            )
        self._retry_btn.setEnabled(True)
        self._position_top_buttons()
        self._retry_btn.show()

    def hide_retry_button(self) -> None:
        """Hide the ↻ retry button and clear any pending retry."""
        self._retry_btn.hide()
        self._retry_fn = None

    def set_scene_describe_error(self) -> None:
        """Turn the Δ label red to signal a describe_scene failure."""
        self._scene_diff_label.setStyleSheet(
            "color: rgba(220,80,80,200); font-size: 9px; background: transparent;"
        )
        self._scene_diff_label.setText("Δ ●")
        self._position_scene_diff_label()
        self._scene_diff_label.show()

    def _on_retry_clicked(self) -> None:
        if self._retry_fn is not None:
            self._retry_fn()

    def set_screenshot_enabled(self, enabled: bool) -> None:
        """Hide the scene diff label when screenshot context is turned off."""
        if not enabled:
            self._scene_diff_label.hide()

    def set_scene_diff(self, pct: float, triggered: bool) -> None:
        """Update the bottom-left scene diff indicator."""
        if triggered:
            self._scene_diff_label.setStyleSheet(
                "color: rgba(160,220,160,200); font-size: 9px; background: transparent;"
            )
            self._scene_diff_label.setText(f"Δ {pct:.1f}% ●")
        else:
            self._scene_diff_label.setStyleSheet(
                "color: rgba(150,150,150,130); font-size: 9px; background: transparent;"
            )
            self._scene_diff_label.setText(f"Δ {pct:.1f}%")
        self._position_scene_diff_label()
        self._scene_diff_label.show()

    def save_geometry_to_config(self) -> None:
        """Update the OverlayConfig with the current window geometry."""
        if self.isMinimized():
            return  # Preserve the last usable position and size for next launch.
        geo = self.geometry()
        self._cfg.overlay.x = geo.x()
        self._cfg.overlay.y = geo.y()
        self._cfg.overlay.width = geo.width()
        self._cfg.overlay.height = geo.height()

    def apply_appearance(self, ov: OverlayConfig) -> None:
        """Apply appearance settings live. Called by SettingsDialog during preview."""
        self._cfg.overlay.bg_color     = list(ov.bg_color)
        self._cfg.overlay.jp_color     = list(ov.jp_color)
        self._cfg.overlay.en_color     = list(ov.en_color)
        self._cfg.overlay.jp_font_family = ov.jp_font_family
        self._cfg.overlay.jp_font_size   = ov.jp_font_size
        self._cfg.overlay.jp_furigana_enabled = ov.jp_furigana_enabled
        self._cfg.overlay.en_font_family = ov.en_font_family
        self._cfg.overlay.en_font_size   = ov.en_font_size
        r, g, b, a = ov.jp_color
        self._jp_label.setStyleSheet(
            f"color: rgba({r},{g},{b},{a}); "
            f"font-family: '{ov.jp_font_family}'; "
            f"font-size: {ov.jp_font_size}pt;"
        )
        self._jp_label.setFuriganaEnabled(ov.jp_furigana_enabled)
        r, g, b, a = ov.en_color
        self._en_label.setStyleSheet(
            f"color: rgba({r},{g},{b},{a}); "
            f"font-family: '{ov.en_font_family}'; "
            f"font-size: {ov.en_font_size}pt;"
        )
        if self._background_layer is not None:
            self._background_layer.set_color(ov.bg_color)
            self._background_layer.sync()
        self.update()  # repaint background
        if self._backlog_win is not None:
            self._backlog_win.refresh_appearance(ov)
        if self._context_viewer is not None:
            self._context_viewer.refresh_appearance(ov)

    def eventFilter(self, watched, event) -> bool:
        if event.type() in (QEvent.Type.LayoutRequest, QEvent.Type.Resize):
            if watched in (self._subtitle_container, self._subtitle_scroll.viewport()):
                self._subtitle_layout_timer.start(0)
        return super().eventFilter(watched, event)

    def _sync_subtitle_heights(self) -> None:
        width = max(1, self._subtitle_scroll.viewport().width())
        heights = []
        for label in (self._jp_label, self._en_label):
            label.ensurePolished()
            height = max(0, label.heightForWidth(width)) if label.text() else 0
            heights.append(height)
            if label.minimumHeight() != height or label.maximumHeight() != height:
                label.setFixedHeight(height)
        total = sum(heights) + self._subtitle_layout.spacing()
        if self._subtitle_container.minimumHeight() != total:
            self._subtitle_container.setMinimumHeight(total)

    # ------------------------------------------------------------------
    # Right-click context menu
    # ------------------------------------------------------------------

    _CONTEXT_DIR = os.path.expanduser("~/.config/vntl/contexts/")

    def _save_context(self) -> None:
        os.makedirs(self._CONTEXT_DIR, exist_ok=True)
        path, _ = QFileDialog.getSaveFileName(
            self, "导出剧情记忆", self._CONTEXT_DIR, "JSON files (*.json)"
        )
        if path:
            self._save_context_fn(path)

    def _load_context(self) -> None:
        os.makedirs(self._CONTEXT_DIR, exist_ok=True)
        path, _ = QFileDialog.getOpenFileName(
            self, "载入剧情记忆", self._CONTEXT_DIR, "JSON files (*.json)"
        )
        if path:
            if self._load_context_fn(path) is False:
                return
            self.hide_retry_button()
            summary, history = self._get_context_fn()
            self.update_context(summary, history)

    def _on_clear_context(self) -> None:
        self._clear_context_fn()

    def reset_story_display(self):
        self.hide_retry_button()
        self._backlog.clear()
        if self._backlog_win is not None:
            self._backlog_win.close()
            self._backlog_win = None
        self._jp_label.clear()
        self._en_label.setText("已切换剧情记忆，请读取当前存档的画面。" if self._screenshot_service.is_attached
                               else "已切换剧情记忆，请选择当前游戏窗口。")
        self.update_context(None, [])

    def _attach_process(self) -> None:
        dlg = ProcessPickerDialog(
            self._hooker.attach,
            self,
            fail_msg=(
                "Could not inject the hook DLL into PID {pid}.\n\n"
                "Make sure VNTL is running as administrator and that the DLLs\n"
                "in the hook/ directory are present (run `make -C hook` to build)."
            ),
        )
        dlg.exec()

    def _attach_screenshot(self) -> None:
        def do_attach(pid: int) -> bool:
            self._screenshot_service.set_pid(pid)
            self.set_observation_status("游戏窗口已选择，等待画面稳定")
            return True
        dlg = ProcessPickerDialog(do_attach, self, title="选择游戏窗口")
        dlg.exec()

    def _pick_streams(self) -> None:
        dlg = StreamPickerDialog(self._hooker, self)
        dlg.exec()

    # ------------------------------------------------------------------
    # Backlog
    # ------------------------------------------------------------------

    def _toggle_backlog(self) -> None:
        if self._backlog_win is None:
            self._backlog_win = BacklogWindow(self._cfg.overlay)
            for jp, en in self._backlog:
                self._backlog_win.append_entry(jp, en)
        if self._backlog_win.isVisible():
            self._backlog_win.hide()
        else:
            self._backlog_win.show()
            self._backlog_win.raise_()

    # ------------------------------------------------------------------
    # Context viewer (Σ)
    # ------------------------------------------------------------------

    def _toggle_context_viewer(self) -> None:
        if self._context_viewer is None:
            self._context_viewer = ContextViewerWindow(self._cfg.overlay)
        if self._context_viewer.isVisible():
            self._context_viewer.hide()
        else:
            summary, history = self._get_context_fn()
            self._context_viewer.set_summary(summary)
            self._context_viewer.set_history(history)
            self._context_viewer.show()
            self._context_viewer.raise_()

    def update_context(self, summary: str | None, history: list) -> None:
        if self._context_viewer is not None:
            self._context_viewer.set_summary(summary)
            self._context_viewer.set_history(history)

    # ------------------------------------------------------------------
    # Settings
    # ------------------------------------------------------------------

    @property
    def settings_open(self) -> bool:
        return self._settings_dialog is not None

    def _open_settings(self) -> None:
        from settings import SettingsDialog  # lazy import avoids circular
        if self._settings_dialog is not None:
            self._settings_dialog.show()
            self._settings_dialog.raise_()
            return

        logger.info("Opening settings")
        dialog = SettingsDialog(self._cfg, self, self._save_fn,
                                self._screenshot_service, self._hooker)
        self._settings_dialog = dialog
        dialog.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        dialog.finished.connect(lambda _result, current=dialog: self._release_settings_dialog(current))
        dialog.destroyed.connect(lambda _object=None, current=dialog: self._release_settings_dialog(current))
        # Qt 6.10.2 can crash in QWindowsWindow::alertWindow while activating
        # a window blocked by a modal dialog. Lock overlay input locally.
        self.setEnabled(False)
        if self._background_layer is not None:
            self._background_layer.setEnabled(False)
        dialog.setEnabled(True)  # Override the disabled state inherited from the owner.
        dialog.show()
        logger.info("Settings shown")

    def _release_settings_dialog(self, dialog) -> None:
        # Deferred deletion of a previous dialog may follow opening its successor.
        if self._settings_dialog is dialog:
            self._settings_dialog = None
            if not sip.isdeleted(self):
                self.setEnabled(True)
                if self._background_layer is not None:
                    self._background_layer.setEnabled(True)
            logger.info("Settings closed")

    # ------------------------------------------------------------------
    # Painting — dark rounded background
    # ------------------------------------------------------------------

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        r, g, b, a = self._cfg.overlay.bg_color
        if self._native_window_opacity:
            # Qt paints opaque glyphs/controls onto a keyed matte. The separate
            # backdrop carries the user's background opacity, including zero.
            key_ready = self._background_layer and self._background_layer.enable_foreground()
            painter.fillRect(self.rect(), QColor(*(FOREGROUND_KEY if key_ready else (r, g, b))))
            # Preserve full button hit targets and a draggable control bar even
            # when the subtitle background is completely transparent.
            painter.fillRect(0, 0, self.width(), 32, QColor(34, 34, 45))
            painter.end()
            return
        painter.setBrush(QColor(r, g, b, a))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawRoundedRect(self.rect(), 8, 8)
        painter.end()

    # ------------------------------------------------------------------
    # Dragging
    # ------------------------------------------------------------------

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.RightButton:
            self._ctx_popup.popup_at(event.pos())
            return
        if event.button() == Qt.MouseButton.LeftButton:
            handle = self.windowHandle()
            if handle and handle.startSystemMove():
                self._drag_pos = None
                return
            # X11 / XWayland fallback
            self._drag_pos = event.globalPosition().toPoint() - self.frameGeometry().topLeft()

    def mouseMoveEvent(self, event) -> None:
        # Only reached on X11 fallback (Wayland move is handled by the compositor)
        if self._drag_pos and event.buttons() & Qt.MouseButton.LeftButton:
            self.move(event.globalPosition().toPoint() - self._drag_pos)

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_pos = None

    def moveEvent(self, event) -> None:
        super().moveEvent(event)
        self.save_geometry_to_config()
        if self._background_layer is not None:
            self._background_layer.sync()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self.save_geometry_to_config()
        self._position_top_buttons()
        self._position_scene_diff_label()
        self._position_summ_label()
        if self._background_layer is not None:
            self._background_layer.sync()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if self._background_layer is not None:
            self._background_layer.sync()

    def hideEvent(self, event) -> None:
        if self._background_layer is not None:
            self._background_layer.hide()
        super().hideEvent(event)

    def changeEvent(self, event) -> None:
        super().changeEvent(event)
        if event.type() in (QEvent.Type.ActivationChange, QEvent.Type.WindowStateChange):
            layer = getattr(self, "_background_layer", None)
            if layer is not None:
                layer.sync()


# ---------------------------------------------------------------------------
# Process picker dialog
# ---------------------------------------------------------------------------

class ProcessPickerDialog(QDialog):
    """
    Generic process-picker dialog.  Calls attach_fn(pid) when the user
    confirms; shows an error message (with {pid} substituted) if it returns False.
    """

    def __init__(
        self,
        attach_fn,
        parent: QWidget | None = None,
        title: str = "选择进程",
        fail_msg: str = "无法连接进程 {pid}，请刷新后重新选择。",
    ) -> None:
        super().__init__(parent)
        self._attach_fn = attach_fn
        self._fail_msg = fail_msg
        self._group_expanded = {"apps": True, "background": False}
        self._active_filter = ""
        self.setWindowTitle(title)
        self.setMinimumSize(640, 420)
        self.resize(780, 540)
        self._build_ui()
        self._populate()

    # ------------------------------------------------------------------
    # UI
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setSpacing(6)
        layout.setContentsMargins(10, 10, 10, 10)

        self._filter = QLineEdit(self)
        self._filter.setPlaceholderText("搜索窗口标题、进程名或 PID，例如 DuckStation")
        self._filter.setClearButtonEnabled(True)
        self._filter.setMinimumHeight(30)
        self._filter.textChanged.connect(self._apply_filter)
        layout.addWidget(self._filter)

        self._list = QTreeWidget(self)
        self._list.setHeaderLabels(["应用 / 窗口标题", "进程名", "PID"])
        self._list.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self._list.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self._list.setUniformRowHeights(True)
        self._list.setAlternatingRowColors(True)
        self._list.setIndentation(18)
        self._list.header().setStretchLastSection(False)
        self._list.header().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self._list.header().setSectionResizeMode(1, QHeaderView.ResizeMode.Interactive)
        self._list.header().setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        self._list.setColumnWidth(1, 270)
        self._list.itemActivated.connect(self._do_attach)
        self._list.currentItemChanged.connect(self._update_selection)
        layout.addWidget(self._list)

        self._empty_label = QLabel("没有匹配的进程。请修改搜索内容，或启动游戏后刷新。")
        self._empty_label.setWordWrap(True)
        self._empty_label.hide()
        layout.addWidget(self._empty_label)

        btns = QDialogButtonBox(self)
        self._attach_btn = btns.addButton("选择", QDialogButtonBox.ButtonRole.AcceptRole)
        self._attach_btn.setEnabled(False)
        self._attach_btn.setDefault(True)
        refresh_btn      = btns.addButton("刷新", QDialogButtonBox.ButtonRole.ResetRole)
        cancel_btn       = btns.addButton(QDialogButtonBox.StandardButton.Cancel)
        cancel_btn.setText("取消")
        self._attach_btn.clicked.connect(self._do_attach)
        refresh_btn.clicked.connect(self._populate)
        cancel_btn.clicked.connect(self.reject)
        layout.addWidget(btns)

    def _populate(self) -> None:
        self._all_items: list[ProcessEntry] = sorted(
            list_process_entries(), key=lambda entry: (entry.name.casefold(), entry.pid)
        )
        self._apply_filter(self._filter.text())

    def _apply_filter(self, text: str) -> None:
        selected_pid = self._selected_pid()
        if not self._active_filter:
            for index in range(self._list.topLevelItemCount()):
                group = self._list.topLevelItem(index)
                key = group.data(0, Qt.ItemDataRole.UserRole + 1)
                self._group_expanded[key] = group.isExpanded()
        needle = text.strip().casefold()
        self._active_filter = needle
        self._list.clear()
        entries = [entry for entry in self._all_items if not needle or any(
            needle in value.casefold()
            for value in (entry.name, str(entry.pid), *entry.window_titles)
        )]
        restored = None
        for key, label, is_app in (("apps", "应用", True), ("background", "后台进程", False)):
            members = [entry for entry in entries if entry.is_application == is_app]
            if not members:
                continue
            group = QTreeWidgetItem(self._list, [f"{label}（{len(members)}）"])
            group.setData(0, Qt.ItemDataRole.UserRole + 1, key)
            group.setFlags(Qt.ItemFlag.ItemIsEnabled)
            group.setFirstColumnSpanned(True)
            group.setSizeHint(0, QSize(0, 26))
            font = group.font(0)
            font.setBold(True)
            group.setFont(0, font)
            for entry in members:
                title = entry.window_titles[0] if entry.window_titles else entry.name
                item = QTreeWidgetItem(group, [title, entry.name, str(entry.pid)])
                item.setData(0, Qt.ItemDataRole.UserRole, entry.pid)
                item.setSizeHint(0, QSize(0, 26))
                item.setTextAlignment(2, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                tooltip = "\n".join((*entry.window_titles, entry.name, f"PID: {entry.pid}"))
                for column in range(3):
                    item.setToolTip(column, tooltip)
                if entry.pid == selected_pid:
                    restored = item
            group.setExpanded(bool(needle) or self._group_expanded[key])
        if restored is not None:
            restored.parent().setExpanded(True)
            self._list.setCurrentItem(restored)
            self._list.scrollToItem(restored)
        self._empty_label.setVisible(not entries)
        self._update_selection()

    def _selected_pid(self) -> int | None:
        item = self._list.currentItem()
        pid = item.data(0, Qt.ItemDataRole.UserRole) if item else None
        return pid if isinstance(pid, int) and not isinstance(pid, bool) and pid > 0 else None

    def _update_selection(self, *_args) -> None:
        self._attach_btn.setEnabled(self._selected_pid() is not None)

    # ------------------------------------------------------------------
    # Actions
    # ------------------------------------------------------------------

    def _do_attach(self, *_args) -> None:
        pid = self._selected_pid()
        if pid is None or not self._attach_btn.isEnabled():
            return
        self._attach_btn.setEnabled(False)
        if self._attach_fn(pid):
            self.accept()
        else:
            QMessageBox.warning(self, "连接失败", self._fail_msg.format(pid=pid))
            self._update_selection()


# ---------------------------------------------------------------------------
# Stream picker dialog
# ---------------------------------------------------------------------------

class StreamPickerDialog(QDialog):
    """
    Dialog for selecting which text streams to combine for translation.

    Each stream corresponds to a unique call-site (return address) in the
    game that calls a GDI text function.  The user can:
      - Check/uncheck streams to include in the combined output.
      - Drag rows to reorder them (order determines combination order).
      - Choose a separator inserted between combined stream texts.

    Unchecking all streams and clicking OK reverts to passthrough mode
    (all captured text flows through individually, legacy behaviour).
    """

    _SEPARATOR_OPTIONS: list[tuple[str, str]] = [
        ("Newline", "\n"),
        ("Space",   " "),
        ("None",    ""),
    ]

    def __init__(self, hooker: HookerService, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._hooker = hooker
        self.setWindowTitle("Select text streams")
        self.setMinimumSize(520, 400)
        self._build_ui()
        self._refresh()
        # Auto-refresh every 2 s while the dialog is open
        self._timer = QTimer(self)
        self._timer.setInterval(2000)
        self._timer.timeout.connect(self._refresh)
        self._timer.start()

    # ------------------------------------------------------------------
    # UI
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setSpacing(8)
        layout.setContentsMargins(10, 10, 10, 10)

        hint = QLabel(
            "Check streams to include. Drag rows to set combination order.",
            self,
        )
        hint.setWordWrap(True)
        hint.setStyleSheet("color: #aaa; font-size: 11px;")
        layout.addWidget(hint)

        self._status_label = QLabel(self)
        self._status_label.setWordWrap(True)
        self._status_label.setStyleSheet("font-size: 11px; padding: 2px 0;")
        layout.addWidget(self._status_label)

        self._list = QListWidget(self)
        self._list.setAlternatingRowColors(True)
        self._list.setDragDropMode(QAbstractItemView.DragDropMode.InternalMove)
        self._list.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        layout.addWidget(self._list)

        # Separator row
        sep_row = QHBoxLayout()
        sep_row.setSpacing(12)
        sep_row.addWidget(QLabel("Separator:", self))
        self._sep_group = QButtonGroup(self)
        current_sep = self._hooker._separator
        for i, (label, value) in enumerate(self._SEPARATOR_OPTIONS):
            rb = QRadioButton(label, self)
            if value == current_sep:
                rb.setChecked(True)
            self._sep_group.addButton(rb, i)
            sep_row.addWidget(rb)
        sep_row.addStretch()
        layout.addLayout(sep_row)

        # Buttons
        btns = QDialogButtonBox(self)
        select_all_btn = btns.addButton("Select All", QDialogButtonBox.ButtonRole.ResetRole)
        refresh_btn    = btns.addButton("Refresh",    QDialogButtonBox.ButtonRole.ResetRole)
        ok_btn         = btns.addButton(QDialogButtonBox.StandardButton.Ok)
        cancel_btn     = btns.addButton(QDialogButtonBox.StandardButton.Cancel)
        select_all_btn.clicked.connect(self._select_all)
        refresh_btn.clicked.connect(self._refresh)
        ok_btn.clicked.connect(self._apply)
        cancel_btn.clicked.connect(self.reject)
        layout.addWidget(btns)

    # ------------------------------------------------------------------
    # Refresh list from live stream data
    # ------------------------------------------------------------------

    def _refresh(self) -> None:
        """Rebuild the list from the hooker's current streams."""
        if self._hooker.is_attached:
            streams = self._hooker.get_streams()
            if streams:
                self._status_label.setText(
                    f"\u2714 Connected \u2014 {len(streams)} stream(s) detected."
                )
            else:
                self._status_label.setText(
                    "\u2714 Connected \u2014 no text captured yet. "
                    "Advance dialogue in the game to see streams."
                )
            self._status_label.setStyleSheet("color: #6c6; font-size: 11px; padding: 2px 0;")
        else:
            self._status_label.setText(
                "\u26a0 Not connected \u2014 use \u2018Attach to process\u2026\u2019 first."
            )
            self._status_label.setStyleSheet("color: #c96; font-size: 11px; padding: 2px 0;")

        if not self._hooker.is_attached:
            streams = []
        enabled = self._hooker._enabled_streams or []

        # Remember which hook_ids are currently checked in the widget
        # (user may have edited checkboxes before auto-refresh fires)
        widget_checked: set[int] = set()
        for i in range(self._list.count()):
            item = self._list.item(i)
            if item.checkState() == Qt.CheckState.Checked:
                widget_checked.add(item.data(Qt.ItemDataRole.UserRole))

        # Collect hook_ids currently in widget (for detecting new arrivals)
        widget_ids: set[int] = {
            self._list.item(i).data(Qt.ItemDataRole.UserRole)
            for i in range(self._list.count())
        }

        # Add newly-seen streams at the bottom; update sample text for existing ones
        new_stream_ids = {s.hook_id for s in streams} - widget_ids
        for stream in streams:
            if stream.hook_id in new_stream_ids:
                item = self._make_item(stream, enabled)
                self._list.addItem(item)
            else:
                # Update sample text for existing rows
                for i in range(self._list.count()):
                    existing = self._list.item(i)
                    if existing.data(Qt.ItemDataRole.UserRole) == stream.hook_id:
                        existing.setText(self._item_label(stream))
                        # Preserve user's checkbox state from widget
                        if stream.hook_id in widget_checked:
                            existing.setCheckState(Qt.CheckState.Checked)
                        break

        if not streams:
            if self._list.count() == 0:
                msg = (
                    "Waiting for text…"
                    if self._hooker.is_attached
                    else "Not attached to any process."
                )
                placeholder = QListWidgetItem(msg)
                placeholder.setFlags(Qt.ItemFlag.NoItemFlags)
                self._list.addItem(placeholder)

    def _item_label(self, stream: StreamState) -> str:
        sample = "  /  ".join(stream.samples[-3:]) if stream.samples else "(no samples yet)"
        return f"0x{stream.hook_id:016X}   {sample}"

    def _make_item(self, stream: StreamState, enabled: list[int]) -> QListWidgetItem:
        item = QListWidgetItem(self._item_label(stream))
        item.setData(Qt.ItemDataRole.UserRole, stream.hook_id)
        item.setFlags(
            Qt.ItemFlag.ItemIsEnabled
            | Qt.ItemFlag.ItemIsSelectable
            | Qt.ItemFlag.ItemIsUserCheckable
            | Qt.ItemFlag.ItemIsDragEnabled
        )
        checked = stream.hook_id in enabled
        item.setCheckState(
            Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked
        )
        return item

    # ------------------------------------------------------------------
    # Apply
    # ------------------------------------------------------------------

    def _select_all(self) -> None:
        for i in range(self._list.count()):
            item = self._list.item(i)
            if item.data(Qt.ItemDataRole.UserRole) is not None:
                item.setCheckState(Qt.CheckState.Checked)

    def _apply(self) -> None:
        """Collect checked items in list order and apply to hooker."""
        checked_ids: list[int] = []
        for i in range(self._list.count()):
            item = self._list.item(i)
            hid = item.data(Qt.ItemDataRole.UserRole)
            if hid is None:
                continue
            if item.checkState() == Qt.CheckState.Checked:
                checked_ids.append(hid)

        self._hooker.set_enabled_streams(checked_ids)

        # Apply separator selection
        idx = self._sep_group.checkedId()
        if 0 <= idx < len(self._SEPARATOR_OPTIONS):
            _, sep_value = self._SEPARATOR_OPTIONS[idx]
            self._hooker.set_separator(sep_value)

        self.accept()

    def closeEvent(self, event) -> None:
        self._timer.stop()
        super().closeEvent(event)
