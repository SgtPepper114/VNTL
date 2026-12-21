from __future__ import annotations

import logging
import os
import sys

from PyQt6 import sip
from PyQt6.QtCore import Qt, QPoint, QSize, QTimer, QEvent
from PyQt6.QtGui import QColor, QFont, QPainter
from PyQt6.QtWidgets import (
    QAbstractItemView, QApplication, QButtonGroup, QComboBox, QDialog, QDialogButtonBox,
    QFileDialog, QFrame, QHeaderView, QHBoxLayout, QLabel, QLayout, QLineEdit, QListWidget,
    QListWidgetItem, QMessageBox, QPushButton, QRadioButton, QTextEdit,
    QScrollArea, QSizePolicy, QTabWidget, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget,
)

from config import Config, OverlayConfig
from context_manager import DialogueLine
from hooker import HookerService, StreamState
from screenshot_service import ScreenshotService
from ruby_label import RubyLabel
from process_catalog import ProcessEntry, list_process_entries, memory_hint
from background_layer import BackgroundLayer, FOREGROUND_KEY

_NATIVE_WINDOW_OPACITY = sys.platform == "win32"
logger = logging.getLogger(__name__)


class _ResizeGrip(QWidget):
    """Shared drag state for the corner grip and the frameless window edges."""

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.setCursor(Qt.CursorShape.SizeFDiagCursor)
        self.edges = Qt.Edge(0)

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

    def begin(self, edges, event):
        self.edges = edges
        self._press_pos = event.globalPosition().toPoint()
        self._press_geometry = self.window().geometry()

    def drag(self, event):
        if not self.edges or not event.buttons() & Qt.MouseButton.LeftButton:
            return
        delta = event.globalPosition().toPoint() - self._press_pos
        # Even after dragging past the opposite edge the grip and the menu
        # must remain reachable. Toolbar contents impose no minimum width.
        rect = self._press_geometry.adjusted(0, 0, 0, 0)
        if self.edges & Qt.Edge.LeftEdge:
            rect.setLeft(min(rect.left() + delta.x(), rect.right() - self.width() + 1))
        if self.edges & Qt.Edge.RightEdge:
            rect.setWidth(max(self.width(), rect.width() + delta.x()))
        if self.edges & Qt.Edge.TopEdge:
            rect.setTop(min(rect.top() + delta.y(), rect.bottom() - self.height() - 32 + 1))
        if self.edges & Qt.Edge.BottomEdge:
            rect.setHeight(max(self.height() + 32, rect.height() + delta.y()))
        self.window().setGeometry(rect)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.begin(Qt.Edge.RightEdge | Qt.Edge.BottomEdge, event)

    def mouseMoveEvent(self, event) -> None:
        self.drag(event)

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.edges = Qt.Edge(0)

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.window()._restore_size()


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
            self._background_layer.setMouseTracking(True)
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
        self.setMouseTracking(True)

    def _setup_ui(self) -> None:
        layout = QVBoxLayout(self)
        # A scroll area and the full toolbar have large minimum size hints.
        # Let the window choose which controls fit instead of forcing their widths.
        layout.setSizeConstraint(QLayout.SizeConstraint.SetNoConstraint)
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
        self._welcome_text = ""
        self._en_label = QLabel()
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
        for label in (self._jp_label, self._en_label):
            policy = label.sizePolicy()
            policy.setHorizontalPolicy(QSizePolicy.Policy.Ignored)
            label.setSizePolicy(policy)
        self._subtitle_layout.addStretch()
        self._subtitle_layout_timer = QTimer(self)
        self._subtitle_layout_timer.setSingleShot(True)
        self._subtitle_layout_timer.timeout.connect(self._sync_subtitle_heights)
        self._subtitle_container.installEventFilter(self)
        self._subtitle_scroll.viewport().installEventFilter(self)
        self._subtitle_layout_timer.start(0)

        # Background activity has its own footer and never replaces subtitles.
        self._footer = QWidget(self)
        self._status_layout = QHBoxLayout(self._footer)
        self._status_layout.setContentsMargins(0, 0, self._HANDLE_SIZE, 0)
        self._status_layout.setSpacing(6)
        layout.addWidget(self._footer)
        self._grip = _ResizeGrip(self)
        self._grip.setFixedSize(self._HANDLE_SIZE, self._HANDLE_SIZE)
        self._grip.setToolTip("拖动调整大小，双击恢复默认尺寸")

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
        secondary = (
            "QPushButton {color:#e0e5f2; background:#303649; border:0; border-radius:5px;}"
            "QPushButton:hover {background:#46516e; color:white;}"
            "QPushButton:disabled {background:#242837; color:#8f97ad;}"
        )
        self._capture_btn.setStyleSheet(
            "QPushButton {color:#102b2b; background:#75dbca; border:0; border-radius:5px; font-weight:bold;}"
            "QPushButton:hover {background:#98efdf;}"
            "QPushButton:disabled {background:#264340; color:#a5bebc;}"
        )
        self._voice_btn = QPushButton("语音字幕", self)
        self._voice_btn.setStyleSheet(secondary + "QPushButton:enabled {color:#94efdd; border:1px solid #42736e;}")
        self.update_shortcut_hints()
        self._voice_btn.setEnabled(self._translator is not None)
        self._voice_btn.clicked.connect(self._open_voice)
        self._capture_btn.clicked.connect(self._request_screen_fn)
        self._window_btn = QPushButton("选择游戏窗口", self)
        self._window_btn.setStyleSheet(secondary)
        self._window_btn.clicked.connect(self._attach_screenshot)
        self._translation_mode_btn = QPushButton(self)
        self._translation_mode_btn.setStyleSheet(secondary)
        self._translation_mode_btn.clicked.connect(self._toggle_translation_mode)
        self._observation_btn = QPushButton(self)
        self._observation_btn.setStyleSheet(secondary)
        self._observation_btn.clicked.connect(self._toggle_observation)

        for button in (self._capture_btn, self._voice_btn, self._window_btn,
                       self._translation_mode_btn, self._observation_btn):
            button.setCursor(Qt.CursorShape.PointingHandCursor)
        for button, label in ((self._gear_btn, "设置"), (self._backlog_btn, "翻译历史"),
                              (self._context_btn, "剧情记忆"), (self._exit_btn, "退出 VNTL")):
            button.setToolTip(label)
            button.setAccessibleName(label)

        self._more_btn = QPushButton("⋯", self)
        self._more_btn.setStyleSheet(
            "QPushButton { color: #cfdbf9; background: #363648; border: none;"
            " font-size: 17px; border-radius: 4px; }"
            "QPushButton:hover { color: white; background: #484866; }"
        )
        self._more_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._more_btn.setToolTip("更多操作")
        self._more_btn.setAccessibleName("更多操作")
        self._more_btn.clicked.connect(self._show_more)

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
            "color: #b2b9ce; font-size: 11px; background: transparent;"
        )
        self._observation_status_label.setMinimumWidth(0)
        self._observation_status_label.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred,
        )
        self._status_layout.addWidget(self._scene_diff_label)
        self._status_layout.addWidget(self._summ_label)
        self._status_layout.addWidget(self._observation_status_label, 1)
        self._footer_buttons = []
        self._profile_popup = None
        for caption, slot in (("切换作品", self._show_profiles), ("用量", self._open_usage)):
            button = QPushButton(caption, self)
            button.setFixedHeight(19)
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            button.setStyleSheet(
                "QPushButton { background: rgba(100,135,200,42); color: #bfd9ff;"
                "font-size: 11px; border: none; padding: 1px 7px; border-radius: 4px; }"
                "QPushButton:hover { background: #3d5981; color: white; }"
            )
            button.clicked.connect(slot)
            if not self._footer_buttons:
                self._profile_btn = button
                button.setMaximumWidth(146)
                self._status_layout.insertWidget(0, button)
            else:
                button.setEnabled(self._translator is not None)
                self._status_layout.addWidget(button)
            self._footer_buttons.append(button)
        self.update_game_title()
        self._update_target()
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
        self._ctx_popup.add_action("恢复默认尺寸", self._restore_size)

        # Reuse each owning button's click handler and enabled state. In
        # particular, a hidden retry action must never point at an old sentence.
        self._more_popup = _ContextPopup(self)
        self._more_actions = {}
        for source, title in (
            (self._capture_btn, "识屏翻译"), (self._voice_btn, "语音字幕"),
            (self._window_btn, "选择游戏窗口"),
            (self._retry_btn, "重试当前翻译"),
            (self._translation_mode_btn, ""), (self._observation_btn, ""),
            (self._profile_btn, "切换作品记忆"), (self._footer_buttons[1], "用量"),
            (self._backlog_btn, "翻译历史"), (self._context_btn, "剧情记忆"),
            (self._gear_btn, "设置"), (self._minimize_btn, "最小化"), (self._exit_btn, "退出"),
        ):
            self._more_actions[source] = self._more_popup.add_action(title, source.click)
        self._more_popup.add_separator()
        self._more_popup.add_action("恢复默认尺寸", self._restore_size)
        self._position_top_buttons()

    def _restore_size(self):
        default = OverlayConfig()
        self.resize(default.width, default.height)

    def _show_more(self):
        self._more_actions[self._translation_mode_btn].setText(
            "切换为手动显示" if self._cfg.translation_mode == "auto" else "切换为自动显示")
        self._more_actions[self._observation_btn].setText(
            "暂停观察" if self._cfg.observation_enabled else "恢复观察")
        for source, action in self._more_actions.items():
            needed = source.isHidden() and (source is not self._retry_btn or self._retry_fn is not None)
            action.setVisible(needed)
            action.setEnabled(source.isEnabled())
        self._more_popup.popup_at(self._more_btn.geometry().bottomLeft() + QPoint(0, 4))

    def _position_top_buttons(self) -> None:
        """Reflow in logical pixels, reserving a draggable gap on the title bar."""
        width, height = self.width(), self.height()
        side = 12 if width >= 360 else 6 if width >= 120 else 3
        footer = height >= 114 and width >= 140
        self._footer.setVisible(footer)
        for button, threshold in zip(self._footer_buttons, (140, 215)):
            button.setVisible(footer and width >= threshold)
        self.layout().setContentsMargins(side, 36, side if footer else self._HANDLE_SIZE + 2,
                                         8 if footer else 3)
        self._grip.move(width - self._HANDLE_SIZE, height - self._HANDLE_SIZE)
        self._grip.raise_()

        # Keep the original order, but fold the least-used actions first.
        left = (self._capture_btn, self._voice_btn, self._window_btn,
                self._translation_mode_btn, self._observation_btn)
        right = (self._retry_btn, self._context_btn, self._backlog_btn,
                 self._gear_btn, self._minimize_btn, self._exit_btn)
        sizes = {b: max(w, b.fontMetrics().horizontalAdvance(b.text()) + 10)
                 for b, w in zip(left, (82, 82, 100, 68, 68))}
        active = set(left + right)
        if self._retry_fn is None:
            active.remove(self._retry_btn)
        more = any(button.isHidden() for button in self._footer_buttons)

        def needed():
            a = sum(sizes[b] + 6 for b in left if b in active)
            b = sum(button.width() + 4 for button in right if button in active)
            return side + a + 16 + b + (28 if more else 0)

        if needed() > width:
            for button in left:
                sizes[button] = button.fontMetrics().horizontalAdvance(button.text()) + 10
        for source in (self._context_btn, self._backlog_btn, self._translation_mode_btn,
                       self._observation_btn, self._minimize_btn, self._exit_btn,
                       self._window_btn, self._gear_btn, self._retry_btn, self._voice_btn,
                       self._capture_btn):
            if needed() <= width:
                break
            active.discard(source)
            more = True

        x = side
        for button in left:
            button.setVisible(button in active)
            if button in active:
                button.setGeometry(x, 4, sizes[button], 24)
                x += sizes[button] + 6
        x = width
        for button in reversed(right):
            button.setVisible(button in active)
            if button in active:
                x -= button.width() + 4
                button.move(x, 5)
        self._more_btn.setVisible(more)
        if more:
            self._more_btn.setGeometry(max(0, x - 28), 4, min(24, width), 24)

    def _position_scene_diff_label(self) -> None:
        self._status_layout.invalidate()

    def _position_summ_label(self) -> None:
        self._status_layout.invalidate()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def update_shortcut_hints(self):
        screen, voice = self._cfg.screen_hotkey, self._cfg.voice_hotkey
        self._capture_btn.setToolTip(f"翻译当前游戏画面（{screen}）")
        self._voice_btn.setToolTip(f"只听选定游戏的声音，或打开音视频文件。按 {voice} 翻译当前语音字幕。")
        if self._voice_window is not None:
            self._voice_window.set_translation_hotkey(voice)
        if self._en_label.text() == self._welcome_text:
            pid = getattr(self._screenshot_service, "selected_pid", None)
            intro = (f"当前记忆「{self._cfg.game_title or '未命名'}」"
                     if isinstance(pid, int) and pid > 0 else "先选择游戏窗口")
            self._welcome_text = (
                f"{intro}，按 {screen} 翻译画面。\n"
                f"没有文字的对白，打开「语音字幕」开始听写，按 {voice} 译这句。"
            )
            self._en_label.setText(self._welcome_text)

    def translate_voice(self):
        """A global key must never start capture, open a window or send audio."""
        if (self._voice_window is not None and not self.settings_open
                and QApplication.activeModalWidget() is None and QApplication.activePopupWidget() is None):
            self._voice_window.translate_visible_caption()

    def _open_voice(self):
        if self._voice_window is None:
            from voice_window import VoiceWindow
            self._voice_window = VoiceWindow(
                self._translator, self._screenshot_service.audio_target,
                get_bounds=self._screenshot_service.game_bounds,
            )
        else:
            self._voice_window.target_changed()
        self._voice_window.set_translation_hotkey(self._cfg.voice_hotkey)
        self._voice_window.showNormal()
        self._voice_window.raise_()

    def _update_target(self):
        pid = getattr(self._screenshot_service, "selected_pid", None)
        bound = isinstance(pid, int) and pid > 0
        self._window_btn.setText("已选窗口 ▾" if bound else "选择游戏窗口")
        self._window_btn.setToolTip(
            f"当前进程 PID {pid}，点击更换游戏窗口" if bound
            else "先选游戏窗口，再识屏或开启语音字幕。不会注入模拟器。"
        )

    def voice_target_changed(self):
        self._update_target()
        self._position_top_buttons()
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

        if hasattr(self, "_profile_btn"):
            text = f"记忆 · {title}" if title else "选择作品"
            short = self._profile_btn.fontMetrics().elidedText(text, Qt.TextElideMode.ElideRight, 110)
            self._profile_btn.setText(short.replace("&", "&&") + " ▾")
            self._profile_btn.setToolTip(f"当前记忆为「{title or '未命名'}」。切换作品后需重选游戏窗口。")

    def _show_profiles(self):
        if self._profile_popup is not None:
            self._profile_popup.deleteLater()
        popup = self._profile_popup = _ContextPopup(self)
        # All profiles are available in the scrollable settings combo.
        titles = sorted(set(self._cfg.profiles) | {self._cfg.game_title}, key=str.casefold)
        for name in titles[:10]:
            label = popup.fontMetrics().elidedText(name or "未命名", Qt.TextElideMode.ElideRight, 280)
            current = name == self._cfg.game_title
            item = popup.add_action(("✓  " if current else "    ") + label.replace("&", "&&"),
                                    lambda checked=False, title=name: self._select_profile(title))
            item.setEnabled(not current)
            item.setToolTip(name)
        popup.add_separator()
        popup.add_action("全部作品 / 新建…", self._open_settings)
        anchor = self._profile_btn if self._profile_btn.isVisible() else self._more_btn
        popup.popup_at(anchor.mapTo(self, anchor.rect().bottomLeft()) + QPoint(0, 4))

    def _select_profile(self, title):
        cfg = self._cfg
        if self.is_busy or title == cfg.game_title or title not in cfg.profiles:
            return
        cfg.profiles[cfg.game_title] = {"notes": cfg.game_notes, "terms": cfg.glossary}
        cfg.game_title = title
        cfg.game_notes = cfg.profiles[title].get("notes", "")
        cfg.glossary = cfg.profiles[title].get("terms", "")
        # Reuse the normal save path, including rollback if the story is unreadable.
        self._save_fn(cfg)
        self.update_game_title()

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
                       self._ctx_popup, self._retry_btn, self._profile_btn,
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

    def hide_retry_button(self) -> None:
        """Hide the ↻ retry button and clear any pending retry."""
        self._retry_fn = None
        self._position_top_buttons()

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
            # A fixed minimum would feed the old height into QLabel.heightForWidth
            # and keep a phantom scrollbar after making a narrow overlay wide.
            if label.maximumHeight() != height:
                label.setMaximumHeight(height)
        total = sum(heights) + self._subtitle_layout.spacing()
        if self._subtitle_container.minimumHeight() != total:
            self._subtitle_container.setMinimumHeight(total)

        # At compact sizes the original can occupy the entire viewport. Start
        # at the first translated line, or fit both if there is enough space.
        viewport = self._subtitle_scroll.viewport()
        if self.width() < 510 or self.height() < 150:
            top = min(total - viewport.height(), heights[0] + self._subtitle_layout.spacing())
            self._subtitle_scroll.verticalScrollBar().setValue(max(0, top))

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
        self._welcome_text = ("已切换剧情记忆，请读取当前存档的画面。" if self._screenshot_service.is_attached
                              else "已切换剧情记忆，请选择当前游戏窗口。")
        self._en_label.setText(self._welcome_text)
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
        dlg = GameWindowPickerDialog(self._bind_game_window, self._cfg, self)
        dlg.exec()
        dlg.deleteLater()

    def _bind_game_window(self, entry: ProcessEntry, title: str) -> bool:
        if self.is_busy:
            return False
        if title != self._cfg.game_title:
            # Switch first: on_save releases the old PID and rolls back an
            # unreadable story. Never attach its window to the previous story.
            self._select_profile(title)
            if self._cfg.game_title != title:
                return False
        self._screenshot_service.set_pid(entry.pid)
        self._cfg.game_processes[title] = os.path.basename(entry.name)
        self.set_observation_status("游戏窗口已选择，等待画面稳定")
        self.update_shortcut_hints()
        return True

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

    def _resize_edges(self, pos: QPoint):
        edges = Qt.Edge(0)
        if pos.x() < 4:
            edges |= Qt.Edge.LeftEdge
        elif pos.x() >= self.width() - 4:
            edges |= Qt.Edge.RightEdge
        if pos.y() < 4:
            edges |= Qt.Edge.TopEdge
        elif pos.y() >= self.height() - 4:
            edges |= Qt.Edge.BottomEdge
        return edges

    def _edge_cursor(self, edges):
        if edges in (Qt.Edge.LeftEdge | Qt.Edge.TopEdge, Qt.Edge.RightEdge | Qt.Edge.BottomEdge):
            shape = Qt.CursorShape.SizeFDiagCursor
        elif edges in (Qt.Edge.RightEdge | Qt.Edge.TopEdge, Qt.Edge.LeftEdge | Qt.Edge.BottomEdge):
            shape = Qt.CursorShape.SizeBDiagCursor
        elif edges & (Qt.Edge.LeftEdge | Qt.Edge.RightEdge):
            shape = Qt.CursorShape.SizeHorCursor
        elif edges:
            shape = Qt.CursorShape.SizeVerCursor
        else:
            shape = Qt.CursorShape.ArrowCursor
        for surface in (self, self._background_layer):
            if surface is not None and surface.cursor().shape() != shape:
                surface.setCursor(shape)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.RightButton:
            self._ctx_popup.popup_at(event.pos())
            return
        if event.button() == Qt.MouseButton.LeftButton:
            edges = self._resize_edges(event.pos())
            if edges:
                self._grip.begin(edges, event)
                return
            handle = self.windowHandle()
            if handle and handle.startSystemMove():
                self._drag_pos = None
                return
            # X11 / XWayland fallback
            self._drag_pos = event.globalPosition().toPoint() - self.frameGeometry().topLeft()

    def mouseMoveEvent(self, event) -> None:
        if self._grip.edges:
            self._grip.drag(event)
        elif self._drag_pos and event.buttons() & Qt.MouseButton.LeftButton:
            self.move(event.globalPosition().toPoint() - self._drag_pos)
        elif not event.buttons():
            self._edge_cursor(self._resize_edges(event.pos()))

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_pos = None
            self._grip.edges = Qt.Edge(0)
            self._edge_cursor(self._resize_edges(event.pos()))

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


class GameWindowPickerDialog(ProcessPickerDialog):
    """Choose the destination story before enabling capture, even on double-click."""

    def __init__(self, bind, cfg: Config, parent=None):
        self._bind = bind
        self._current = cfg.game_title
        self._titles = set(cfg.profiles) | {cfg.game_title}
        self._processes = cfg.game_processes
        super().__init__(self._bind_selected, parent, title="选择游戏窗口",
                         fail_msg="未能切换作品或选择窗口。请确认翻译已结束、记忆文件可读。")

    def _build_ui(self):
        super()._build_ui()
        row = QHBoxLayout()
        row.addWidget(QLabel("写入记忆", self))
        self._memory = QComboBox(self)
        self._memory.setAccessibleName("写入哪份作品记忆")
        self._memory.setMinimumHeight(30)
        self._memory.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self._memory.setMinimumContentsLength(10)
        for title in sorted(self._titles, key=str.casefold):
            self._memory.addItem(title or "未命名", title)
        self._memory.setCurrentIndex(self._memory.findData(self._current))
        self._memory.currentIndexChanged.connect(self._update_selection)
        row.addWidget(self._memory, 1)
        self._hint = QLabel(self)
        row.addWidget(self._hint)
        self._switch_btn = QPushButton(self)
        self._switch_btn.setAutoDefault(False)
        self._switch_btn.clicked.connect(self._use_suggestion)
        row.addWidget(self._switch_btn)
        self.layout().insertLayout(self.layout().count() - 1, row)
        self._attach_btn.setAutoDefault(False)

    def _entry(self, pid):
        return next((entry for entry in self._all_items if entry.pid == pid), None)

    def _update_selection(self, *_args):
        super()._update_selection()
        entry = self._entry(self._selected_pid())
        title = self._memory.currentData()
        self._memory.setToolTip(title or "未命名")
        hint, self._suggestion = (memory_hint(entry, title, self._titles, self._processes)
                                  if entry else ("", None))
        self._hint.setText(hint or "同一模拟器内换游戏时，请核对作品。")
        self._hint.setStyleSheet("font-weight: bold;" if hint else "")
        self._switch_btn.setVisible(self._suggestion is not None)
        if self._suggestion is not None:
            name = self._suggestion or "未命名"
            short = self.fontMetrics().elidedText(name, Qt.TextElideMode.ElideRight, 145)
            self._switch_btn.setText("改用「" + short.replace("&", "&&") + "」并选择")
            self._switch_btn.setToolTip(name)
        self._review = bool(hint)
        self._attach_btn.setText("确认使用所选记忆" if hint else "选择")
        self._attach_btn.setDefault(not self._review)

    def _do_attach(self, *_args):
        # Do not let a habitual double-click or Enter silently write to a
        # different story. Keep the explicit selection button as an override.
        if self._review and self.sender() is not self._attach_btn:
            self._memory.setFocus()
            return
        super()._do_attach()

    def _use_suggestion(self):
        if self._suggestion is not None:
            self._memory.setCurrentIndex(self._memory.findData(self._suggestion))
            super()._do_attach()

    def _bind_selected(self, pid):
        entry = self._entry(pid)
        return entry is not None and self._bind(entry, self._memory.currentData())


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
