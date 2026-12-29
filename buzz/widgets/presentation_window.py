import logging
import os
from typing import Optional

from PyQt6.QtCore import Qt, QEvent, QObject, QPoint, QTimer, pyqtSignal
from PyQt6.QtGui import (
    QAction,
    QActionGroup,
    QCloseEvent,
    QColor,
    QCursor,
    QKeySequence,
    QShortcut,
    QTextCursor,
)
from PyQt6.QtWidgets import (
    QApplication,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QMenu,
    QPushButton,
    QSlider,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)
from platformdirs import user_cache_dir

from buzz.locale import _
from buzz.settings.settings import Settings


class PresentationWindow(QWidget):
    """Stand-alone live subtitle window.

    It is meant to be the only window on screen during a meeting: it can stay
    on top of other applications, show just the newest lines, turn into a
    borderless overlay, and start or stop recording on its own. It is created
    without a parent so that minimizing the Buzz windows does not take it along.
    """

    closed = pyqtSignal()
    record_toggle_requested = pyqtSignal()
    show_controls_requested = pyqtSignal()
    appearance_changed = pyqtSignal()

    MIN_TEXT_SIZE = 10
    MAX_TEXT_SIZE = 100
    TEXT_SIZE_STEP = 2
    MIN_TEXT_OPACITY = 20
    MAX_LINES_CHOICES = [0, 1, 2, 3, 4, 5]
    RESIZE_MARGIN = 8
    CONTROL_BAR_HIDE_DELAY_MS = 1500

    DEFAULT_ALWAYS_ON_TOP = True
    DEFAULT_MAX_LINES = 3
    DEFAULT_BACKGROUND_OPACITY = 100
    DEFAULT_TEXT_OPACITY = 100
    DEFAULT_FRAMELESS = False

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)

        self.settings = Settings()
        self._current_transcript = ""
        self._current_translation = ""
        # Live subtitles: (text, is_draft) per sentence, or None for plain text
        self._lines = None
        self._status = ""
        self._draft_color = "gray"
        self._newest_first = False
        self._is_recording = False
        self._control_bar_pinned = False
        self.window_style = ""
        self.setWindowTitle(_("Live Subtitles"))
        self.setWindowFlag(Qt.WindowType.Window)
        self.setMouseTracking(True)
        # Per-pixel transparency for the background opacity. On Windows it
        # only takes effect when set before the native window is created, and
        # only shows in overlay mode; with a title bar the background is
        # painted fully opaque, see effective_background_alpha.
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)

        self.resize(1000, 300)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self.transcript_display = QTextBrowser(self)
        self.transcript_display.setReadOnly(True)

        self.translation_display = QTextBrowser(self)
        self.translation_display.setReadOnly(True)
        self.translation_display.hide()

        layout.addWidget(self.transcript_display)
        layout.addWidget(self.translation_display)

        for display in (self.transcript_display, self.translation_display):
            display.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
            display.customContextMenuRequested.connect(
                lambda pos, d=display: self.show_context_menu(d.mapToGlobal(pos))
            )
            display.viewport().setMouseTracking(True)
            display.viewport().installEventFilter(self)
            display.installEventFilter(self)

        # The control bar floats over the text instead of being part of the
        # layout, so showing it on hover does not make the subtitles jump
        self.control_bar = self._create_control_bar()
        self.control_bar.hide()

        self._hide_control_bar_timer = QTimer(self)
        self._hide_control_bar_timer.setSingleShot(True)
        self._hide_control_bar_timer.setInterval(self.CONTROL_BAR_HIDE_DELAY_MS)
        self._hide_control_bar_timer.timeout.connect(self._hide_control_bar_if_idle)

        self._create_shortcuts()

        self.load_settings()
        self._load_window_settings()
        self._restore_geometry()

    # ------------------------------------------------------------------ UI

    def _create_control_bar(self) -> QWidget:
        bar = QWidget(self)
        bar.setObjectName("presentationControlBar")
        bar.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        bar.setStyleSheet(
            """
            #presentationControlBar {
                background-color: rgba(30, 30, 30, 225);
                border-bottom: 1px solid rgba(255, 255, 255, 40);
            }
            #presentationControlBar QLabel { color: #DDDDDD; }
            """
        )

        layout = QHBoxLayout(bar)
        layout.setContentsMargins(6, 4, 6, 4)
        layout.setSpacing(6)

        self.record_button = QPushButton(bar)
        self.record_button.setToolTip(_("Start or stop recording") + " (Ctrl+Space)")
        self.record_button.clicked.connect(self.record_toggle_requested)
        layout.addWidget(self.record_button)

        self.pin_button = QPushButton(_("Pin on top"), bar)
        self.pin_button.setCheckable(True)
        self.pin_button.setToolTip(_("Keep this window above all other windows") + " (Ctrl+T)")
        self.pin_button.toggled.connect(self.set_always_on_top)
        layout.addWidget(self.pin_button)

        self.smaller_text_button = QPushButton("A−", bar)
        self.smaller_text_button.setToolTip(_("Smaller text") + " (Ctrl+-)")
        self.smaller_text_button.clicked.connect(lambda: self.change_text_size(-self.TEXT_SIZE_STEP))
        layout.addWidget(self.smaller_text_button)

        self.larger_text_button = QPushButton("A+", bar)
        self.larger_text_button.setToolTip(_("Larger text") + " (Ctrl+=)")
        self.larger_text_button.clicked.connect(lambda: self.change_text_size(self.TEXT_SIZE_STEP))
        layout.addWidget(self.larger_text_button)

        self.max_lines_combo = QComboBox(bar)
        self.max_lines_combo.setToolTip(_("How many of the newest lines to show"))
        for lines in self.MAX_LINES_CHOICES:
            self.max_lines_combo.addItem(self._max_lines_label(lines), lines)
        self.max_lines_combo.currentIndexChanged.connect(
            lambda index: self.set_max_lines(self.max_lines_combo.itemData(index))
        )
        layout.addWidget(self.max_lines_combo)

        self.theme_combo = QComboBox(bar)
        self.theme_combo.addItems([_("Light"), _("Dark"), _("Custom")])
        self.theme_combo.setToolTip(_("Theme"))
        self.theme_combo.currentIndexChanged.connect(self._on_theme_combo_changed)
        layout.addWidget(self.theme_combo)

        layout.addWidget(QLabel(_("Background"), bar))

        self.background_opacity_slider = QSlider(Qt.Orientation.Horizontal, bar)
        self.background_opacity_slider.setRange(0, 100)
        self.background_opacity_slider.setFixedWidth(80)
        self.background_opacity_slider.setToolTip(
            _("Background opacity. The text stays fully visible. "
              "Below 100% the window switches to overlay mode (no title bar).")
        )
        self.background_opacity_slider.valueChanged.connect(self.set_background_opacity)
        layout.addWidget(self.background_opacity_slider)

        layout.addWidget(QLabel(_("Text"), bar))

        self.text_opacity_slider = QSlider(Qt.Orientation.Horizontal, bar)
        self.text_opacity_slider.setRange(self.MIN_TEXT_OPACITY, 100)
        self.text_opacity_slider.setFixedWidth(60)
        self.text_opacity_slider.setToolTip(_("Text opacity"))
        self.text_opacity_slider.valueChanged.connect(self.set_text_opacity)
        layout.addWidget(self.text_opacity_slider)

        self.frameless_button = QPushButton(_("Overlay"), bar)
        self.frameless_button.setCheckable(True)
        self.frameless_button.setToolTip(
            _("Hide the title bar. Drag anywhere to move, drag the edges to resize.")
        )
        self.frameless_button.toggled.connect(self.set_frameless)
        layout.addWidget(self.frameless_button)

        layout.addStretch()

        self.fullscreen_button = QPushButton(_("Fullscreen"), bar)
        self.fullscreen_button.setToolTip(_("Fullscreen") + " (F11)")
        self.fullscreen_button.clicked.connect(self.toggle_fullscreen)
        layout.addWidget(self.fullscreen_button)

        self.show_controls_button = QPushButton(_("Settings"), bar)
        self.show_controls_button.setToolTip(_("Show the Live Recording window"))
        self.show_controls_button.clicked.connect(self.show_controls_requested)
        layout.addWidget(self.show_controls_button)

        self.close_button = QPushButton("✕", bar)
        self.close_button.setToolTip(_("Close"))
        self.close_button.clicked.connect(self.close)
        layout.addWidget(self.close_button)

        self._update_record_button()
        return bar

    def _create_shortcuts(self):
        def add(sequence, slot):
            shortcut = QShortcut(QKeySequence(sequence), self)
            shortcut.activated.connect(slot)

        add("F11", self.toggle_fullscreen)
        add("Ctrl+T", lambda: self.set_always_on_top(not self.is_always_on_top()))
        add("Ctrl+=", lambda: self.change_text_size(self.TEXT_SIZE_STEP))
        add("Ctrl++", lambda: self.change_text_size(self.TEXT_SIZE_STEP))
        add("Ctrl+-", lambda: self.change_text_size(-self.TEXT_SIZE_STEP))
        add("Ctrl+Space", self.record_toggle_requested.emit)
        add("Ctrl+H", lambda: self.set_control_bar_pinned(not self._control_bar_pinned))

    @staticmethod
    def _max_lines_label(lines: int) -> str:
        if lines == 0:
            return _("All lines")
        if lines == 1:
            return _("1 line")
        return _("{} lines").format(lines)

    def show_context_menu(self, global_pos: QPoint):
        menu = QMenu(self)

        record_action = menu.addAction(
            _("Stop recording") if self._is_recording else _("Start recording")
        )
        record_action.setEnabled(self.record_button.isEnabled())
        record_action.triggered.connect(self.record_toggle_requested)

        menu.addSeparator()

        pin_action = menu.addAction(_("Pin on top"))
        pin_action.setCheckable(True)
        pin_action.setChecked(self.is_always_on_top())
        pin_action.triggered.connect(self.set_always_on_top)

        frameless_action = menu.addAction(_("Overlay (no title bar)"))
        frameless_action.setCheckable(True)
        frameless_action.setChecked(self.is_frameless())
        frameless_action.triggered.connect(self.set_frameless)

        bar_action = menu.addAction(_("Always show control bar"))
        bar_action.setCheckable(True)
        bar_action.setChecked(self._control_bar_pinned)
        bar_action.triggered.connect(self.set_control_bar_pinned)

        lines_menu = menu.addMenu(_("Lines"))
        lines_group = QActionGroup(lines_menu)
        for lines in self.MAX_LINES_CHOICES:
            action = QAction(self._max_lines_label(lines), lines_group)
            action.setCheckable(True)
            action.setChecked(lines == self.max_lines())
            action.triggered.connect(lambda _checked, n=lines: self.set_max_lines(n))
            lines_menu.addAction(action)

        larger_action = menu.addAction(_("Larger text"))
        larger_action.triggered.connect(lambda: self.change_text_size(self.TEXT_SIZE_STEP))
        smaller_action = menu.addAction(_("Smaller text"))
        smaller_action.triggered.connect(lambda: self.change_text_size(-self.TEXT_SIZE_STEP))

        menu.addSeparator()

        fullscreen_action = menu.addAction(
            _("Exit fullscreen") if self.isFullScreen() else _("Fullscreen")
        )
        fullscreen_action.triggered.connect(self.toggle_fullscreen)

        controls_action = menu.addAction(_("Show Live Recording window"))
        controls_action.triggered.connect(self.show_controls_requested)

        close_action = menu.addAction(_("Close"))
        close_action.triggered.connect(self.close)

        menu.exec(global_pos)

    def contextMenuEvent(self, event):
        self.show_context_menu(event.globalPos())

    # ------------------------------------------------------------ settings

    def load_settings(self):
        """Load and apply saved presentation settings"""
        theme = self.settings.value(
            Settings.Key.PRESENTATION_WINDOW_THEME,
            "light"
        )

        # Load text size
        text_size = self.settings.value(
            Settings.Key.PRESENTATION_WINDOW_TEXT_SIZE,
            24,
            int
        )

        # Load colors based on theme
        if theme == "light":
            text_color = "#000000"
            bg_color = "#FFFFFF"
        elif theme == "dark":
            text_color = "#FFFFFF"
            bg_color = "#000000"
        else:
            text_color = self.settings.value(
                Settings.Key.PRESENTATION_WINDOW_TEXT_COLOR,
                "#000000"
            )

            bg_color = self.settings.value(
                Settings.Key.PRESENTATION_WINDOW_BACKGROUND_COLOR,
                "#FFFFFF"
            )

        self.apply_styling(text_color, bg_color, text_size)

        theme_index = {"light": 0, "dark": 1, "custom": 2}.get(theme, 0)
        self.theme_combo.blockSignals(True)
        self.theme_combo.setCurrentIndex(theme_index)
        self.theme_combo.blockSignals(False)

        # Refresh content with new styling
        self._refresh_displays()

    def _load_window_settings(self):
        always_on_top = self.settings.value(
            Settings.Key.PRESENTATION_WINDOW_ALWAYS_ON_TOP, self.DEFAULT_ALWAYS_ON_TOP
        )
        frameless = self.settings.value(
            Settings.Key.PRESENTATION_WINDOW_FRAMELESS, self.DEFAULT_FRAMELESS
        )
        max_lines = self.settings.value(
            Settings.Key.PRESENTATION_WINDOW_MAX_LINES, self.DEFAULT_MAX_LINES, int
        )

        self.set_always_on_top(always_on_top)
        self.set_frameless(frameless)
        self._sync_slider(self.background_opacity_slider, self.background_opacity())
        self._sync_slider(self.text_opacity_slider, self.text_opacity())
        self.set_max_lines(max_lines)

    def _restore_geometry(self):
        geometry = self.settings.settings.value(Settings.Key.PRESENTATION_WINDOW_GEOMETRY.value)
        if geometry is not None:
            try:
                self.restoreGeometry(geometry)
            except TypeError:
                logging.debug("Ignoring invalid saved presentation window geometry")

    def _save_geometry(self):
        self.settings.set_value(Settings.Key.PRESENTATION_WINDOW_GEOMETRY, self.saveGeometry())

    def apply_styling(self, text_color: str, bg_color: str, text_size: int):
        """Apply text color, background color and font size"""

        # Load custom CSS if it exists
        css_file_path = self.get_css_file_path()

        if os.path.exists(css_file_path):
            try:
                with open(css_file_path, "r", encoding="utf-8") as f:
                    self.window_style = f.read()
            except Exception as e:
                logging.warning(f"Failed to load custom CSS: {e}")
        else:
            # Text opacity goes into the text color alone. The background is
            # painted by the widget below, not the document body, so that its
            # opacity does not fade the text.
            text_alpha = round(self.text_opacity() * 255 / 100)
            # Drafts are dimmer, so the accurate text stands out
            self._draft_color = self._css_color(text_color, round(text_alpha * 0.55))
            self.window_style = f"""
                body {{
                    color: {self._css_color(text_color, text_alpha)};
                    font-size: {text_size}pt;
                    font-family: Arial, sans-serif;
                    padding: 0;
                    margin: 20px;
                }}
            """

        background = self._css_color(bg_color, self.effective_background_alpha())
        for display in (self.transcript_display, self.translation_display):
            display.setStyleSheet(
                f"QTextBrowser {{ background-color: {background}; border: none; }}"
            )

    def change_text_size(self, delta: int):
        current = self.settings.value(Settings.Key.PRESENTATION_WINDOW_TEXT_SIZE, 24, int)
        new_size = max(self.MIN_TEXT_SIZE, min(self.MAX_TEXT_SIZE, current + delta))
        if new_size == current:
            return
        self.settings.set_value(Settings.Key.PRESENTATION_WINDOW_TEXT_SIZE, new_size)
        self.load_settings()
        self.appearance_changed.emit()

    def _on_theme_combo_changed(self, index: int):
        theme = ["light", "dark", "custom"][index]
        self.settings.set_value(Settings.Key.PRESENTATION_WINDOW_THEME, theme)
        self.load_settings()
        self.appearance_changed.emit()

    # ------------------------------------------------------ window options

    def is_always_on_top(self) -> bool:
        return bool(self.windowFlags() & Qt.WindowType.WindowStaysOnTopHint)

    def set_always_on_top(self, enabled: bool):
        enabled = bool(enabled)
        self.settings.set_value(Settings.Key.PRESENTATION_WINDOW_ALWAYS_ON_TOP, enabled)
        self._sync_checked(self.pin_button, enabled)
        if self.is_always_on_top() != enabled:
            self._set_window_flag(Qt.WindowType.WindowStaysOnTopHint, enabled)

    def is_frameless(self) -> bool:
        return bool(self.windowFlags() & Qt.WindowType.FramelessWindowHint)

    def set_frameless(self, enabled: bool):
        enabled = bool(enabled)
        self.settings.set_value(Settings.Key.PRESENTATION_WINDOW_FRAMELESS, enabled)
        self._sync_checked(self.frameless_button, enabled)
        if self.is_frameless() != enabled:
            self._set_window_flag(Qt.WindowType.FramelessWindowHint, enabled)
        # The background can only be see-through without a title bar
        self.load_settings()
        cursor = Qt.CursorShape.ArrowCursor
        for display in (self.transcript_display, self.translation_display):
            if enabled:
                display.viewport().setCursor(cursor)
            else:
                display.viewport().unsetCursor()

    def _set_window_flag(self, flag: Qt.WindowType, enabled: bool):
        # Changing window flags hides a visible window, so show it again
        # where it was
        was_visible = self.isVisible()
        geometry = self.geometry()
        self.setWindowFlag(flag, enabled)
        if was_visible:
            self.setGeometry(geometry)
            self.show()

    def background_opacity(self) -> int:
        return self.settings.value(
            Settings.Key.PRESENTATION_WINDOW_BACKGROUND_OPACITY,
            self.DEFAULT_BACKGROUND_OPACITY,
            int,
        )

    def set_background_opacity(self, value: int):
        """Fade the background only, leaving the text as it is.

        Windows can only show what is behind a window without a title bar,
        so a see-through background switches on overlay mode.
        """
        value = max(0, min(100, int(value)))
        self.settings.set_value(Settings.Key.PRESENTATION_WINDOW_BACKGROUND_OPACITY, value)
        self._sync_slider(self.background_opacity_slider, value)
        if value < 100 and not self.is_frameless():
            self.set_frameless(True)  # also reapplies the styling
        else:
            self.load_settings()

    def text_opacity(self) -> int:
        return self.settings.value(
            Settings.Key.PRESENTATION_WINDOW_TEXT_OPACITY, self.DEFAULT_TEXT_OPACITY, int
        )

    def set_text_opacity(self, value: int):
        value = max(self.MIN_TEXT_OPACITY, min(100, int(value)))
        self.settings.set_value(Settings.Key.PRESENTATION_WINDOW_TEXT_OPACITY, value)
        self._sync_slider(self.text_opacity_slider, value)
        self.load_settings()

    def effective_background_alpha(self) -> int:
        """Alpha (0-255) the background is painted with"""
        if not self.is_frameless():
            # A window with a title bar paints transparent areas black
            return 255
        # Fully transparent pixels let mouse clicks through to the window
        # behind, so keep the minimum just above zero to stay draggable
        return max(1, round(self.background_opacity() * 255 / 100))

    @staticmethod
    def _css_color(color: str, alpha: int) -> str:
        if alpha >= 255:
            return color
        # Qt's #AARRGGBB form, as rgba() reads an alpha of 0 or 1 as a
        # fraction of 1.0 rather than out of 255
        qcolor = QColor(color)
        qcolor.setAlpha(alpha)
        return qcolor.name(QColor.NameFormat.HexArgb).upper()

    @staticmethod
    def _sync_slider(slider: QSlider, value: int):
        if slider.value() != value:
            slider.blockSignals(True)
            slider.setValue(value)
            slider.blockSignals(False)

    def max_lines(self) -> int:
        return self._max_lines

    def set_max_lines(self, lines: int):
        lines = int(lines) if lines is not None else 0
        if lines not in self.MAX_LINES_CHOICES:
            lines = 0
        self._max_lines = lines
        self.settings.set_value(Settings.Key.PRESENTATION_WINDOW_MAX_LINES, lines)

        index = self.max_lines_combo.findData(lines)
        if index != self.max_lines_combo.currentIndex():
            self.max_lines_combo.blockSignals(True)
            self.max_lines_combo.setCurrentIndex(index)
            self.max_lines_combo.blockSignals(False)

        policy = (
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
            if lines > 0
            else Qt.ScrollBarPolicy.ScrollBarAsNeeded
        )
        for display in (self.transcript_display, self.translation_display):
            display.setVerticalScrollBarPolicy(policy)

        self._refresh_displays()

    def set_newest_first(self, newest_first: bool):
        """Whether new lines are added at the top (Append above mode)"""
        self._newest_first = bool(newest_first)
        self._refresh_displays()

    def set_recording(self, is_recording: bool):
        self._is_recording = bool(is_recording)
        self._update_record_button()

    def set_record_enabled(self, enabled: bool):
        self.record_button.setEnabled(enabled)

    def _update_record_button(self):
        if self._is_recording:
            self.record_button.setText("■ " + _("Stop"))
            self.record_button.setStyleSheet("QPushButton { color: #E53935; font-weight: bold; }")
        else:
            self.record_button.setText("● " + _("Start"))
            self.record_button.setStyleSheet("")

    @staticmethod
    def _sync_checked(button: QPushButton, checked: bool):
        if button.isChecked() != checked:
            button.blockSignals(True)
            button.setChecked(checked)
            button.blockSignals(False)

    # ----------------------------------------------------------- content

    def visible_text(self, text: str) -> str:
        """The part of the text to show, keeping only the newest lines if limited"""
        if self._max_lines <= 0:
            return text
        lines = [line for line in text.splitlines() if line.strip()]
        if self._newest_first:
            lines = lines[: self._max_lines]
        else:
            lines = lines[-self._max_lines:]
        return "\n".join(lines)

    def _render(self, display: QTextBrowser, text: str):
        escaped_text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        self._render_html(display, escaped_text.replace("\n", "<br>"))

    def _render_html(self, display: QTextBrowser, html_text: str):

        html_content = f"""
                    <html>
                        <head>
                            <style>
                                {self.window_style}
                            </style>
                        </head>
                        <body>
                            {html_text}
                        </body>
                    </html>
                    """

        display.setHtml(html_content)
        display.moveCursor(
            QTextCursor.MoveOperation.Start
            if self._newest_first
            else QTextCursor.MoveOperation.End
        )

    def _refresh_displays(self):
        # Called from load_settings before the window options are loaded
        if not hasattr(self, "_max_lines"):
            return
        if self._lines is not None:
            self._render_lines()
            return
        if not self._current_transcript and self._status:
            self._render_status()
            return
        if self._current_transcript:
            self._render(self.transcript_display, self.visible_text(self._current_transcript))
        if self._current_translation:
            self._render(self.translation_display, self.visible_text(self._current_translation))

    def update_lines(self, lines):
        """Show live subtitles: (text, is_draft) per sentence, oldest first.

        Drafts, the quick preview of a sentence still being spoken, are shown
        dimmed and in italics until the accurate version replaces them.
        """
        self._lines = list(lines)
        self._current_transcript = "\n".join(text for text, _ in self._lines)
        self.translation_display.hide()
        self._render_lines()

    def _render_lines(self):
        lines = self._lines or []
        if not lines and self._status:
            self._render_status()
            return
        if self._max_lines > 0:
            lines = lines[: self._max_lines] if self._newest_first else lines[-self._max_lines:]

        parts = []
        for text, is_draft in lines:
            escaped = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
            if is_draft:
                escaped = f'<span style="color: {self._draft_color}; font-style: italic;">{escaped}</span>'
            parts.append(escaped)
        self._render_html(self.transcript_display, "<br>".join(parts))

    def set_status(self, text: str):
        """Progress messages, shown only while there are no subtitles yet"""
        self._status = text or ""
        if not self._current_transcript:
            if self._status:
                self._render_status()
            else:
                self.transcript_display.clear()

    def _render_status(self):
        escaped = self._status.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        self._render_html(
            self.transcript_display,
            f'<span style="color: {self._draft_color}; font-style: italic;">{escaped}</span>',
        )

    def update_transcripts(self, text: str):
        """Update the transcript display with new text"""
        if not text:
            return

        self._current_transcript = text
        self._render(self.transcript_display, self.visible_text(text))

    def update_translations(self, text: str):
        """Update the translation display with new text"""
        if not text:
            return

        self._current_translation = text
        self.translation_display.show()
        self._render(self.translation_display, self.visible_text(text))

    # ------------------------------------------------------- control bar

    def set_control_bar_pinned(self, pinned: bool):
        """Keep the control bar visible instead of showing it only on hover"""
        self._control_bar_pinned = bool(pinned)
        if self._control_bar_pinned:
            self._show_control_bar()
        else:
            self._hide_control_bar_timer.start()

    def _show_control_bar(self):
        self._hide_control_bar_timer.stop()
        self._position_control_bar()
        self.control_bar.show()
        self.control_bar.raise_()

    def _position_control_bar(self):
        height = self.control_bar.sizeHint().height()
        self.control_bar.setGeometry(0, 0, self.width(), height)

    def _hide_control_bar_if_idle(self):
        if self._control_bar_pinned:
            return
        # Keep it while a combo box popup or menu is open, or the mouse is still here
        if QApplication.activePopupWidget() is not None or self.rect().contains(
            self.mapFromGlobal(QCursor.pos())
        ):
            self._hide_control_bar_timer.start()
            return
        self.control_bar.hide()

    def resizeEvent(self, event):
        self._position_control_bar()
        super().resizeEvent(event)

    def showEvent(self, event):
        super().showEvent(event)
        # Show the controls briefly so they can be found
        self._show_control_bar()
        self._hide_control_bar_timer.start(3000)

    def enterEvent(self, event):
        self._show_control_bar()
        super().enterEvent(event)

    def leaveEvent(self, event):
        if not self._control_bar_pinned:
            self._hide_control_bar_timer.start(self.CONTROL_BAR_HIDE_DELAY_MS)
        super().leaveEvent(event)

    # ------------------------------------------- frameless move and resize

    def _edges_at(self, global_pos: QPoint) -> Qt.Edge:
        pos = self.mapFromGlobal(global_pos)
        margin = self.RESIZE_MARGIN
        edges = Qt.Edge(0)
        if pos.x() <= margin:
            edges |= Qt.Edge.LeftEdge
        elif pos.x() >= self.width() - margin:
            edges |= Qt.Edge.RightEdge
        if pos.y() <= margin:
            edges |= Qt.Edge.TopEdge
        elif pos.y() >= self.height() - margin:
            edges |= Qt.Edge.BottomEdge
        return edges

    @staticmethod
    def _cursor_for_edges(edges: Qt.Edge) -> Qt.CursorShape:
        left_or_right = edges & (Qt.Edge.LeftEdge | Qt.Edge.RightEdge)
        top_or_bottom = edges & (Qt.Edge.TopEdge | Qt.Edge.BottomEdge)
        if left_or_right and top_or_bottom:
            if edges in (Qt.Edge.TopEdge | Qt.Edge.LeftEdge, Qt.Edge.BottomEdge | Qt.Edge.RightEdge):
                return Qt.CursorShape.SizeFDiagCursor
            return Qt.CursorShape.SizeBDiagCursor
        if left_or_right:
            return Qt.CursorShape.SizeHorCursor
        if top_or_bottom:
            return Qt.CursorShape.SizeVerCursor
        return Qt.CursorShape.ArrowCursor

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        event_type = event.type()

        if event_type == QEvent.Type.Enter:
            self._show_control_bar()

        if self.is_frameless() and not self.isFullScreen() and isinstance(watched, QWidget):
            if event_type == QEvent.Type.MouseMove and event.buttons() == Qt.MouseButton.NoButton:
                edges = self._edges_at(event.globalPosition().toPoint())
                watched.setCursor(self._cursor_for_edges(edges))
            elif (
                event_type == QEvent.Type.MouseButtonPress
                and event.button() == Qt.MouseButton.LeftButton
            ):
                handle = self.windowHandle()
                if handle is not None:
                    edges = self._edges_at(event.globalPosition().toPoint())
                    if edges:
                        handle.startSystemResize(edges)
                    else:
                        handle.startSystemMove()
                    return True

        return super().eventFilter(watched, event)

    def mousePressEvent(self, event):
        # Covers the thin strips not under the text displays
        if (
            self.is_frameless()
            and not self.isFullScreen()
            and event.button() == Qt.MouseButton.LeftButton
            and self.windowHandle() is not None
        ):
            edges = self._edges_at(event.globalPosition().toPoint())
            if edges:
                self.windowHandle().startSystemResize(edges)
            else:
                self.windowHandle().startSystemMove()
            event.accept()
            return
        super().mousePressEvent(event)

    # ----------------------------------------------------------- general

    def toggle_fullscreen(self):
        """Toggle fullscreen mode"""
        if self.isFullScreen():
            self.showNormal()
        else:
            self.showFullScreen()

    def keyPressEvent(self, event):
        """Handle keyboard events"""
        # ESC Key exits fullscreen
        if event.key() == Qt.Key.Key_Escape and self.isFullScreen():
            self.showNormal()
            event.accept()
        else:
            super().keyPressEvent(event)

    def closeEvent(self, event: QCloseEvent):
        if not self.isFullScreen():
            self._save_geometry()
        self._hide_control_bar_timer.stop()
        super().closeEvent(event)
        self.closed.emit()

    def get_css_file_path(self) -> str:
        """Get path to custom CSS file"""
        cache_dir = user_cache_dir("Buzz")
        os.makedirs(cache_dir, exist_ok=True)

        return os.path.join(cache_dir, "presentation_window_style.css")
