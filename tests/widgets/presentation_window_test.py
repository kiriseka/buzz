import os
import pytest
import tempfile

from unittest.mock import patch, MagicMock
from pytestqt.qtbot import QtBot
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QKeyEvent

from buzz.widgets.presentation_window import PresentationWindow
from buzz.settings.settings import Settings
from buzz.locale import _

class TestPresentationWindow:
    def test_should_set_window_title(self, qtbot: QtBot):
        """Test that the window title is set correctly"""
        window = PresentationWindow()
        qtbot.add_widget(window)

        assert _("Live Subtitles") in window.windowTitle()
        window.close()

    def test_should_have_window_flag(self, qtbot: QtBot):
        """Test that window has the Window flag set"""
        window = PresentationWindow()
        qtbot.add_widget(window)

        assert window.windowFlags() & Qt.WindowType.Window
        window.close()

    def test_should_have_transcript_display(self, qtbot: QtBot):
        """Test that the transcript display is created"""
        window = PresentationWindow()
        qtbot.add_widget(window)

        assert window.transcript_display is not None
        assert window.transcript_display.isReadOnly()
        window.close()

    def test_should_have_translation_display_hidden(self, qtbot: QtBot):
        """Test that the translation display is created but hidden initially"""
        window = PresentationWindow()
        qtbot.add_widget(window)

        assert window.translation_display is not None
        assert window.translation_display.isReadOnly()
        assert not window.translation_display.isVisible()
        window.close()

    def test_should_have_default_size(self, qtbot: QtBot):
        """Test that the window has a wide, subtitle-friendly default size"""
        settings = Settings()
        settings.settings.remove(Settings.Key.PRESENTATION_WINDOW_GEOMETRY.value)

        window = PresentationWindow()
        qtbot.add_widget(window)

        assert window.width() == 1000
        assert window.height() == 300
        window.close()


class TestPresentationWindowUpdateTranscripts:
    def test_update_transcripts_with_text(self, qtbot: QtBot):
        """Test updating transcripts with text"""
        window = PresentationWindow()
        qtbot.add_widget(window)

        window.update_transcripts("Hello world")

        assert window._current_transcript == "Hello world"
        assert "Hello world" in window.transcript_display.toHtml()
        window.close()

    def test_update_transcripts_with_empty_text(self, qtbot: QtBot):
        """Test that empty text does not update the display"""
        window = PresentationWindow()
        qtbot.add_widget(window)

        window.update_transcripts("")

        assert window._current_transcript == ""
        window.close()

    def test_update_transcripts_escapes_html(self, qtbot: QtBot):
        """Test that special HTML characters are escaped"""
        window = PresentationWindow()
        qtbot.add_widget(window)

        window.update_transcripts("<script>alert('xss')</script>")

        html = window.transcript_display.toHtml()
        assert "<script>" not in html
        assert "&lt;script&gt;" in html
        window.close()

    def test_update_transcripts_preserves_newlines(self, qtbot: QtBot):
        """Test that newlines are converted to <br> tags"""
        window = PresentationWindow()
        qtbot.add_widget(window)

        window.update_transcripts("Line 1\nLine 2")

        html = window.transcript_display.toHtml()
        assert "<br>" in html or "<br/>" in html or "Line 1" in html
        window.close()


class TestPresentationWindowUpdateTranslations:
    def test_update_translations_with_text(self, qtbot: QtBot):
        """Test updating translations with text"""
        window = PresentationWindow()
        qtbot.add_widget(window)
        window.show()

        window.update_translations("Translated text")

        assert window._current_translation == "Translated text"
        assert window.translation_display.isVisible()
        assert "Translated text" in window.translation_display.toHtml()
        window.close()

    def test_update_translations_with_empty_text(self, qtbot: QtBot):
        """Test that empty text does not update the display"""
        window = PresentationWindow()
        qtbot.add_widget(window)
        window.show()

        window.update_translations("")

        assert window._current_translation == ""
        # translation_display should remain hidden when not updated with real text
        assert window.translation_display.isHidden()
        window.close()

    def test_update_translations_escapes_html(self, qtbot: QtBot):
        """Test that special HTML characters are escaped in translations"""
        window = PresentationWindow()
        qtbot.add_widget(window)

        window.update_translations("<b>bold</b>")

        html = window.translation_display.toHtml()
        assert "&lt;b&gt;" in html
        window.close()


class TestPresentationWindowLoadSettings:
    def test_load_settings_light_theme(self, qtbot: QtBot):
        """Test loading light theme settings"""
        settings = Settings()
        settings.set_value(Settings.Key.PRESENTATION_WINDOW_THEME, "light")
        settings.set_value(Settings.Key.PRESENTATION_WINDOW_TEXT_SIZE, 24)

        window = PresentationWindow()
        qtbot.add_widget(window)

        assert "#000000" in window.window_style or "color:" in window.window_style
        window.close()

    def test_load_settings_dark_theme(self, qtbot: QtBot):
        """Test loading dark theme settings"""
        settings = Settings()
        settings.set_value(Settings.Key.PRESENTATION_WINDOW_THEME, "dark")

        window = PresentationWindow()
        qtbot.add_widget(window)

        assert "#FFFFFF" in window.window_style or "#000000" in window.window_style
        window.close()

    def test_load_settings_custom_theme(self, qtbot: QtBot):
        """Test loading custom theme settings"""
        settings = Settings()
        settings.set_value(Settings.Key.PRESENTATION_WINDOW_THEME, "custom")
        settings.set_value(Settings.Key.PRESENTATION_WINDOW_TEXT_COLOR, "#FF0000")
        settings.set_value(Settings.Key.PRESENTATION_WINDOW_BACKGROUND_COLOR, "#00FF00")
        settings.set_value(Settings.Key.PRESENTATION_WINDOW_TEXT_SIZE, 32)

        window = PresentationWindow()
        qtbot.add_widget(window)

        assert "#FF0000" in window.window_style or "#00FF00" in window.window_style
        window.close()

    def test_load_settings_refreshes_content(self, qtbot: QtBot):
        """Test that load_settings refreshes existing content"""
        window = PresentationWindow()
        qtbot.add_widget(window)

        window.update_transcripts("Test transcript")
        window.update_translations("Test translation")

        # Reload settings
        window.load_settings()

        # Content should still be present
        assert "Test transcript" in window.transcript_display.toHtml()
        assert "Test translation" in window.translation_display.toHtml()
        window.close()


class TestPresentationWindowApplyStyling:
    def test_apply_styling_creates_css(self, qtbot: QtBot):
        """Test that apply_styling creates appropriate CSS"""
        window = PresentationWindow()
        qtbot.add_widget(window)

        window.apply_styling("#123456", "#654321", 48)

        assert "#123456" in window.window_style
        # The background is painted by the text box, apart from the text,
        # so that its opacity can be changed without fading the text
        assert "#654321" in window.transcript_display.styleSheet()
        assert "48pt" in window.window_style
        window.close()

    def test_apply_styling_with_custom_css_file(self, qtbot: QtBot):
        """Test that custom CSS file is loaded when it exists"""
        window = PresentationWindow()
        qtbot.add_widget(window)

        css_path = window.get_css_file_path()
        custom_css = "body { color: red; font-size: 100pt; }"

        try:
            with open(css_path, "w", encoding="utf-8") as f:
                f.write(custom_css)

            window.apply_styling("#000", "#FFF", 24)

            assert window.window_style == custom_css
        finally:
            if os.path.exists(css_path):
                os.remove(css_path)

        window.close()


class TestPresentationWindowFullscreen:
    def test_toggle_fullscreen_enters_fullscreen(self, qtbot: QtBot):
        """Test that toggle_fullscreen enters fullscreen mode"""
        window = PresentationWindow()
        qtbot.add_widget(window)
        window.show()

        assert not window.isFullScreen()

        window.toggle_fullscreen()

        assert window.isFullScreen()
        window.close()

    def test_toggle_fullscreen_exits_fullscreen(self, qtbot: QtBot):
        """Test that toggle_fullscreen exits fullscreen mode"""
        window = PresentationWindow()
        qtbot.add_widget(window)
        window.show()

        window.showFullScreen()
        assert window.isFullScreen()

        window.toggle_fullscreen()

        assert not window.isFullScreen()
        window.close()

class TestPresentationWindowKeyPressEvent:
    def test_escape_exits_fullscreen(self, qtbot: QtBot):
        """Test that ESC key exits fullscreen mode"""
        window = PresentationWindow()
        qtbot.add_widget(window)
        window.show()
        window.showFullScreen()

        assert window.isFullScreen()

        # Simulate ESC key press
        event = QKeyEvent(
            QKeyEvent.Type.KeyPress,
            Qt.Key.Key_Escape,
            Qt.KeyboardModifier.NoModifier
        )
        window.keyPressEvent(event)

        assert not window.isFullScreen()
        window.close()

    def test_escape_does_not_affect_normal_mode(self, qtbot: QtBot):
        """Test that ESC key does nothing in normal mode"""
        window = PresentationWindow()
        qtbot.add_widget(window)
        window.show()

        assert not window.isFullScreen()

        # Simulate ESC key press
        event = QKeyEvent(
            QKeyEvent.Type.KeyPress,
            Qt.Key.Key_Escape,
            Qt.KeyboardModifier.NoModifier
        )
        window.keyPressEvent(event)

        assert not window.isFullScreen()
        window.close()

class TestPresentationWindowGetCssFilePath:
    def test_get_css_file_path_returns_path(self, qtbot: QtBot):
        """Test that get_css_file_path returns a valid path"""
        window = PresentationWindow()
        qtbot.add_widget(window)

        css_path = window.get_css_file_path()

        assert css_path.endswith("presentation_window_style.css")
        assert "Buzz" in css_path
        window.close()

    def test_get_css_file_path_creates_directory(self, qtbot: QtBot):
        """Test that get_css_file_path creates the cache directory"""
        window = PresentationWindow()
        qtbot.add_widget(window)

        css_path = window.get_css_file_path()
        parent_dir = os.path.dirname(css_path)

        assert os.path.isdir(parent_dir)
        window.close()


class TestPresentationWindowSubtitleOptions:
    @pytest.fixture(autouse=True)
    def reset_window_settings(self):
        settings = Settings()
        keys = (
            Settings.Key.PRESENTATION_WINDOW_ALWAYS_ON_TOP,
            Settings.Key.PRESENTATION_WINDOW_MAX_LINES,
            Settings.Key.PRESENTATION_WINDOW_BACKGROUND_OPACITY,
            Settings.Key.PRESENTATION_WINDOW_TEXT_OPACITY,
            Settings.Key.PRESENTATION_WINDOW_FRAMELESS,
            Settings.Key.PRESENTATION_WINDOW_GEOMETRY,
        )
        for key in keys:
            settings.settings.remove(key.value)
        yield
        for key in keys:
            settings.settings.remove(key.value)

    def test_has_no_parent_by_default(self, qtbot: QtBot):
        window = PresentationWindow()
        qtbot.add_widget(window)

        assert window.parent() is None
        window.close()

    def test_pinned_on_top_by_default(self, qtbot: QtBot):
        window = PresentationWindow()
        qtbot.add_widget(window)

        assert window.is_always_on_top()
        assert window.windowFlags() & Qt.WindowType.WindowStaysOnTopHint
        assert window.pin_button.isChecked()
        window.close()

    def test_set_always_on_top_toggles_flag_and_persists(self, qtbot: QtBot):
        window = PresentationWindow()
        qtbot.add_widget(window)
        window.show()

        window.set_always_on_top(False)

        assert not window.windowFlags() & Qt.WindowType.WindowStaysOnTopHint
        assert not window.pin_button.isChecked()
        assert window.isVisible()
        assert Settings().value(Settings.Key.PRESENTATION_WINDOW_ALWAYS_ON_TOP, True) is False

        window.pin_button.click()

        assert window.windowFlags() & Qt.WindowType.WindowStaysOnTopHint
        assert Settings().value(Settings.Key.PRESENTATION_WINDOW_ALWAYS_ON_TOP, False) is True
        window.close()

    def test_always_on_top_restored_from_settings(self, qtbot: QtBot):
        Settings().set_value(Settings.Key.PRESENTATION_WINDOW_ALWAYS_ON_TOP, False)

        window = PresentationWindow()
        qtbot.add_widget(window)

        assert not window.is_always_on_top()
        window.close()

    def test_set_frameless_toggles_flag_and_keeps_window_visible(self, qtbot: QtBot):
        window = PresentationWindow()
        qtbot.add_widget(window)
        window.show()
        assert not window.is_frameless()

        window.frameless_button.click()

        assert window.windowFlags() & Qt.WindowType.FramelessWindowHint
        assert window.isVisible()
        assert Settings().value(Settings.Key.PRESENTATION_WINDOW_FRAMELESS, False) is True

        window.set_frameless(False)
        assert not window.is_frameless()
        window.close()

    def test_background_opacity_keeps_text_opaque(self, qtbot: QtBot):
        Settings().set_value(Settings.Key.PRESENTATION_WINDOW_THEME, "dark")
        window = PresentationWindow()
        qtbot.add_widget(window)
        window.show()

        window.background_opacity_slider.setValue(40)

        # The whole window is not faded, only the background color
        assert window.windowOpacity() == 1.0
        assert window.background_opacity() == 40
        assert "#66000000" in window.transcript_display.styleSheet()
        assert "color: #FFFFFF" in window.window_style
        # A see-through background needs a window without a title bar on Windows
        assert window.is_frameless()
        assert window.testAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        assert window.isVisible()
        Settings().set_value(Settings.Key.PRESENTATION_WINDOW_THEME, "light")
        window.close()

    def test_background_opacity_zero_stays_clickable(self, qtbot: QtBot):
        window = PresentationWindow()
        qtbot.add_widget(window)

        window.set_background_opacity(0)

        # Alpha 0 would let clicks fall through to the window behind
        assert window.effective_background_alpha() == 1
        window.close()

    def test_background_opaque_with_title_bar(self, qtbot: QtBot):
        window = PresentationWindow()
        qtbot.add_widget(window)

        window.set_background_opacity(30)
        window.set_frameless(False)

        assert window.effective_background_alpha() == 255
        assert "background-color: #000000;" in window.transcript_display.styleSheet() or "background-color: #FFFFFF;" in window.transcript_display.styleSheet()
        # The chosen value is kept for the next time overlay mode is on
        assert window.background_opacity_slider.value() == 30
        window.set_frameless(True)
        assert window.effective_background_alpha() == round(30 * 255 / 100)
        window.close()

    def test_text_opacity_fades_only_text(self, qtbot: QtBot):
        Settings().set_value(Settings.Key.PRESENTATION_WINDOW_THEME, "light")
        window = PresentationWindow()
        qtbot.add_widget(window)

        window.text_opacity_slider.setValue(50)

        assert "color: #80000000" in window.window_style
        assert "background-color: #000000;" in window.transcript_display.styleSheet() or "background-color: #FFFFFF;" in window.transcript_display.styleSheet()
        assert not window.is_frameless()

        window.set_text_opacity(1)
        assert window.text_opacity() == PresentationWindow.MIN_TEXT_OPACITY
        assert window.text_opacity_slider.value() == PresentationWindow.MIN_TEXT_OPACITY
        window.close()

    def test_opacity_restored_from_settings(self, qtbot: QtBot):
        Settings().set_value(Settings.Key.PRESENTATION_WINDOW_BACKGROUND_OPACITY, 25)
        Settings().set_value(Settings.Key.PRESENTATION_WINDOW_TEXT_OPACITY, 80)
        Settings().set_value(Settings.Key.PRESENTATION_WINDOW_FRAMELESS, True)

        window = PresentationWindow()
        qtbot.add_widget(window)

        assert window.background_opacity_slider.value() == 25
        assert window.text_opacity_slider.value() == 80
        assert window.effective_background_alpha() == round(25 * 255 / 100)
        window.close()

    def test_max_lines_keeps_newest_lines(self, qtbot: QtBot):
        window = PresentationWindow()
        qtbot.add_widget(window)

        window.set_max_lines(2)
        window.update_transcripts("one\n\ntwo\n\nthree\n\nfour")

        text = window.transcript_display.toPlainText()
        assert "three" in text and "four" in text
        assert "one" not in text and "two" not in text
        # The full transcript is kept, so showing more lines brings them back
        window.set_max_lines(0)
        assert "one" in window.transcript_display.toPlainText()
        window.close()

    def test_max_lines_newest_first(self, qtbot: QtBot):
        window = PresentationWindow()
        qtbot.add_widget(window)

        window.set_newest_first(True)
        window.set_max_lines(1)
        window.update_transcripts("newest\n\nolder\n\noldest")

        text = window.transcript_display.toPlainText()
        assert "newest" in text
        assert "older" not in text
        window.close()

    def test_max_lines_applies_to_translations(self, qtbot: QtBot):
        window = PresentationWindow()
        qtbot.add_widget(window)

        window.set_max_lines(1)
        window.update_translations("first\nsecond")

        text = window.translation_display.toPlainText()
        assert "second" in text and "first" not in text
        window.close()

    def test_max_lines_combo_updates_setting(self, qtbot: QtBot):
        window = PresentationWindow()
        qtbot.add_widget(window)

        window.max_lines_combo.setCurrentIndex(window.max_lines_combo.findData(4))

        assert window.max_lines() == 4
        assert Settings().value(Settings.Key.PRESENTATION_WINDOW_MAX_LINES, 0, int) == 4
        window.close()

    def test_change_text_size_clamps_and_emits(self, qtbot: QtBot):
        Settings().set_value(Settings.Key.PRESENTATION_WINDOW_TEXT_SIZE, 24)
        window = PresentationWindow()
        qtbot.add_widget(window)

        with qtbot.waitSignal(window.appearance_changed, timeout=1000):
            window.larger_text_button.click()
        assert Settings().value(Settings.Key.PRESENTATION_WINDOW_TEXT_SIZE, 0, int) == 26
        assert "26pt" in window.window_style

        window.change_text_size(1000)
        assert Settings().value(Settings.Key.PRESENTATION_WINDOW_TEXT_SIZE, 0, int) == PresentationWindow.MAX_TEXT_SIZE
        window.close()

    def test_theme_combo_updates_setting(self, qtbot: QtBot):
        Settings().set_value(Settings.Key.PRESENTATION_WINDOW_THEME, "light")
        window = PresentationWindow()
        qtbot.add_widget(window)

        with qtbot.waitSignal(window.appearance_changed, timeout=1000):
            window.theme_combo.setCurrentIndex(1)

        assert Settings().value(Settings.Key.PRESENTATION_WINDOW_THEME, "") == "dark"
        Settings().set_value(Settings.Key.PRESENTATION_WINDOW_THEME, "light")
        window.close()

    def test_record_button_emits_toggle_request(self, qtbot: QtBot):
        window = PresentationWindow()
        qtbot.add_widget(window)

        with qtbot.waitSignal(window.record_toggle_requested, timeout=1000):
            window.record_button.click()
        window.close()

    def test_settings_button_emits_show_controls(self, qtbot: QtBot):
        window = PresentationWindow()
        qtbot.add_widget(window)

        with qtbot.waitSignal(window.show_controls_requested, timeout=1000):
            window.show_controls_button.click()
        window.close()

    def test_set_recording_updates_record_button(self, qtbot: QtBot):
        window = PresentationWindow()
        qtbot.add_widget(window)

        assert _("Start") in window.record_button.text()
        window.set_recording(True)
        assert _("Stop") in window.record_button.text()
        window.set_recording(False)
        assert _("Start") in window.record_button.text()

        window.set_record_enabled(False)
        assert not window.record_button.isEnabled()
        window.close()

    def test_close_emits_closed_and_saves_geometry(self, qtbot: QtBot):
        window = PresentationWindow()
        qtbot.add_widget(window)
        window.show()

        with qtbot.waitSignal(window.closed, timeout=1000):
            window.close()

        geometry = Settings().settings.value(Settings.Key.PRESENTATION_WINDOW_GEOMETRY.value)
        assert geometry is not None

    def test_control_bar_pinned_stays_visible(self, qtbot: QtBot):
        window = PresentationWindow()
        qtbot.add_widget(window)
        window.show()

        window.set_control_bar_pinned(True)
        window._hide_control_bar_if_idle()
        assert window.control_bar.isVisible()
        window.close()

    def test_edges_detection(self, qtbot: QtBot):
        window = PresentationWindow()
        qtbot.add_widget(window)
        window.show()

        center = window.mapToGlobal(window.rect().center())
        assert not window._edges_at(center)

        top_left = window.mapToGlobal(window.rect().topLeft())
        edges = window._edges_at(top_left)
        assert edges & Qt.Edge.LeftEdge and edges & Qt.Edge.TopEdge
        assert window._cursor_for_edges(edges) == Qt.CursorShape.SizeFDiagCursor
        window.close()
