import contextlib
import time
from unittest.mock import MagicMock, patch

import pytest
from pytestqt.qtbot import QtBot

from buzz.settings.recording_transcriber_mode import RecordingTranscriberMode
from buzz.settings.settings import Settings
from buzz.transcriber.transcriber import TranscriptionOptions
from buzz.translation_settings import OLLAMA, OPENAI
from buzz.widgets.presentation_window import PresentationWindow
from buzz.widgets.recording_transcriber_widget import RecordingTranscriberWidget
from buzz.widgets.transcriber.advanced_settings_dialog import AdvancedSettingsDialog
from tests.mock_sounddevice import MockInputStream, MockSoundDevice

LIVE_INDEX = list(RecordingTranscriberMode).index(RecordingTranscriberMode.LIVE_SUBTITLES)


@pytest.fixture
def live_mode():
    settings = Settings()
    settings.set_value(Settings.Key.RECORDING_TRANSCRIBER_MODE, LIVE_INDEX)
    yield
    settings.set_value(Settings.Key.RECORDING_TRANSCRIBER_MODE, 0)


@contextlib.contextmanager
def live_widget(qtbot, translating: bool):
    with (patch("sounddevice.InputStream", side_effect=MockInputStream),
          patch("buzz.transcriber.recording_transcriber.RecordingTranscriber.get_device_sample_rate",
                return_value=16_000),
          patch("sounddevice.check_input_settings")):
        widget = RecordingTranscriberWidget(custom_sounddevice=MockSoundDevice())
        qtbot.add_widget(widget)
        widget.transcription_options.enable_llm_translation = translating
        if translating:
            widget.translator = MagicMock()
        yield widget
        widget.translator = None
        time.sleep(0.3)
        widget.close()


class TestLiveSegmentsInWidget:
    @pytest.mark.timeout(60)
    def test_draft_then_final_then_translation(self, qtbot, live_mode):
        with live_widget(qtbot, translating=True) as widget:
            assert widget.is_live_subtitles

            widget.on_segment_draft(0, "회의를")
            widget.translator.enqueue_segment.assert_called_with(0, "회의를", is_draft=True)
            assert widget.live_lines(translated=False) == [("회의를", True)]

            widget.on_segment_translation(0, "The meeting", True)
            assert widget.live_lines(translated=True) == [("The meeting", True)]

            widget.on_segment_final(0, "회의를 시작하겠습니다.")
            widget.translator.enqueue_segment.assert_called_with(0, "회의를 시작하겠습니다.", is_draft=False)
            assert widget.live_lines(translated=False) == [("회의를 시작하겠습니다.", False)]
            # The draft translation shows until the accurate one arrives
            assert widget.live_lines(translated=True) == [("The meeting", True)]

            widget.on_segment_translation(0, "Let's start the meeting.", False)
            assert widget.live_lines(translated=True) == [("Let's start the meeting.", False)]
            assert "Let's start the meeting." in widget.translation_text_box.toPlainText()
            assert "회의를 시작하겠습니다." in widget.transcription_text_box.toPlainText()

    @pytest.mark.timeout(60)
    def test_late_draft_translation_ignored_after_final(self, qtbot, live_mode):
        with live_widget(qtbot, translating=True) as widget:
            widget.on_segment_final(0, "네, 알겠습니다.")
            widget.on_segment_translation(0, "Yes, got it.", False)
            widget.on_segment_translation(0, "Yes", True)
            assert widget.live_lines(translated=True) == [("Yes, got it.", False)]

    @pytest.mark.timeout(60)
    def test_noise_sentence_removes_draft(self, qtbot, live_mode):
        with live_widget(qtbot, translating=True) as widget:
            widget.on_segment_draft(2, "음")
            widget.on_segment_final(2, "")
            assert widget.live_lines(translated=False) == []
            assert 2 not in widget.live_segments

    @pytest.mark.timeout(60)
    def test_failed_translation_falls_back_to_original(self, qtbot, live_mode):
        with live_widget(qtbot, translating=True) as widget:
            widget.on_segment_final(0, "배포는 내일입니다.")
            widget.on_segment_translation(0, "", False)
            assert widget.live_lines(translated=True) == [("배포는 내일입니다.", True)]

    @pytest.mark.timeout(60)
    def test_without_ai_translation_shows_whisper_text(self, qtbot, live_mode):
        with live_widget(qtbot, translating=False) as widget:
            widget.on_segment_draft(0, "We will")
            widget.on_segment_final(0, "We will deploy tomorrow.")
            assert widget.live_lines(translated=False) == [("We will deploy tomorrow.", False)]

    @pytest.mark.timeout(60)
    def test_subtitle_window_shows_english_only(self, qtbot, live_mode):
        with live_widget(qtbot, translating=True) as widget:
            widget.on_show_presentation_clicked()
            window = widget.presentation_window

            widget.on_segment_final(0, "첫 문장입니다.")
            widget.on_segment_translation(0, "This is the first sentence.", False)
            widget.on_segment_draft(1, "두 번째")
            widget.on_segment_translation(1, "The second", True)

            assert window._lines == [("This is the first sentence.", False), ("The second", True)]
            text = window.transcript_display.toPlainText()
            assert "first sentence" in text
            assert "첫 문장" not in text
            assert window.translation_display.isHidden()
            assert "font-style:italic" in window.transcript_display.toHtml().replace(" ", "")

    @pytest.mark.timeout(60)
    def test_status_shown_and_kept_out_of_transcript(self, qtbot, live_mode):
        with live_widget(qtbot, translating=False) as widget:
            widget.set_status("Starting Whisper.cpp...")
            assert widget.status_label.text() == "Starting Whisper.cpp..."
            assert widget.transcription_text_box.toPlainText() == ""
            widget.set_status("")
            assert widget.status_label.isHidden()


class TestPresentationLines:
    def test_last_lines_and_draft_style(self, qtbot: QtBot):
        Settings().set_value(Settings.Key.PRESENTATION_WINDOW_MAX_LINES, 2)
        window = PresentationWindow()
        qtbot.add_widget(window)
        try:
            window.update_lines([("one", False), ("two", False), ("three", True)])

            text = window.transcript_display.toPlainText()
            assert "one" not in text
            assert "two" in text and "three" in text
            html = window.transcript_display.toHtml()
            assert "italic" in html
        finally:
            Settings().settings.remove(Settings.Key.PRESENTATION_WINDOW_MAX_LINES.value)
            window.close()

    def test_status_until_subtitles_arrive(self, qtbot: QtBot):
        window = PresentationWindow()
        qtbot.add_widget(window)

        window.set_status("Starting Whisper.cpp...")
        assert "Starting Whisper.cpp" in window.transcript_display.toPlainText()

        window.update_lines([("Hello.", False)])
        assert "Starting" not in window.transcript_display.toPlainText()

        # A later status does not hide the subtitles
        window.set_status("Transcription error: timeout")
        assert "Hello." in window.transcript_display.toPlainText()
        window.close()


class TestAdvancedSettingsLiveSubtitles:
    def test_live_rows_shown_for_live_mode(self, qtbot: QtBot, live_mode):
        dialog = AdvancedSettingsDialog(TranscriptionOptions(), show_recording_settings=True)
        qtbot.add_widget(dialog)
        dialog.show()

        assert dialog.meeting_context_text_edit.isVisible()
        assert dialog.sentence_pause_spin_box.isVisible()
        assert dialog.show_drafts_checkbox.isVisible()
        assert not dialog.silence_threshold_spin_box.isVisible()
        assert not dialog.transcription_step_spin_box.isVisible()

        dialog.recording_mode_combo.setCurrentIndex(0)
        assert not dialog.meeting_context_text_edit.isVisible()
        assert dialog.silence_threshold_spin_box.isVisible()
        dialog.close()

    def test_live_options_update(self, qtbot: QtBot, live_mode):
        options = TranscriptionOptions()
        dialog = AdvancedSettingsDialog(options, show_recording_settings=True)
        qtbot.add_widget(dialog)

        with qtbot.waitSignal(dialog.transcription_options_changed):
            dialog.meeting_context_text_edit.setPlainText("김민수 = Minsu Kim")
        dialog.sentence_pause_spin_box.setValue(800)
        dialog.show_drafts_checkbox.setChecked(False)

        assert options.meeting_context == "김민수 = Minsu Kim"
        assert options.sentence_pause_ms == 800
        assert options.show_drafts is False

    def test_default_prompt_is_no_longer_spanish(self, qtbot: QtBot):
        options = TranscriptionOptions(
            llm_prompt="Please translate each text sent to you from English to Spanish. Translation will be "
                       "used in an automated system, please do not add any comments or notes, just the translation."
        )
        dialog = AdvancedSettingsDialog(options)
        qtbot.add_widget(dialog)
        assert "Spanish" not in options.llm_prompt
        assert "Spanish" not in dialog.llm_prompt_text_edit.toPlainText()

    def test_service_preset_fills_url_and_model(self, qtbot: QtBot):
        settings = Settings()
        options = TranscriptionOptions(enable_llm_translation=True)
        dialog = AdvancedSettingsDialog(options)
        qtbot.add_widget(dialog)
        try:
            dialog.translation_service_combo.setCurrentIndex(dialog.translation_service_combo.findData("ollama"))
            assert dialog.translation_base_url_line_edit.text() == OLLAMA.base_url
            assert options.llm_model == OLLAMA.suggested_model
            assert settings.value(Settings.Key.TRANSLATION_BASE_URL, "") == OLLAMA.base_url

            # A preset's model is swapped, a hand-picked one is kept
            dialog.translation_service_combo.setCurrentIndex(dialog.translation_service_combo.findData("openai"))
            assert options.llm_model == OPENAI.suggested_model
            dialog.llm_model_line_edit.setText("my-model")
            dialog.translation_service_combo.setCurrentIndex(dialog.translation_service_combo.findData("ollama"))
            assert options.llm_model == "my-model"
        finally:
            settings.set_value(Settings.Key.TRANSLATION_BASE_URL, "")
            settings.set_value(Settings.Key.TRANSLATION_SERVICE, "")

    def test_test_translation_button(self, qtbot: QtBot):
        options = TranscriptionOptions(enable_llm_translation=True, llm_model="gpt-4.1-mini")
        dialog = AdvancedSettingsDialog(options)
        qtbot.add_widget(dialog)

        with patch("buzz.translator.Translator._translate_live", return_value="We will confirm the schedule."):
            dialog.test_translation_button.click()
            qtbot.waitUntil(
                lambda: "We will confirm" in dialog.test_translation_result_label.text(), timeout=5000
            )
        assert dialog.test_translation_button.isEnabled()

    def test_test_translation_failure_message(self, qtbot: QtBot):
        options = TranscriptionOptions(enable_llm_translation=True, llm_model="x")
        dialog = AdvancedSettingsDialog(options)
        qtbot.add_widget(dialog)

        with patch("buzz.translator.Translator._translate_live", return_value=""):
            dialog.test_translation_button.click()
            qtbot.waitUntil(lambda: "Failed" in dialog.test_translation_result_label.text(), timeout=5000)
