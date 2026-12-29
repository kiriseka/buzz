import logging
import threading
import time

from PyQt6.QtCore import QObject, pyqtSignal, QUrl
from PyQt6.QtGui import QDesktopServices
from PyQt6.QtWidgets import (
    QDialog,
    QWidget,
    QDialogButtonBox,
    QCheckBox,
    QPlainTextEdit,
    QFormLayout,
    QLabel,
    QDoubleSpinBox,
    QLineEdit,
    QComboBox,
    QHBoxLayout,
    QPushButton,
    QSpinBox,
    QFileDialog,
    QStyle,
    QToolButton,
)

from buzz.locale import _
from buzz.transcriber.transcriber import TranscriptionOptions
from buzz.settings.settings import Settings
from buzz.settings.recording_transcriber_mode import RecordingTranscriberMode
from buzz.store.keyring_store import Key, get_password, set_password, delete_password
from buzz.translation_settings import (
    TRANSLATION_SERVICES,
    migrate_prompt,
    service_by_key,
)
from buzz.widgets.line_edit import LineEdit
from buzz.widgets.password_line_edit import PasswordLineEdit
from buzz.widgets.transcriber.initial_prompt_text_edit import InitialPromptTextEdit


TEST_TRANSLATION_TEXT = "다음 주 화요일까지 배포 일정을 확정하고 민수 씨에게 공유하겠습니다."


class _TestTranslationResult(QObject):
    """Carries the test translation result back to the GUI thread"""

    finished = pyqtSignal(str)


class AdvancedSettingsDialog(QDialog):
    transcription_options: TranscriptionOptions
    transcription_options_changed = pyqtSignal(TranscriptionOptions)
    recording_mode_changed = pyqtSignal(RecordingTranscriberMode)
    hide_unconfirmed_changed = pyqtSignal(bool)

    def __init__(
        self,
        transcription_options: TranscriptionOptions,
        parent: QWidget | None = None,
        show_recording_settings: bool = False,
    ):
        super().__init__(parent)

        self.transcription_options = transcription_options
        self.settings = Settings()

        self.setWindowTitle(_("Advanced Settings"))
        self.setMinimumWidth(800)

        layout = QFormLayout(self)
        layout.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)

        self._setup_transcription_section(layout)
        self._setup_translation_section(layout)
        if show_recording_settings:
            self._setup_recording_section(layout)
        self._setup_button_box(layout)

    def _setup_transcription_section(self, layout: QFormLayout):
        transcription_settings_title = _("Speech recognition settings")
        transcription_settings_title_label = QLabel(f"<h4>{transcription_settings_title}</h4>", self)
        layout.addRow("", transcription_settings_title_label)

        self.initial_prompt_text_edit = InitialPromptTextEdit(
            self.transcription_options.initial_prompt,
            self.transcription_options.model.model_type,
            self,
        )
        self.initial_prompt_text_edit.textChanged.connect(
            self.on_initial_prompt_changed
        )

        layout.addRow(_("Initial Prompt:"), self.initial_prompt_text_edit)

    def _setup_translation_section(self, layout: QFormLayout):
        translation_settings_title = _("Translation settings")
        translation_settings_title_label = QLabel(f"<h4>{translation_settings_title}</h4>", self)
        layout.addRow("", translation_settings_title_label)

        self.enable_llm_translation_checkbox = QCheckBox(_("Enable AI translation"))
        self.enable_llm_translation_checkbox.setChecked(self.transcription_options.enable_llm_translation)
        self.enable_llm_translation_checkbox.stateChanged.connect(self.on_enable_llm_translation_changed)
        layout.addRow("", self.enable_llm_translation_checkbox)

        self.llm_model_line_edit = LineEdit(self.transcription_options.llm_model, self)
        self.llm_model_line_edit.setPlaceholderText("add-model-id-here")
        self.llm_model_line_edit.textChanged.connect(self.on_llm_model_changed)
        self.llm_model_line_edit.setMinimumWidth(170)
        self.llm_model_line_edit.setEnabled(self.transcription_options.enable_llm_translation)
        self.llm_model_label = QLabel(_("AI model:"))
        self.llm_model_label.setEnabled(self.transcription_options.enable_llm_translation)

        self.llm_model_info_button = QToolButton(self)
        self.llm_model_info_button.setIcon(
            self.style().standardIcon(QStyle.StandardPixmap.SP_MessageBoxInformation)
        )
        self.llm_model_info_button.setToolTip(
            _("Open documentation for AI translation models")
        )
        self.llm_model_info_button.setCursor(self.llm_model_info_button.cursor())
        self.llm_model_info_button.setAutoRaise(True)
        self.llm_model_info_button.clicked.connect(self.on_llm_model_info_clicked)
        self.llm_model_info_button.setEnabled(self.transcription_options.enable_llm_translation)

        llm_model_row = QHBoxLayout()
        llm_model_row.setContentsMargins(0, 0, 0, 0)
        llm_model_row.addWidget(self.llm_model_line_edit)
        llm_model_row.addWidget(self.llm_model_info_button)
        layout.addRow(self.llm_model_label, llm_model_row)

        # The default prompt is shown pre-filled, so make it the actual value too.
        # Otherwise it is never applied unless the user edits the field.
        # This also replaces the old default, which translated into Spanish.
        self.transcription_options.llm_prompt = migrate_prompt(
            self.transcription_options.llm_prompt
        )
        self.llm_prompt_text_edit = QPlainTextEdit(self.transcription_options.llm_prompt)
        self.llm_prompt_text_edit.setEnabled(self.transcription_options.enable_llm_translation)
        self.llm_prompt_text_edit.setMinimumWidth(170)
        self.llm_prompt_text_edit.setFixedHeight(80)
        self.llm_prompt_text_edit.textChanged.connect(self.on_llm_prompt_changed)
        self.llm_prompt_label = QLabel(_("Instructions for AI:"))
        self.llm_prompt_label.setEnabled(self.transcription_options.enable_llm_translation)
        layout.addRow(self.llm_prompt_label, self.llm_prompt_text_edit)

        self._setup_translation_service_rows(layout)

    def _setup_translation_service_rows(self, layout: QFormLayout):
        """Where translation requests go: a cloud API or a local Ollama server"""
        self.translation_service_combo = QComboBox(self)
        for service in TRANSLATION_SERVICES:
            self.translation_service_combo.addItem(service.label, service.key)
        saved_service = self.settings.value(Settings.Key.TRANSLATION_SERVICE, "")
        if not saved_service:
            # Infer it for settings saved before the choice existed
            saved_base_url = self.settings.value(Settings.Key.TRANSLATION_BASE_URL, "") or self.settings.value(
                Settings.Key.CUSTOM_OPENAI_BASE_URL, ""
            )
            saved_service = next(
                (s.key for s in TRANSLATION_SERVICES if s.base_url and s.base_url == saved_base_url),
                "openai" if not saved_base_url else "custom",
            )
        index = self.translation_service_combo.findData(saved_service)
        self.translation_service_combo.setCurrentIndex(max(0, index))
        self.translation_service_combo.currentIndexChanged.connect(self.on_translation_service_changed)
        self.translation_service_combo.setFixedWidth(250)
        self.translation_service_label = QLabel(_("Translation service:"))
        layout.addRow(self.translation_service_label, self.translation_service_combo)

        base_url = self.settings.value(Settings.Key.TRANSLATION_BASE_URL, "")
        if not base_url:
            base_url = service_by_key(saved_service).base_url or self.settings.value(
                Settings.Key.CUSTOM_OPENAI_BASE_URL, ""
            )
        self.translation_base_url_line_edit = LineEdit(base_url, self)
        self.translation_base_url_line_edit.setPlaceholderText("https://api.example.com/v1")
        self.translation_base_url_line_edit.textChanged.connect(self.on_translation_base_url_changed)
        self.translation_base_url_label = QLabel(_("Server URL:"))
        layout.addRow(self.translation_base_url_label, self.translation_base_url_line_edit)

        self.translation_api_key_line_edit = PasswordLineEdit(
            get_password(Key.TRANSLATION_API_KEY) or "",
            _("Leave empty to use the OpenAI API key from Preferences"),
            self,
        )
        self.translation_api_key_line_edit.textChanged.connect(self.on_translation_api_key_changed)
        self.translation_api_key_label = QLabel(_("API key:"))
        layout.addRow(self.translation_api_key_label, self.translation_api_key_line_edit)

        self.test_translation_button = QPushButton(_("Test translation"), self)
        self.test_translation_button.clicked.connect(self.on_test_translation_clicked)
        self.test_translation_result_label = QLabel("", self)
        self.test_translation_result_label.setWordWrap(True)
        test_row = QHBoxLayout()
        test_row.setContentsMargins(0, 0, 0, 0)
        test_row.addWidget(self.test_translation_button)
        test_row.addWidget(self.test_translation_result_label, 1)
        layout.addRow("", test_row)

        self._test_translation_result = _TestTranslationResult(self)
        self._test_translation_result.finished.connect(self.on_test_translation_finished)

        self._update_translation_service_hints()
        self._set_translation_rows_enabled(self.transcription_options.enable_llm_translation)

    def _translation_service_widgets(self):
        return (
            self.translation_service_label,
            self.translation_service_combo,
            self.translation_base_url_label,
            self.translation_base_url_line_edit,
            self.translation_api_key_label,
            self.translation_api_key_line_edit,
            self.test_translation_button,
        )

    def _set_translation_rows_enabled(self, enabled: bool):
        for widget in self._translation_service_widgets():
            widget.setEnabled(enabled)

    def _update_translation_service_hints(self):
        service = service_by_key(self.translation_service_combo.currentData())
        self.translation_api_key_line_edit.setPlaceholderText(
            _("Not needed for a local server")
            if not service.needs_api_key
            else _("Leave empty to use the OpenAI API key from Preferences")
        )
        if service.suggested_model:
            self.llm_model_line_edit.setPlaceholderText(service.suggested_model)

    def on_translation_service_changed(self, index: int):
        service = service_by_key(self.translation_service_combo.itemData(index))
        self.settings.set_value(Settings.Key.TRANSLATION_SERVICE, service.key)
        if service.base_url:
            self.translation_base_url_line_edit.setText(service.base_url)
        # Suggest the service's model, unless one was picked by hand
        suggested_models = {s.suggested_model for s in TRANSLATION_SERVICES}
        current_model = self.llm_model_line_edit.text().strip()
        if service.suggested_model and (not current_model or current_model in suggested_models):
            self.llm_model_line_edit.setText(service.suggested_model)
        self._update_translation_service_hints()

    def on_translation_base_url_changed(self, text: str):
        self.settings.set_value(Settings.Key.TRANSLATION_BASE_URL, text.strip())

    def on_translation_api_key_changed(self, text: str):
        text = text.strip()
        try:
            if text:
                set_password(Key.TRANSLATION_API_KEY, text)
            elif get_password(Key.TRANSLATION_API_KEY):
                delete_password(Key.TRANSLATION_API_KEY)
        except Exception as e:  # keyring backends can be unavailable
            logging.warning("Could not save the translation API key: %s", e)

    def on_test_translation_clicked(self):
        """Translate a sample sentence with the current settings, off the GUI thread"""
        # Imported here, as the translator imports this module
        from buzz.translator import LiveItem, Translator

        self.test_translation_button.setEnabled(False)
        self.test_translation_result_label.setText(_("Translating..."))

        options = self.transcription_options
        translator = Translator(options, self)
        result = self._test_translation_result

        def run():
            started = time.monotonic()
            translation = translator._translate_live(
                LiveItem(segment_id=0, text=TEST_TRANSLATION_TEXT, is_draft=False)
            )
            seconds = time.monotonic() - started
            if translation:
                result.finished.emit(f"{translation}  ({seconds:.1f} s)")
            else:
                result.finished.emit(_("Failed. Check the server URL, model and API key. See the logs for details."))

        threading.Thread(target=run, daemon=True).start()

    def on_test_translation_finished(self, text: str):
        self.test_translation_button.setEnabled(self.transcription_options.enable_llm_translation)
        self.test_translation_result_label.setText(text)

    def _setup_recording_section(self, layout: QFormLayout):
        recording_settings_title = _("Recording settings")
        recording_settings_title_label = QLabel(f"<h4>{recording_settings_title}</h4>", self)
        layout.addRow("", recording_settings_title_label)

        self.silence_threshold_spin_box = QDoubleSpinBox(self)
        self.silence_threshold_spin_box.setRange(0.0, 1.0)
        self.silence_threshold_spin_box.setSingleStep(0.0005)
        self.silence_threshold_spin_box.setDecimals(4)
        self.silence_threshold_spin_box.setValue(self.transcription_options.silence_threshold)
        self.silence_threshold_spin_box.valueChanged.connect(self.on_silence_threshold_changed)
        self.silence_threshold_spin_box.setFixedWidth(90)
        self.silence_threshold_label = QLabel(_("Silence threshold:"))
        layout.addRow(self.silence_threshold_label, self.silence_threshold_spin_box)

        # Live recording mode
        self.recording_mode_combo = QComboBox(self)
        for mode in RecordingTranscriberMode:
            self.recording_mode_combo.addItem(mode.value)
        self.recording_mode_combo.setCurrentIndex(
            self.settings.value(Settings.Key.RECORDING_TRANSCRIBER_MODE, 0)
        )
        self.recording_mode_combo.currentIndexChanged.connect(self.on_recording_mode_changed)
        self.recording_mode_combo.setFixedWidth(300)
        layout.addRow(_("Live recording mode") + ":", self.recording_mode_combo)

        self.line_separator_line_edit = QLineEdit(self)
        line_sep_display = repr(self.transcription_options.line_separator)[1:-1] or r"\n\n"
        self.line_separator_line_edit.setText(line_sep_display)
        self.line_separator_line_edit.textChanged.connect(self.on_line_separator_changed)
        self.line_separator_label = QLabel(_("Line separator:"))
        layout.addRow(self.line_separator_label, self.line_separator_line_edit)

        self.transcription_step_spin_box = QDoubleSpinBox(self)
        self.transcription_step_spin_box.setRange(2.0, 5.0)
        self.transcription_step_spin_box.setSingleStep(0.1)
        self.transcription_step_spin_box.setDecimals(1)
        self.transcription_step_spin_box.setValue(self.transcription_options.transcription_step)
        self.transcription_step_spin_box.valueChanged.connect(self.on_transcription_step_changed)
        self.transcription_step_spin_box.setFixedWidth(80)
        self.transcription_step_label = QLabel(_("Transcription step:"))
        layout.addRow(self.transcription_step_label, self.transcription_step_spin_box)

        hide_unconfirmed = self.settings.value(
            Settings.Key.RECORDING_TRANSCRIBER_HIDE_UNCONFIRMED, True
        )
        self.hide_unconfirmed_checkbox = QCheckBox(_("Hide unconfirmed"))
        self.hide_unconfirmed_checkbox.setChecked(hide_unconfirmed)
        self.hide_unconfirmed_checkbox.stateChanged.connect(self.on_hide_unconfirmed_changed)
        self.hide_unconfirmed_label = QLabel("")
        layout.addRow(self.hide_unconfirmed_label, self.hide_unconfirmed_checkbox)

        self.meeting_context_text_edit = QPlainTextEdit(self.transcription_options.meeting_context, self)
        self.meeting_context_text_edit.setPlaceholderText(
            _("Topic, names and terms, e.g.: Weekly backend sync. 김민수 = Minsu Kim, 카프카 = Kafka, 배포 = deployment")
        )
        self.meeting_context_text_edit.setFixedHeight(70)
        self.meeting_context_text_edit.textChanged.connect(self.on_meeting_context_changed)
        self.meeting_context_label = QLabel(_("Meeting notes:"))
        self.meeting_context_label.setToolTip(
            _("Helps speech recognition and translation get names and terms right")
        )
        layout.addRow(self.meeting_context_label, self.meeting_context_text_edit)

        self.sentence_pause_spin_box = QSpinBox(self)
        self.sentence_pause_spin_box.setRange(300, 1500)
        self.sentence_pause_spin_box.setSingleStep(50)
        self.sentence_pause_spin_box.setSuffix(" ms")
        self.sentence_pause_spin_box.setValue(self.transcription_options.sentence_pause_ms)
        self.sentence_pause_spin_box.valueChanged.connect(self.on_sentence_pause_changed)
        self.sentence_pause_spin_box.setFixedWidth(100)
        self.sentence_pause_label = QLabel(_("Pause that ends a sentence:"))
        self.sentence_pause_label.setToolTip(
            _("Shorter shows subtitles sooner, longer keeps sentences whole for better translation")
        )
        layout.addRow(self.sentence_pause_label, self.sentence_pause_spin_box)

        self.show_drafts_checkbox = QCheckBox(_("Show a quick draft while someone is speaking"))
        self.show_drafts_checkbox.setChecked(self.transcription_options.show_drafts)
        self.show_drafts_checkbox.stateChanged.connect(self.on_show_drafts_changed)
        self.show_drafts_label = QLabel("")
        layout.addRow(self.show_drafts_label, self.show_drafts_checkbox)

        self._update_recording_mode_visibility(
            RecordingTranscriberMode(self.recording_mode_combo.currentText())
        )

        # Export enabled checkbox
        self._export_enabled = self.settings.value(
            Settings.Key.RECORDING_TRANSCRIBER_EXPORT_ENABLED, False
        )
        self.export_enabled_checkbox = QCheckBox(_("Enable live recording export"))
        self.export_enabled_checkbox.setChecked(self._export_enabled)
        self.export_enabled_checkbox.stateChanged.connect(self.on_export_enabled_changed)
        layout.addRow("", self.export_enabled_checkbox)

        # Export folder
        export_folder = self.settings.value(
            Settings.Key.RECORDING_TRANSCRIBER_EXPORT_FOLDER, ""
        )
        self.export_folder_line_edit = LineEdit(export_folder, self)
        self.export_folder_line_edit.setEnabled(self._export_enabled)
        self.export_folder_line_edit.textChanged.connect(self.on_export_folder_changed)
        self.export_folder_browse_button = QPushButton(_("Browse"), self)
        self.export_folder_browse_button.setEnabled(self._export_enabled)
        self.export_folder_browse_button.clicked.connect(self.on_browse_export_folder)
        export_folder_row = QHBoxLayout()
        export_folder_row.addWidget(self.export_folder_line_edit)
        export_folder_row.addWidget(self.export_folder_browse_button)
        self.export_folder_label = QLabel(_("Export folder:"))
        self.export_folder_label.setEnabled(self._export_enabled)
        layout.addRow(self.export_folder_label, export_folder_row)

        # Export file name template
        export_file_name = self.settings.value(
            Settings.Key.RECORDING_TRANSCRIBER_EXPORT_FILE_NAME, ""
        )
        self.export_file_name_line_edit = LineEdit(export_file_name, self)
        self.export_file_name_line_edit.setEnabled(self._export_enabled)
        self.export_file_name_line_edit.textChanged.connect(self.on_export_file_name_changed)
        self.export_file_name_label = QLabel(_("Export file name:"))
        self.export_file_name_label.setEnabled(self._export_enabled)
        layout.addRow(self.export_file_name_label, self.export_file_name_line_edit)

        # Export file type
        self.export_file_type_combo = QComboBox(self)
        self.export_file_type_combo.addItem(_("Text file (.txt)"), "txt")
        self.export_file_type_combo.addItem(_("CSV (.csv)"), "csv")
        current_type = self.settings.value(
            Settings.Key.RECORDING_TRANSCRIBER_EXPORT_FILE_TYPE, "txt"
        )
        type_index = self.export_file_type_combo.findData(current_type)
        if type_index >= 0:
            self.export_file_type_combo.setCurrentIndex(type_index)
        self.export_file_type_combo.setEnabled(self._export_enabled)
        self.export_file_type_combo.currentIndexChanged.connect(self.on_export_file_type_changed)
        self.export_file_type_combo.setFixedWidth(200)
        self.export_file_type_label = QLabel(_("Export file type:"))
        self.export_file_type_label.setEnabled(self._export_enabled)
        layout.addRow(self.export_file_type_label, self.export_file_type_combo)

        # Max entries
        max_entries = self.settings.value(
            Settings.Key.RECORDING_TRANSCRIBER_EXPORT_MAX_ENTRIES, 0, int
        )
        self.export_max_entries_spin = QSpinBox(self)
        self.export_max_entries_spin.setRange(0, 99)
        self.export_max_entries_spin.setValue(max_entries)
        self.export_max_entries_spin.setEnabled(self._export_enabled)
        self.export_max_entries_spin.valueChanged.connect(self.on_export_max_entries_changed)
        self.export_max_entries_spin.setFixedWidth(90)
        self.export_max_entries_label = QLabel(_("Limit export entries\n(0 = export all):"))
        self.export_max_entries_label.setEnabled(self._export_enabled)
        layout.addRow(self.export_max_entries_label, self.export_max_entries_spin)

        _field_height = self.llm_model_line_edit.sizeHint().height()
        for widget in (
            self.line_separator_line_edit,
            self.silence_threshold_spin_box,
            self.sentence_pause_spin_box,
            self.recording_mode_combo,
            self.transcription_step_spin_box,
            self.export_file_type_combo,
            self.export_max_entries_spin,
        ):
            widget.setFixedHeight(_field_height)

    def _setup_button_box(self, layout: QFormLayout):
        button_box = QDialogButtonBox(
            QDialogButtonBox.StandardButton(QDialogButtonBox.StandardButton.Ok), self
        )
        button_box.button(QDialogButtonBox.StandardButton.Ok).setText(_("Ok"))
        button_box.accepted.connect(self.accept)

        layout.addWidget(button_box)

    def on_initial_prompt_changed(self):
        self.transcription_options.initial_prompt = (
            self.initial_prompt_text_edit.toPlainText()
        )
        self.transcription_options_changed.emit(self.transcription_options)

    def on_enable_llm_translation_changed(self, state):
        self.transcription_options.enable_llm_translation = state == 2
        self.transcription_options_changed.emit(self.transcription_options)

        enabled = self.transcription_options.enable_llm_translation
        self.llm_model_label.setEnabled(enabled)
        self.llm_model_line_edit.setEnabled(enabled)
        self.llm_model_info_button.setEnabled(enabled)
        self.llm_prompt_label.setEnabled(enabled)
        self.llm_prompt_text_edit.setEnabled(enabled)
        self._set_translation_rows_enabled(enabled)

    def on_llm_model_info_clicked(self):
        QDesktopServices.openUrl(
            QUrl("https://chidiwilliams.github.io/buzz/docs/usage/translations")
        )

    def on_llm_model_changed(self, text: str):
        self.transcription_options.llm_model = text
        self.transcription_options_changed.emit(self.transcription_options)

    def on_llm_prompt_changed(self):
        self.transcription_options.llm_prompt = (
            self.llm_prompt_text_edit.toPlainText()
        )
        self.transcription_options_changed.emit(self.transcription_options)

    def on_silence_threshold_changed(self, value: float):
        self.transcription_options.silence_threshold = value
        self.transcription_options_changed.emit(self.transcription_options)

    def on_line_separator_changed(self, text: str):
        try:
            self.transcription_options.line_separator = text.encode().decode("unicode_escape")
        except UnicodeDecodeError:
            return
        self.transcription_options_changed.emit(self.transcription_options)

    def on_recording_mode_changed(self, index: int):
        self.settings.set_value(Settings.Key.RECORDING_TRANSCRIBER_MODE, index)
        mode = list(RecordingTranscriberMode)[index]
        self._update_recording_mode_visibility(mode)
        self.recording_mode_changed.emit(mode)

    def _update_recording_mode_visibility(self, mode: RecordingTranscriberMode):
        is_append_and_correct = mode == RecordingTranscriberMode.APPEND_AND_CORRECT
        is_live_subtitles = mode == RecordingTranscriberMode.LIVE_SUBTITLES
        self.line_separator_label.setVisible(not is_append_and_correct and not is_live_subtitles)
        self.line_separator_line_edit.setVisible(not is_append_and_correct and not is_live_subtitles)
        # Voice activity detection decides what is speech in this mode
        self.silence_threshold_label.setVisible(not is_live_subtitles)
        self.silence_threshold_spin_box.setVisible(not is_live_subtitles)
        for widget in (
            self.meeting_context_label,
            self.meeting_context_text_edit,
            self.sentence_pause_label,
            self.sentence_pause_spin_box,
            self.show_drafts_label,
            self.show_drafts_checkbox,
        ):
            widget.setVisible(is_live_subtitles)
        self.transcription_step_label.setVisible(is_append_and_correct)
        self.transcription_step_spin_box.setVisible(is_append_and_correct)
        self.hide_unconfirmed_label.setVisible(is_append_and_correct)
        self.hide_unconfirmed_checkbox.setVisible(is_append_and_correct)

    def on_meeting_context_changed(self):
        self.transcription_options.meeting_context = self.meeting_context_text_edit.toPlainText()
        self.transcription_options_changed.emit(self.transcription_options)

    def on_sentence_pause_changed(self, value: int):
        self.transcription_options.sentence_pause_ms = value
        self.transcription_options_changed.emit(self.transcription_options)

    def on_show_drafts_changed(self, state: int):
        self.transcription_options.show_drafts = state == 2
        self.transcription_options_changed.emit(self.transcription_options)

    def on_transcription_step_changed(self, value: float):
        self.transcription_options.transcription_step = round(value, 1)
        self.transcription_options_changed.emit(self.transcription_options)

    def on_hide_unconfirmed_changed(self, state: int):
        value = state == 2
        self.settings.set_value(Settings.Key.RECORDING_TRANSCRIBER_HIDE_UNCONFIRMED, value)
        self.hide_unconfirmed_changed.emit(value)

    def on_export_enabled_changed(self, state: int):
        self._export_enabled = state == 2
        self.settings.set_value(Settings.Key.RECORDING_TRANSCRIBER_EXPORT_ENABLED, self._export_enabled)
        for widget in (
            self.export_folder_label,
            self.export_folder_line_edit,
            self.export_folder_browse_button,
            self.export_file_name_label,
            self.export_file_name_line_edit,
            self.export_file_type_label,
            self.export_file_type_combo,
            self.export_max_entries_label,
            self.export_max_entries_spin,
        ):
            widget.setEnabled(self._export_enabled)

    def on_export_folder_changed(self, text: str):
        self.settings.set_value(Settings.Key.RECORDING_TRANSCRIBER_EXPORT_FOLDER, text)

    def on_browse_export_folder(self):
        folder = QFileDialog.getExistingDirectory(self, _("Select Export Folder"))
        if folder:
            self.export_folder_line_edit.setText(folder)

    def on_export_file_name_changed(self, text: str):
        self.settings.set_value(Settings.Key.RECORDING_TRANSCRIBER_EXPORT_FILE_NAME, text)

    def on_export_file_type_changed(self, index: int):
        file_type = self.export_file_type_combo.itemData(index)
        self.settings.set_value(Settings.Key.RECORDING_TRANSCRIBER_EXPORT_FILE_TYPE, file_type)

    def on_export_max_entries_changed(self, value: int):
        self.settings.set_value(Settings.Key.RECORDING_TRANSCRIBER_EXPORT_MAX_ENTRIES, value)
