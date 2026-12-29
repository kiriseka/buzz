from unittest.mock import patch

from PyQt6.QtCore import Qt
from pytestqt.qtbot import QtBot

from buzz.widgets.main_window_toolbar import MainWindowToolbar


class TestMainWindowToolbar:
    def test_record_window_is_deleted_on_close(self, qtbot: QtBot, shortcuts):
        toolbar = MainWindowToolbar(shortcuts=shortcuts, parent=None)
        qtbot.add_widget(toolbar)

        with patch(
            "buzz.widgets.recording_transcriber_widget.RecordingTranscriberWidget"
        ) as mock_widget_class:
            toolbar.on_record_action_triggered()

        window = mock_widget_class.return_value
        window.setAttribute.assert_called_once_with(Qt.WidgetAttribute.WA_DeleteOnClose)
        window.show.assert_called_once()

    def test_record_window_has_no_parent_and_is_tracked(self, qtbot: QtBot, shortcuts):
        toolbar = MainWindowToolbar(shortcuts=shortcuts, parent=None)
        qtbot.add_widget(toolbar)

        with patch(
            "buzz.widgets.recording_transcriber_widget.RecordingTranscriberWidget"
        ) as mock_widget_class:
            toolbar.on_record_action_triggered()

        args, kwargs = mock_widget_class.call_args
        assert args[0] is None
        assert kwargs["owner_window"] is toolbar.window()

        window = mock_widget_class.return_value
        assert window in toolbar._recording_windows

        with patch("buzz.widgets.main_window_toolbar.sip.isdeleted", return_value=False):
            toolbar.close_recording_windows()
            window.close.assert_called_once()

            toolbar._on_recording_window_destroyed(window)
        assert window not in toolbar._recording_windows
