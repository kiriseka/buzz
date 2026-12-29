from unittest.mock import Mock, patch

import pytest

from buzz.settings.settings import Settings
from buzz.transcriber.transcriber import TranscriptionOptions
from buzz.translation_settings import (
    DEFAULT_PROMPT,
    LIVE_SUBTITLES_PROMPT,
    OLD_DEFAULT_PROMPT,
    migrate_prompt,
    translation_connection,
)
from buzz.translator import LiveItem, Translator, clean_response
from buzz.widgets.transcriber.advanced_settings_dialog import AdvancedSettingsDialog


def make_translator(qtbot, **options) -> Translator:
    options.setdefault("llm_model", "gpt-4.1-mini")
    transcription_options = TranscriptionOptions(enable_llm_translation=True, **options)
    dialog = AdvancedSettingsDialog(transcription_options=transcription_options)
    qtbot.add_widget(dialog)
    return Translator(transcription_options, dialog)


def completion(text: str):
    return Mock(choices=[Mock(message=Mock(content=text))])


class TestLiveMessages:
    def test_default_prompt_becomes_interpreter_prompt(self, qtbot):
        translator = make_translator(qtbot, llm_prompt=OLD_DEFAULT_PROMPT)

        messages = translator.live_messages("안녕하세요")

        assert messages[0] == {"role": "system", "content": LIVE_SUBTITLES_PROMPT}
        assert messages[-1] == {"role": "user", "content": "안녕하세요"}

    def test_custom_prompt_is_kept(self, qtbot):
        translator = make_translator(qtbot, llm_prompt="Translate formally.")

        assert translator.live_messages("x")[0]["content"] == "Translate formally."

    def test_meeting_notes_in_system_prompt(self, qtbot):
        translator = make_translator(qtbot, meeting_context="김민수 = Minsu Kim")

        system = translator.live_messages("x")[0]["content"]

        assert "Meeting notes" in system
        assert "김민수 = Minsu Kim" in system

    def test_previous_sentences_sent_as_context(self, qtbot):
        translator = make_translator(qtbot)
        translator._context.append(("첫 번째 문장", "First sentence"))
        translator._context.append(("두 번째 문장", "Second sentence"))

        messages = translator.live_messages("세 번째")

        assert messages[1:] == [
            {"role": "user", "content": "첫 번째 문장"},
            {"role": "assistant", "content": "First sentence"},
            {"role": "user", "content": "두 번째 문장"},
            {"role": "assistant", "content": "Second sentence"},
            {"role": "user", "content": "세 번째"},
        ]

    def test_context_is_limited(self, qtbot):
        translator = make_translator(qtbot)
        for i in range(20):
            translator._context.append((f"ko {i}", f"en {i}"))

        messages = translator.live_messages("x")

        # system + 6 pairs + the new sentence
        assert len(messages) == 1 + 6 * 2 + 1
        assert messages[1]["content"] == "ko 14"

    def test_qwen3_thinking_turned_off(self, qtbot):
        translator = make_translator(qtbot, llm_model="qwen3:4b")

        assert "/no_think" in translator.live_messages("x")[0]["content"]
        assert "/no_think" not in make_translator(qtbot).live_messages("x")[0]["content"]


class TestLiveQueue:
    def test_final_translation_emitted_and_kept_as_context(self, qtbot):
        translator = make_translator(qtbot)
        client = Mock()
        client.chat.completions.create.return_value = completion("We will confirm the schedule.")
        translator._openai_client = client
        received = []
        translator.segment_translation.connect(lambda *args: received.append(args))

        translator.enqueue_segment(3, "일정을 확정하겠습니다.", is_draft=False)
        translator._process_live(translator.queue.get_nowait())

        assert received == [(3, "We will confirm the schedule.", False)]
        assert list(translator._context) == [("일정을 확정하겠습니다.", "We will confirm the schedule.")]
        kwargs = client.chat.completions.create.call_args.kwargs
        assert kwargs["temperature"] == pytest.approx(0.2)
        assert kwargs["model"] == "gpt-4.1-mini"

    def test_failed_final_emits_empty_and_skips_context(self, qtbot):
        translator = make_translator(qtbot)
        client = Mock()
        client.chat.completions.create.side_effect = RuntimeError("down")
        translator._openai_client = client
        received = []
        translator.segment_translation.connect(lambda *args: received.append(args))

        translator.enqueue_segment(1, "문장", is_draft=False)
        translator._process_live(translator.queue.get_nowait())

        assert received == [(1, "", False)]
        assert len(translator._context) == 0

    def test_older_draft_is_skipped(self, qtbot):
        translator = make_translator(qtbot)
        client = Mock()
        client.chat.completions.create.return_value = completion("draft")
        translator._openai_client = client
        received = []
        translator.segment_translation.connect(lambda *args: received.append(args))

        translator.enqueue_segment(0, "회의를", is_draft=True)
        translator.enqueue_segment(0, "회의를 시작", is_draft=True)
        first, second = translator.queue.get_nowait(), translator.queue.get_nowait()

        assert translator.is_stale(first)
        assert not translator.is_stale(second)
        translator._process_live(first)
        translator._process_live(second)
        assert client.chat.completions.create.call_count == 1
        assert received == [(0, "draft", True)]

    def test_draft_skipped_once_final_is_queued(self, qtbot):
        translator = make_translator(qtbot)
        translator.enqueue_segment(0, "회의를", is_draft=True)
        draft = translator.queue.get_nowait()
        translator.enqueue_segment(0, "회의를 시작하겠습니다.", is_draft=False)

        assert translator.is_stale(draft)

    def test_drafts_wait_while_finals_are_pending(self, qtbot):
        translator = make_translator(qtbot)
        translator.enqueue_segment(0, "첫 문장", is_draft=False)
        translator.enqueue_segment(1, "두 번째", is_draft=True)
        final, draft = translator.queue.get_nowait(), translator.queue.get_nowait()

        assert translator.is_stale(draft)
        assert not translator.is_stale(final)

    def test_start_processes_live_items_and_stops(self, qtbot):
        translator = make_translator(qtbot)
        client = Mock()
        client.chat.completions.create.return_value = completion("Hello.")
        translator._openai_client = client
        received = []
        translator.segment_translation.connect(lambda *args: received.append(args))

        translator.enqueue_segment(0, "안녕하세요.", is_draft=False)
        translator.stop()
        translator.start()

        assert received == [(0, "Hello.", False)]


class TestHelpers:
    def test_clean_response_removes_thinking(self):
        assert clean_response("<think>reasoning\nmore</think>\n\nHello.") == "Hello."
        assert clean_response('"Quoted."') == "Quoted."
        assert clean_response(None) == ""

    def test_migrate_prompt(self):
        assert migrate_prompt(OLD_DEFAULT_PROMPT) == DEFAULT_PROMPT
        assert migrate_prompt("") == DEFAULT_PROMPT
        assert migrate_prompt("My own prompt") == "My own prompt"
        assert "Spanish" not in DEFAULT_PROMPT

    def test_connection_prefers_translation_base_url(self, monkeypatch):
        monkeypatch.delenv("BUZZ_TRANSLATION_API_BASE_URL", raising=False)
        monkeypatch.delenv("BUZZ_TRANSLATION_API_BASE_URl", raising=False)
        settings = Settings()
        settings.set_value(Settings.Key.TRANSLATION_BASE_URL, "http://localhost:11434/v1")
        try:
            with patch("buzz.translation_settings.get_password", return_value=None):
                base_url, api_key = translation_connection(settings)
            assert base_url == "http://localhost:11434/v1"
            # Local servers need no key, but the client requires one
            assert api_key == "not-set"
        finally:
            settings.set_value(Settings.Key.TRANSLATION_BASE_URL, "")

    def test_connection_env_overrides(self, monkeypatch):
        monkeypatch.setenv("BUZZ_TRANSLATION_API_BASE_URl", "http://typo-name")
        monkeypatch.setenv("BUZZ_TRANSLATION_API_KEY", "key-from-env")
        base_url, api_key = translation_connection(Settings())
        assert base_url == "http://typo-name"
        assert api_key == "key-from-env"
