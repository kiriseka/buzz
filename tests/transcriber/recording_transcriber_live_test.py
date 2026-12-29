import threading
import time
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from buzz.model_loader import ModelType, TranscriptionModel
from buzz.settings.recording_transcriber_mode import RecordingTranscriberMode
from buzz.settings.settings import Settings
from buzz.transcriber.live_segmenter import SegmentEvent
from buzz.transcriber.recording_transcriber import RecordingTranscriber, build_live_prompt
from buzz.transcriber.transcriber import Task, TranscriptionOptions
from tests.mock_sounddevice import MockSoundDevice


@pytest.fixture
def live_mode():
    settings = Settings()
    settings.set_value(
        Settings.Key.RECORDING_TRANSCRIBER_MODE,
        list(RecordingTranscriberMode).index(RecordingTranscriberMode.LIVE_SUBTITLES),
    )
    yield
    settings.set_value(Settings.Key.RECORDING_TRANSCRIBER_MODE, 0)


def make_transcriber(**options) -> RecordingTranscriber:
    options.setdefault("model", TranscriptionModel(model_type=ModelType.WHISPER_CPP))
    options.setdefault("language", "ko")
    with patch("sounddevice.check_input_settings"):
        return RecordingTranscriber(
            transcription_options=TranscriptionOptions(**options),
            input_device_index=0,
            sample_rate=16000,
            model_path="/fake/path",
            sounddevice=MockSoundDevice(),
        )


class FakeSegmenter:
    """Returns scripted events on the first feed"""

    events = []

    def __init__(self, *args, **kwargs):
        self.fed = False

    @property
    def buffered_seconds(self):
        return 0.0

    def feed(self, samples):
        if self.fed:
            return []
        self.fed = True
        return list(FakeSegmenter.events)


def event(kind, segment_id):
    return SegmentEvent(kind=kind, segment_id=segment_id, audio=np.zeros(1600, dtype=np.float32), end_time=1.0)


def run_loop(transcriber, until, timeout=5.0):
    transcriber.is_running = True
    transcriber.queue = np.ones(1600, dtype=np.float32)
    thread = threading.Thread(target=transcriber._live_subtitles_loop, args=(None,))
    thread.start()
    # Signals from the loop's thread are queued to this one, so process events
    from PyQt6.QtCore import QCoreApplication

    deadline = time.time() + timeout
    while time.time() < deadline and not until():
        QCoreApplication.processEvents()
        time.sleep(0.02)
    transcriber.is_running = False
    thread.join(timeout=5)
    QCoreApplication.processEvents()


class TestLiveSubtitlesLoop:
    def test_finals_and_drafts_emitted(self, live_mode, qtbot):
        transcriber = make_transcriber(show_drafts=True)
        assert transcriber.is_live_subtitles
        FakeSegmenter.events = [event(SegmentEvent.DRAFT, 0), event(SegmentEvent.FINAL, 0), event(SegmentEvent.DRAFT, 1)]
        texts = {"draft": "회의를", "final": "회의를 시작하겠습니다."}
        prompts = []

        def fake_transcribe(samples, model, prompt, sample_rate=None):
            prompts.append(prompt)
            return {"text": texts["final"] if len(prompts) == 1 else texts["draft"]}

        finals, drafts = [], []
        transcriber.segment_final.connect(lambda i, t: finals.append((i, t)))
        transcriber.segment_draft.connect(lambda i, t: drafts.append((i, t)))

        with patch("buzz.transcriber.recording_transcriber.LiveSegmenter", FakeSegmenter), \
             patch.object(transcriber, "_transcribe", side_effect=fake_transcribe):
            run_loop(transcriber, lambda: finals and drafts)

        # The draft of sentence 0 is dropped once its final is there
        assert finals == [(0, "회의를 시작하겠습니다.")]
        assert drafts == [(1, "회의를")]
        # The next sentence is prompted with the previous one
        assert prompts[1].endswith("회의를 시작하겠습니다.")

    def test_drafts_off(self, live_mode, qtbot):
        transcriber = make_transcriber(show_drafts=False)
        FakeSegmenter.events = [event(SegmentEvent.DRAFT, 0)]
        calls = []
        with patch("buzz.transcriber.recording_transcriber.LiveSegmenter", FakeSegmenter), \
             patch.object(transcriber, "_transcribe", side_effect=lambda *a, **k: calls.append(1) or {"text": "x"}):
            run_loop(transcriber, lambda: False, timeout=0.5)
        assert calls == []

    def test_hallucination_final_reported_empty(self, live_mode, qtbot):
        transcriber = make_transcriber()
        FakeSegmenter.events = [event(SegmentEvent.FINAL, 4)]
        finals = []
        transcriber.segment_final.connect(lambda i, t: finals.append((i, t)))
        with patch("buzz.transcriber.recording_transcriber.LiveSegmenter", FakeSegmenter), \
             patch.object(transcriber, "_transcribe", return_value={"text": "시청해 주셔서 감사합니다."}):
            run_loop(transcriber, lambda: finals)
        assert finals == [(4, "")]

    def test_transcription_failure_stops_loop(self, live_mode):
        transcriber = make_transcriber()
        FakeSegmenter.events = [event(SegmentEvent.FINAL, 0)]
        with patch("buzz.transcriber.recording_transcriber.LiveSegmenter", FakeSegmenter), \
             patch.object(transcriber, "_transcribe", return_value=None):
            transcriber.is_running = True
            transcriber.queue = np.ones(1600, dtype=np.float32)
            assert transcriber._live_subtitles_loop(None) is False

    def test_slow_inference_skips_drafts(self, live_mode, qtbot):
        transcriber = make_transcriber(show_drafts=True)
        transcriber.last_inference_seconds = 10
        FakeSegmenter.events = [event(SegmentEvent.DRAFT, 0)]
        calls = []
        with patch("buzz.transcriber.recording_transcriber.LiveSegmenter", FakeSegmenter), \
             patch.object(transcriber, "_transcribe", side_effect=lambda *a, **k: calls.append(1) or {"text": "x"}):
            run_loop(transcriber, lambda: False, timeout=0.5)
        assert calls == []


class TestLiveOptions:
    def test_ai_translation_makes_whisper_transcribe(self, live_mode):
        transcriber = make_transcriber(task=Task.TRANSLATE, enable_llm_translation=True)
        assert transcriber.effective_task == Task.TRANSCRIBE

    def test_whisper_translation_kept_without_ai(self, live_mode):
        transcriber = make_transcriber(task=Task.TRANSLATE, enable_llm_translation=False)
        assert transcriber.effective_task == Task.TRANSLATE

    def test_other_modes_keep_task(self):
        transcriber = make_transcriber(task=Task.TRANSLATE, enable_llm_translation=True)
        assert not transcriber.is_live_subtitles
        assert transcriber.effective_task == Task.TRANSLATE

    def test_live_queue_keeps_minutes_of_audio(self, live_mode):
        transcriber = make_transcriber()
        assert transcriber.max_queue_size >= 60 * 16000

    def test_server_command_for_live_subtitles(self, live_mode, monkeypatch):
        monkeypatch.setenv("BUZZ_FORCE_CPU", "true")
        transcriber = make_transcriber(task=Task.TRANSLATE, enable_llm_translation=True)
        with patch("subprocess.Popen") as mock_popen, patch("time.sleep"), \
             patch.object(transcriber, "_wait_for_whisper_server"):
            process = MagicMock()
            process.poll.return_value = None
            process.stderr = iter([])
            mock_popen.return_value = process
            statuses = []
            transcriber.status.connect(statuses.append)
            transcriber.is_running = True
            try:
                transcriber.start_local_whisper_server()
            finally:
                transcriber.is_running = False

            cmd = mock_popen.call_args.args[0]
        transcriber.process = None
        assert "--beam-size" in cmd and cmd[cmd.index("--beam-size") + 1] == "5"
        assert "--no-gpu" in cmd
        assert "--translate" not in cmd
        assert cmd[cmd.index("--language") + 1] == "ko"
        assert statuses[0].startswith("Starting")

    def test_wait_for_server_returns_once_listening(self):
        transcriber = make_transcriber()
        transcriber.process = MagicMock()
        transcriber.process.poll.return_value = None
        transcriber.is_running = True
        transcriber._server_listening.set()
        started = time.monotonic()
        transcriber._wait_for_whisper_server(timeout=5)
        assert time.monotonic() - started < 1
        transcriber.process = None

    def test_wait_for_server_gives_up_at_timeout(self):
        transcriber = make_transcriber()
        transcriber.process = MagicMock()
        transcriber.process.poll.return_value = None
        transcriber.is_running = True
        transcriber._stderr_lines = []
        started = time.monotonic()
        transcriber._wait_for_whisper_server(timeout=0.5)
        assert 0.4 < time.monotonic() - started < 2
        transcriber.process = None

    def test_api_error_reported_as_status(self):
        transcriber = make_transcriber()
        transcriber.openai_client = MagicMock()
        transcriber.openai_client.audio.transcriptions.create.side_effect = RuntimeError("boom")
        transcriber.is_running = True
        statuses = []
        transcriber.status.connect(statuses.append)

        result = transcriber._transcribe_via_api(np.zeros(1600, dtype=np.float32), "")

        transcriber.is_running = False
        assert result == {"text": ""}
        assert "boom" in statuses[0]


class TestBuildLivePrompt:
    def test_combines_context_and_previous_sentence(self):
        prompt = build_live_prompt("카프카 배포", "", "어제 회의에서 말씀드린 대로")
        assert prompt == "카프카 배포 어제 회의에서 말씀드린 대로"

    def test_limits_length(self):
        prompt = build_live_prompt("가" * 500, "", "나" * 500)
        assert len(prompt) <= 120 + 1 + 100
        # The end of the previous sentence is what matters for continuity
        assert prompt.endswith("나" * 100)

    def test_empty(self):
        assert build_live_prompt("", "", "") == ""
