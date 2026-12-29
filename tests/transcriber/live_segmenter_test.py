import numpy as np
import pytest

from buzz.transcriber.live_segmenter import (
    FRAME_SAMPLES,
    SAMPLE_RATE,
    LiveSegmenter,
    SegmentEvent,
    resample,
)


def energy_probability(frames: np.ndarray) -> np.ndarray:
    """Stand-in for Silero: loud frames are speech"""
    rms = np.sqrt(np.mean(frames ** 2, axis=1))
    return (rms > 0.05).astype(np.float32)


def speech(seconds: float, rate: int = SAMPLE_RATE) -> np.ndarray:
    t = np.arange(int(seconds * rate)) / rate
    return (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


def silence(seconds: float, rate: int = SAMPLE_RATE) -> np.ndarray:
    return np.zeros(int(seconds * rate), dtype=np.float32)


def feed_in_blocks(segmenter: LiveSegmenter, audio: np.ndarray, block_seconds: float = 0.1, rate: int = SAMPLE_RATE):
    events = []
    block = int(block_seconds * rate)
    for i in range(0, audio.size, block):
        events.extend(segmenter.feed(audio[i:i + block]))
    return events


def make(**kwargs) -> LiveSegmenter:
    kwargs.setdefault("speech_probability", energy_probability)
    kwargs.setdefault("input_sample_rate", SAMPLE_RATE)
    return LiveSegmenter(**kwargs)


def finals(events):
    return [e for e in events if e.kind == SegmentEvent.FINAL]


def drafts(events):
    return [e for e in events if e.kind == SegmentEvent.DRAFT]


class TestLiveSegmenter:
    def test_silence_produces_nothing(self):
        segmenter = make()
        assert feed_in_blocks(segmenter, silence(5)) == []
        assert not segmenter.in_sentence
        # Only a little padding is kept while nobody speaks
        assert segmenter.buffered_seconds < 0.5

    def test_sentence_ends_on_pause(self):
        segmenter = make(pause_ms=600, padding_ms=300)
        audio = np.concatenate([silence(1), speech(2), silence(1)])

        result = finals(feed_in_blocks(segmenter, audio))

        assert len(result) == 1
        final = result[0]
        assert final.segment_id == 0
        # Two seconds of speech plus up to 300 ms of padding on each side
        assert 2.0 <= final.audio.size / SAMPLE_RATE <= 2.7
        assert final.end_time == pytest.approx(3.3, abs=0.1)

    def test_short_pause_does_not_end_sentence(self):
        segmenter = make(pause_ms=600)
        audio = np.concatenate([speech(1), silence(0.3), speech(1), silence(1)])

        result = finals(feed_in_blocks(segmenter, audio))

        assert len(result) == 1
        assert result[0].audio.size / SAMPLE_RATE >= 2.3

    def test_two_sentences_get_increasing_ids(self):
        segmenter = make(pause_ms=500)
        audio = np.concatenate([speech(1), silence(1), speech(1.5), silence(1)])

        result = finals(feed_in_blocks(segmenter, audio))

        assert [e.segment_id for e in result] == [0, 1]

    def test_drafts_every_interval_of_speech(self):
        segmenter = make(draft_interval_seconds=1.0, pause_ms=600)
        audio = np.concatenate([speech(3.2), silence(1)])

        events = feed_in_blocks(segmenter, audio)
        draft_events = drafts(events)

        assert len(draft_events) == 3
        assert all(e.segment_id == 0 for e in draft_events)
        # Each draft holds the whole sentence so far
        sizes = [e.audio.size for e in draft_events]
        assert sizes == sorted(sizes)
        # The final comes after the drafts of the same sentence
        assert events[-1].kind == SegmentEvent.FINAL

    def test_long_sentence_is_cut_at_a_pause(self):
        segmenter = make(max_sentence_seconds=6, pause_ms=800, padding_ms=0)
        # A 200 ms breath at 4.5 s, too short to end the sentence
        audio = np.concatenate([speech(4.5), silence(0.2), speech(4), silence(1.5)])

        result = finals(feed_in_blocks(segmenter, audio))

        assert len(result) == 2
        first_seconds = result[0].audio.size / SAMPLE_RATE
        assert first_seconds == pytest.approx(4.6, abs=0.15)
        assert result[1].segment_id == 1

    def test_long_sentence_without_pause_is_cut_at_maximum(self):
        segmenter = make(max_sentence_seconds=5, pause_ms=600, padding_ms=0)
        audio = np.concatenate([speech(12), silence(1)])

        result = finals(feed_in_blocks(segmenter, audio))

        assert len(result) >= 2
        assert all(e.audio.size / SAMPLE_RATE <= 5.1 for e in result)
        # Nothing is lost between the pieces
        total = sum(e.audio.size for e in result) / SAMPLE_RATE
        assert total == pytest.approx(12, abs=0.2)

    def test_blip_shorter_than_min_speech_is_ignored(self):
        segmenter = make(min_speech_ms=200)
        audio = np.concatenate([silence(1), speech(0.06), silence(2)])

        assert feed_in_blocks(segmenter, audio) == []

    def test_flush_returns_sentence_in_progress(self):
        segmenter = make()
        feed_in_blocks(segmenter, speech(1.5))

        result = segmenter.flush()

        assert len(result) == 1 and result[0].is_final
        assert segmenter.flush() == []

    def test_input_at_48khz_is_resampled(self):
        segmenter = make(input_sample_rate=48_000, pause_ms=600)
        audio = np.concatenate([speech(2, 48_000), silence(1, 48_000)])

        result = finals(feed_in_blocks(segmenter, audio, rate=48_000))

        assert len(result) == 1
        assert 2.0 <= result[0].audio.size / SAMPLE_RATE <= 2.7

    def test_odd_block_sizes(self):
        segmenter = make(pause_ms=600)
        audio = np.concatenate([speech(2), silence(1)])
        events = []
        i = 0
        for size in [1, 7, 333, FRAME_SAMPLES - 1, 4097] * 40:
            if i >= audio.size:
                break
            events.extend(segmenter.feed(audio[i:i + size]))
            i += size

        assert len(finals(events)) == 1


class TestResample:
    def test_same_rate_unchanged(self):
        audio = np.arange(10, dtype=np.float32)
        assert resample(audio, 16_000) is not None
        assert np.array_equal(resample(audio, 16_000), audio)

    def test_downsample_length(self):
        assert resample(np.zeros(48_000, dtype=np.float32), 48_000).size == 16_000


def test_silero_detects_no_speech_in_silence():
    from buzz.transcriber.live_segmenter import SileroSpeechProbability

    probability = SileroSpeechProbability()
    frames = np.zeros((10, FRAME_SAMPLES), dtype=np.float32)
    result = probability(frames)
    assert result.shape == (10,)
    assert float(result.max()) < 0.5


def test_long_run_of_two_sentences_is_cut_between_them():
    # Two sentences 0.4 s apart run together past the maximum; the cut has to
    # land in that gap, not in the middle of a word near the end
    segmenter = make(max_sentence_seconds=12, pause_ms=600, padding_ms=0)
    audio = np.concatenate([speech(6.5), silence(0.4), speech(5.5), silence(1.5)])

    result = finals(feed_in_blocks(segmenter, audio))

    assert len(result) == 2
    assert result[0].audio.size / SAMPLE_RATE == pytest.approx(6.7, abs=0.15)


def test_silero_matches_faster_whisper():
    from faster_whisper.vad import get_vad_model
    from buzz.transcriber.live_segmenter import SileroSpeechProbability

    rng = np.random.default_rng(0)
    audio = np.concatenate([silence(0.5), speech(1.0), rng.normal(0, 0.1, 8000).astype(np.float32)])
    n = audio.size // FRAME_SAMPLES
    audio = audio[: n * FRAME_SAMPLES]

    ours = SileroSpeechProbability()
    in_pieces = np.concatenate([
        ours(audio[i:i + 5 * FRAME_SAMPLES].reshape(-1, FRAME_SAMPLES))
        for i in range(0, audio.size, 5 * FRAME_SAMPLES)
    ])
    reference = np.asarray(get_vad_model()(audio)).reshape(-1)

    # The model state carried between calls shifts the odd value slightly
    assert np.allclose(in_pieces, reference, atol=0.02)
    assert np.array_equal(in_pieces > 0.5, reference > 0.5)
