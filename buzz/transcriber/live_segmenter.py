"""Cuts a live audio stream into whole sentences using voice activity detection.

Fixed-size chunks split sentences mid-thought and send silence to Whisper,
where it turns into hallucinated text. The segmenter instead follows speech
frame by frame and reports:

* a draft of the sentence still being spoken, every few seconds of speech,
  so a quick preview can be shown, and
* the final sentence once the speaker pauses (or it gets too long), which is
  what gets transcribed and translated with care.

It is pure logic over numpy arrays: the speech detector is injectable, so it
can be tested without audio hardware or the Silero model.
"""
import importlib.util
import logging
import os
from dataclasses import dataclass
from typing import Callable, List, Optional

import numpy as np

SAMPLE_RATE = 16_000
FRAME_SAMPLES = 512  # 32 ms at 16 kHz, the window size of Silero VAD
FRAME_SECONDS = FRAME_SAMPLES / SAMPLE_RATE

# Takes frames of shape (n, FRAME_SAMPLES), returns n speech probabilities
SpeechProbabilityFn = Callable[[np.ndarray], np.ndarray]


@dataclass
class SegmentEvent:
    DRAFT = "draft"
    FINAL = "final"

    kind: str
    segment_id: int
    audio: np.ndarray  # 16 kHz mono float32
    # Position in the stream, in seconds, where this audio ends
    end_time: float

    @property
    def is_final(self) -> bool:
        return self.kind == self.FINAL


def resample(samples: np.ndarray, from_rate: int, to_rate: int = SAMPLE_RATE) -> np.ndarray:
    if from_rate == to_rate or samples.size == 0:
        return samples.astype(np.float32, copy=False)
    target_size = int(round(samples.size * to_rate / from_rate))
    if target_size <= 0:
        return np.zeros(0, dtype=np.float32)
    source_positions = np.linspace(0, samples.size - 1, num=target_size)
    return np.interp(source_positions, np.arange(samples.size), samples).astype(np.float32)


CONTEXT_SAMPLES = 64


def silero_model_path() -> str:
    """The Silero VAD model shipped with faster-whisper.

    Found without importing faster_whisper, which loads its whole speech
    recognition stack and took 16 s, delaying the first subtitle.
    """
    spec = importlib.util.find_spec("faster_whisper")
    if spec is None or not spec.submodule_search_locations:
        raise RuntimeError("faster-whisper, which provides the Silero VAD model, is not installed")
    return os.path.join(spec.submodule_search_locations[0], "assets", "silero_vad_v6.onnx")


class SileroSpeechProbability:
    """Speech probability of each 32 ms frame, from the Silero VAD model"""

    def __init__(self):
        import onnxruntime

        options = onnxruntime.SessionOptions()
        options.inter_op_num_threads = 1
        options.intra_op_num_threads = 1
        options.enable_cpu_mem_arena = False
        options.log_severity_level = 4
        self.session = onnxruntime.InferenceSession(
            silero_model_path(), providers=["CPUExecutionProvider"], sess_options=options
        )
        # The model's state carries over between calls, as for one long recording
        self._h = np.zeros((1, 1, 128), dtype=np.float32)
        self._c = np.zeros((1, 1, 128), dtype=np.float32)
        self._context = np.zeros(CONTEXT_SAMPLES, dtype=np.float32)

    def __call__(self, frames: np.ndarray) -> np.ndarray:
        frames = frames.astype(np.float32).reshape(-1, FRAME_SAMPLES)
        # Each frame is preceded by the end of the frame before it
        contexts = np.concatenate([self._context[None, :], frames[:-1, -CONTEXT_SAMPLES:]], axis=0)
        batch = np.concatenate([contexts, frames], axis=1)
        output, self._h, self._c = self.session.run(None, {"input": batch, "h": self._h, "c": self._c})
        self._context = frames[-1, -CONTEXT_SAMPLES:].copy()
        return np.asarray(output).reshape(-1)


class LiveSegmenter:
    def __init__(
        self,
        input_sample_rate: int,
        pause_ms: int = 600,
        max_sentence_seconds: float = 12.0,
        draft_interval_seconds: float = 1.5,
        padding_ms: int = 300,
        min_speech_ms: int = 200,
        threshold: float = 0.5,
        speech_probability: Optional[SpeechProbabilityFn] = None,
        forced_cut_search_seconds: Optional[float] = None,
    ):
        self.input_sample_rate = input_sample_rate
        self.pause_frames = max(1, round(pause_ms / 1000 / FRAME_SECONDS))
        self.max_sentence_samples = int(max_sentence_seconds * SAMPLE_RATE)
        self.draft_interval_samples = int(draft_interval_seconds * SAMPLE_RATE)
        self.padding_samples = int(padding_ms / 1000 * SAMPLE_RATE)
        self.min_speech_frames = max(1, round(min_speech_ms / 1000 / FRAME_SECONDS))
        self.threshold = threshold
        self.neg_threshold = max(threshold - 0.15, 0.01)
        # Where to look for a pause when a sentence runs too long: the second
        # half, so a breath between two sentences said in one go is found
        if forced_cut_search_seconds is None:
            forced_cut_search_seconds = max_sentence_seconds / 2
        self.forced_cut_search_samples = int(forced_cut_search_seconds * SAMPLE_RATE)
        self._speech_probability = speech_probability

        # 16 kHz audio kept for the sentence in progress, plus padding before
        # it. _buffer_start is the stream position of _buffer[0], in samples.
        self._buffer = np.zeros(0, dtype=np.float32)
        self._buffer_start = 0
        # Resampled audio not yet making up a whole frame
        self._remainder = np.zeros(0, dtype=np.float32)
        self._processed = 0  # stream position up to which frames are analysed

        self._segment_id = 0
        self._in_sentence = False
        self._sentence_start = 0
        self._last_speech_end = 0
        self._speech_run = 0
        self._silence_run = 0
        self._last_draft_length = 0
        # Whether each frame of the current sentence was speech, used to find
        # a pause to cut at when a sentence runs too long
        self._sentence_frame_is_speech: List[bool] = []

    @property
    def speech_probability(self) -> SpeechProbabilityFn:
        if self._speech_probability is None:
            self._speech_probability = SileroSpeechProbability()
        return self._speech_probability

    @property
    def in_sentence(self) -> bool:
        return self._in_sentence

    @property
    def buffered_seconds(self) -> float:
        return self._buffer.size / SAMPLE_RATE

    def feed(self, samples: np.ndarray) -> List[SegmentEvent]:
        """Add audio at the input sample rate, return the sentences found"""
        audio = resample(np.asarray(samples, dtype=np.float32).ravel(), self.input_sample_rate)
        self._buffer = np.concatenate([self._buffer, audio])
        pending = np.concatenate([self._remainder, audio])

        n_frames = pending.size // FRAME_SAMPLES
        self._remainder = pending[n_frames * FRAME_SAMPLES:]
        if n_frames == 0:
            return []

        frames = pending[: n_frames * FRAME_SAMPLES].reshape(n_frames, FRAME_SAMPLES)
        probabilities = self.speech_probability(frames)

        events: List[SegmentEvent] = []
        for probability in probabilities:
            frame_start = self._processed
            self._processed += FRAME_SAMPLES
            event = self._process_frame(float(probability), frame_start)
            if event is not None:
                events.append(event)

        draft = self._maybe_draft()
        if draft is not None:
            events.append(draft)

        self._trim_buffer()
        return events

    def flush(self) -> List[SegmentEvent]:
        """End the sentence in progress, e.g. when recording stops"""
        if not self._in_sentence:
            return []
        return [self._finish_sentence(min(self._processed, self._last_speech_end + self.padding_samples))]

    def _process_frame(self, probability: float, frame_start: int) -> Optional[SegmentEvent]:
        frame_end = frame_start + FRAME_SAMPLES

        if not self._in_sentence:
            if probability >= self.threshold:
                self._speech_run += 1
                if self._speech_run >= self.min_speech_frames:
                    speech_start = frame_end - self._speech_run * FRAME_SAMPLES
                    self._start_sentence(max(self._buffer_start, speech_start - self.padding_samples))
                    self._sentence_frame_is_speech = [True] * self._speech_run
                    self._last_speech_end = frame_end
            else:
                self._speech_run = 0
            return None

        is_speech = probability >= self.neg_threshold if self._silence_run == 0 else probability >= self.threshold
        self._sentence_frame_is_speech.append(is_speech)
        if is_speech:
            self._last_speech_end = frame_end
            self._silence_run = 0
        else:
            self._silence_run += 1

        if self._silence_run >= self.pause_frames:
            return self._finish_sentence(min(frame_end, self._last_speech_end + self.padding_samples))

        if frame_end - self._sentence_start >= self.max_sentence_samples:
            return self._cut_long_sentence(frame_end)

        return None

    def _start_sentence(self, start: int):
        self._in_sentence = True
        self._sentence_start = start
        self._silence_run = 0
        self._last_draft_length = 0

    def _finish_sentence(self, end: int) -> SegmentEvent:
        event = self._event(SegmentEvent.FINAL, self._sentence_start, end)
        self._segment_id += 1
        self._in_sentence = False
        self._speech_run = 0
        self._silence_run = 0
        self._sentence_frame_is_speech = []
        return event

    def _cut_long_sentence(self, frame_end: int) -> SegmentEvent:
        cut = self._find_cut_point(frame_end)
        event = self._event(SegmentEvent.FINAL, self._sentence_start, cut)
        logging.debug("Sentence longer than the maximum, cut at %.2f s", cut / SAMPLE_RATE)

        # The speaker is still talking, so the rest starts the next sentence
        frames_kept = (frame_end - cut) // FRAME_SAMPLES
        self._sentence_frame_is_speech = self._sentence_frame_is_speech[-frames_kept:] if frames_kept else []
        self._segment_id += 1
        self._start_sentence(cut)
        return event

    def _find_cut_point(self, frame_end: int) -> int:
        """The middle of the longest pause in the last seconds, else the quietest frame"""
        flags = self._sentence_frame_is_speech
        n_search = min(len(flags), self.forced_cut_search_samples // FRAME_SAMPLES)
        first_frame_start = frame_end - len(flags) * FRAME_SAMPLES
        search_from = len(flags) - n_search

        best_start, best_length = -1, 0
        run_start, run_length = -1, 0
        for i in range(search_from, len(flags)):
            if not flags[i]:
                if run_length == 0:
                    run_start = i
                run_length += 1
                if run_length > best_length:
                    best_start, best_length = run_start, run_length
            else:
                run_length = 0

        if best_length > 0:
            middle_frame = best_start + best_length / 2
            return int(first_frame_start + middle_frame * FRAME_SAMPLES)

        search_start = frame_end - n_search * FRAME_SAMPLES
        region = self._slice(search_start, frame_end)
        if region.size < FRAME_SAMPLES:
            return frame_end
        n = region.size // FRAME_SAMPLES
        energies = np.sqrt(np.mean(region[: n * FRAME_SAMPLES].reshape(n, FRAME_SAMPLES) ** 2, axis=1))
        quietest = int(np.argmin(energies))
        return search_start + quietest * FRAME_SAMPLES + FRAME_SAMPLES // 2

    def _maybe_draft(self) -> Optional[SegmentEvent]:
        if not self._in_sentence:
            return None
        spoken = self._last_speech_end - self._sentence_start
        if spoken - self._last_draft_length < self.draft_interval_samples:
            return None
        self._last_draft_length = spoken
        return self._event(SegmentEvent.DRAFT, self._sentence_start, self._processed)

    def _event(self, kind: str, start: int, end: int) -> SegmentEvent:
        return SegmentEvent(
            kind=kind,
            segment_id=self._segment_id,
            audio=self._slice(start, end).copy(),
            end_time=end / SAMPLE_RATE,
        )

    def _slice(self, start: int, end: int) -> np.ndarray:
        return self._buffer[max(0, start - self._buffer_start): max(0, end - self._buffer_start)]

    def _trim_buffer(self):
        if self._in_sentence:
            keep_from = self._sentence_start
        else:
            # Keep a little audio before a possible start of speech
            keep_from = self._processed - self._speech_run * FRAME_SAMPLES - self.padding_samples
        drop = max(0, keep_from - self._buffer_start)
        if drop:
            self._buffer = self._buffer[drop:]
            self._buffer_start += drop
