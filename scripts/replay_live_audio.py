"""Play a recording through the live transcription pipeline, in real time.

Shows what live subtitles would look like for that audio, and how long
each sentence takes to appear, so settings and models can be compared on
the same meeting. Uses its own temporary settings, never the app's.

    uv run --no-sync python scripts/replay_live_audio.py meeting.wav --mode live \
        --task transcribe --language ko --manifest meeting.json

With --translate, sentences are translated with AI as in the app. The
server and key come from BUZZ_TRANSLATION_API_BASE_URL and
BUZZ_TRANSLATION_API_KEY, the model from --llm-model.

A manifest is a JSON list of {"start", "end", "text"} per spoken sentence.
With it, latency after each sentence ends is reported, and the character
error rate when the output is in the spoken language.
"""
import argparse
import json
import os
import re
import sys
import tempfile
import threading
import time
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# Korean and other text in a Windows console, whose default encoding can't
# print it. An exception in a Qt slot would abort the whole run.
for stream in (sys.stdout, sys.stderr):
    try:
        stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

from PyQt6.QtCore import QSettings, QThread, QTimer  # noqa: E402
from PyQt6.QtWidgets import QApplication  # noqa: E402

# Keep the app's own settings out of it
QSettings.setDefaultFormat(QSettings.Format.IniFormat)
QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, tempfile.mkdtemp())

from buzz.model_loader import ModelType, TranscriptionModel, WhisperModelSize  # noqa: E402
from buzz.settings.recording_transcriber_mode import RecordingTranscriberMode  # noqa: E402
from buzz.settings.settings import Settings  # noqa: E402
from buzz.transcriber.live_segmenter import resample  # noqa: E402
from buzz.transcriber.recording_transcriber import RecordingTranscriber  # noqa: E402
from buzz.transcriber.transcriber import Task, TranscriptionOptions  # noqa: E402

MODES = {
    "live": RecordingTranscriberMode.LIVE_SUBTITLES,
    "append-below": RecordingTranscriberMode.APPEND_BELOW,
    "append-and-correct": RecordingTranscriberMode.APPEND_AND_CORRECT,
}
BLOCK_SECONDS = 0.1
TAIL_SECONDS = 10.0


def load_wav(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as wf:
        rate, channels, width = wf.getframerate(), wf.getnchannels(), wf.getsampwidth()
        data = wf.readframes(wf.getnframes())
    if width != 2:
        raise SystemExit("Only 16-bit PCM WAV files are supported")
    audio = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768
    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)
    return audio, rate


class FileInputStream:
    """Plays audio into the recorder's callback at the speed it was recorded"""

    def __init__(self, audio: np.ndarray, callback, speed: float):
        self.audio = audio
        self.callback = callback
        self.speed = speed
        self.position = 0.0  # seconds played
        self.done = threading.Event()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        block = int(BLOCK_SECONDS * 16000)
        silence = np.zeros(block, dtype=np.float32)
        started = time.monotonic()
        i = 0
        while not self._stop.is_set():
            chunk = self.audio[i:i + block]
            if chunk.size == 0:
                chunk = silence  # keep the stream going so the last sentence ends
                self.done.set()
            self.callback(chunk.reshape(-1, 1), chunk.size, None, None)
            i += block
            self.position = i / 16000
            # Sleep until this block's real time
            delay = started + self.position / self.speed - time.monotonic()
            if delay > 0:
                time.sleep(delay)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *args):
        self._stop.set()
        self._thread.join(timeout=2)


class FileSoundDevice:
    def __init__(self, audio: np.ndarray, speed: float):
        self.audio = audio
        self.speed = speed
        self.stream = None

    def InputStream(self, callback, **kwargs):
        self.stream = FileInputStream(self.audio, callback, self.speed)
        return self.stream


def normalize_for_cer(text: str) -> str:
    return re.sub(r"[\W_]+", "", text.lower())


def character_error_rate(reference: str, hypothesis: str) -> float:
    ref, hyp = normalize_for_cer(reference), normalize_for_cer(hypothesis)
    if not ref:
        return 0.0
    previous = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        current = [i]
        for j, h in enumerate(hyp, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (r != h)))
        previous = current
    return previous[-1] / len(ref)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("audio", type=Path)
    parser.add_argument("--mode", choices=MODES, default="live")
    parser.add_argument("--task", choices=["transcribe", "translate"], default="transcribe")
    parser.add_argument("--language", default="ko")
    parser.add_argument("--model", default="large-v3", help="whisper.cpp model size, e.g. large-v3, large-v3-turbo")
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--meeting-context", default="")
    parser.add_argument("--pause-ms", type=int, default=600)
    parser.add_argument("--no-drafts", action="store_true")
    parser.add_argument("--translate", action="store_true", help="translate with AI, as in the app")
    parser.add_argument("--llm-model", default="gpt-4.1-mini")
    parser.add_argument("--speed", type=float, default=1.0, help="playback speed, 1 is real time")
    parser.add_argument("--json", type=Path, help="write the timeline to this file")
    parser.add_argument("--verbose", action="store_true", help="show debug logs, such as each request's time")
    args = parser.parse_args()

    if args.verbose:
        import logging

        logging.basicConfig(level=logging.DEBUG, format="%(relativeCreated)8.0f ms %(message)s", force=True)

    audio, rate = load_wav(args.audio)
    audio = resample(audio, rate)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8")) if args.manifest else []

    Settings().set_value(Settings.Key.RECORDING_TRANSCRIBER_MODE, list(RecordingTranscriberMode).index(MODES[args.mode]))

    app = QApplication(sys.argv)
    size = next(s for s in WhisperModelSize if s.value == args.model)
    model = TranscriptionModel(model_type=ModelType.WHISPER_CPP, whisper_model_size=size)
    model_path = model.get_local_model_path()
    if not model_path:
        raise SystemExit(f"Model {args.model} is not downloaded; download it in Buzz first")

    options = TranscriptionOptions(
        language=args.language,
        task=Task(args.task),
        model=model,
        enable_llm_translation=args.translate,
        llm_model=args.llm_model,
        meeting_context=args.meeting_context,
        sentence_pause_ms=args.pause_ms,
        show_drafts=not args.no_drafts,
    )

    device = FileSoundDevice(audio, args.speed)
    transcriber = RecordingTranscriber(
        transcription_options=options,
        input_device_index=None,
        sample_rate=16000,
        model_path=model_path,
        sounddevice=device,
    )

    events = []

    def now() -> float:
        return round(device.stream.position, 2) if device.stream else 0.0

    def record(kind, segment_id, text, **extra):
        event = {"t": now(), "kind": kind, "id": segment_id, "text": text, **extra}
        events.append(event)
        label = f"{kind} #{segment_id}" if segment_id is not None else kind
        print(f"[{event['t']:6.2f}s] {label:<14} {text}", flush=True)

    transcriber.segment_draft.connect(lambda i, t: record("draft", i, t))
    transcriber.segment_final.connect(lambda i, t: record("final", i, t))
    transcriber.transcription.connect(lambda t: t.strip() and record("text", None, t.strip()))
    transcriber.status.connect(lambda t: print(f"         status: {t}", flush=True))
    transcriber.error.connect(lambda t: print(f"         ERROR: {t}", flush=True))

    thread = QThread()
    transcriber.moveToThread(thread)
    thread.started.connect(transcriber.start)

    translator = None
    if args.translate:
        from buzz.translator import Translator
        from buzz.widgets.transcriber.advanced_settings_dialog import AdvancedSettingsDialog

        dialog = AdvancedSettingsDialog(options)
        translator = Translator(options, dialog)
        translation_thread = QThread()
        translator.moveToThread(translation_thread)
        translation_thread.started.connect(translator.start)
        translator.segment_translation.connect(
            lambda i, t, draft: record("en-draft" if draft else "en", i, t)
        )
        transcriber.segment_draft.connect(lambda i, t: translator.enqueue_segment(i, t, True))
        transcriber.segment_final.connect(lambda i, t: t and translator.enqueue_segment(i, t, False))
        translation_thread.start()

    deadline = {"t": None}

    def check_done():
        stream = device.stream
        if stream is None or not stream.done.is_set():
            return
        if deadline["t"] is None:
            deadline["t"] = time.monotonic() + TAIL_SECONDS / args.speed
        if time.monotonic() >= deadline["t"]:
            transcriber.stop_recording()
            if translator is not None:
                translator.stop()
            thread.quit()
            app.quit()

    timer = QTimer()
    timer.timeout.connect(check_done)
    timer.start(200)

    thread.start()
    app.exec()
    thread.wait(10_000)

    summarize(events, manifest, args)
    if args.json:
        args.json.write_text(json.dumps(events, ensure_ascii=False, indent=1), encoding="utf-8")


def summarize(events, manifest, args):
    print("\n=== Summary ===")
    finals = [e for e in events if e["kind"] in ("final", "text") and e["text"]]
    print(f"Lines: {len(finals)}  (spoken sentences: {len(manifest) or '?'})")

    if manifest:
        ends = [s["end"] for s in manifest]

        def latency(t):
            done = [end for end in ends if end <= t]
            return t - done[-1] if done else None

        final_latencies = [latency(e["t"]) for e in finals]
        final_latencies = [x for x in final_latencies if x is not None]
        if final_latencies:
            print(f"Text after sentence end: avg {np.mean(final_latencies):.1f} s, max {np.max(final_latencies):.1f} s")
        english = [e for e in events if e["kind"] == "en"]
        if english:
            en_latencies = [x for x in (latency(e["t"]) for e in english) if x is not None]
            print(f"English after sentence end: avg {np.mean(en_latencies):.1f} s, max {np.max(en_latencies):.1f} s")

        drafts = [e for e in events if e["kind"] == "draft"]
        if drafts:
            starts = [s["start"] for s in manifest]
            first_draft = {}
            for e in drafts:
                first_draft.setdefault(e["id"], e["t"])
            waits = []
            for t in first_draft.values():
                begun = [s for s in starts if s <= t]
                if begun:
                    waits.append(t - begun[-1])
            print(f"First draft after sentence start: avg {np.mean(waits):.1f} s")

        if args.task == "transcribe":
            reference = " ".join(s["text"] for s in manifest)
            hypothesis = " ".join(e["text"] for e in finals)
            print(f"Character error rate: {character_error_rate(reference, hypothesis) * 100:.1f}%")

        # Text shown while nobody was speaking: likely hallucinated
        spoken = [(s["start"] - 0.2, s["end"] + 15) for s in manifest]
        invented = [e for e in finals if not any(a <= e["t"] <= b for a, b in spoken)]
        print(f"Lines outside speech: {len(invented)}")


if __name__ == "__main__":
    main()
