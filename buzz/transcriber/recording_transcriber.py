import datetime
import logging
import platform
import os
import sys
import socket
import wave
import time
import tempfile
import threading
import subprocess
from collections import deque
from typing import Optional
from platformdirs import user_cache_dir

# Preload CUDA libraries before importing torch
from buzz import cuda_setup  # noqa: F401

# torch, whisper, faster_whisper, transformers and openai are imported where they
# are used: importing them all takes seconds, and opening the live recording window
# would otherwise freeze the UI while only the selected backend needs its library.
import numpy as np
from buzz.transcriber.cuda_device import cuda_works
import sounddevice
from sounddevice import PortAudioError

from buzz.audio_devices import registered_stream
from PyQt6.QtCore import QObject, pyqtSignal

from buzz import whisper_audio
from buzz.locale import _
from buzz.assets import APP_BASE_DIR
from buzz.model_loader import ModelType, map_language_to_mms
from buzz.settings.settings import Settings
from buzz.transcriber.transcriber import TranscriptionOptions, Task, DEFAULT_WHISPER_TEMPERATURE
from buzz.settings.recording_transcriber_mode import RecordingTranscriberMode
from buzz.transcriber import hallucination_filter
from buzz.transcriber.live_segmenter import LiveSegmenter, SegmentEvent, SAMPLE_RATE as LIVE_SAMPLE_RATE

# Live subtitles: audio waiting to be segmented before the oldest is skipped
LIVE_MAX_BACKLOG_SECONDS = 120
# Drafts are skipped while finished sentences wait, or when one transcription
# takes longer than this, so previews never delay the accurate text
LIVE_MAX_DRAFT_INFERENCE_SECONDS = 2.0
# Characters of the previous sentence and of the meeting context given to
# Whisper as its prompt. Whisper reads at most 224 prompt tokens.
LIVE_PROMPT_PREVIOUS_CHARS = 100
LIVE_PROMPT_CONTEXT_CHARS = 120
LIVE_BEAM_SIZE = 5
WHISPER_SERVER_START_TIMEOUT_SECONDS = 180
# A long sentence on a busy GPU can take a while, more so the first one
WHISPER_SERVER_REQUEST_TIMEOUT_SECONDS = 90.0


def build_live_prompt(meeting_context: str, initial_prompt: str, previous_sentence: str) -> str:
    """Prompt Whisper with the meeting's names and terms and the last sentence"""
    context = " ".join(part.strip() for part in (initial_prompt, meeting_context) if part and part.strip())
    context = " ".join(context.split())[:LIVE_PROMPT_CONTEXT_CHARS]
    previous = " ".join(previous_sentence.split())[-LIVE_PROMPT_PREVIOUS_CHARS:]
    return " ".join(part for part in (context, previous) if part)


class RecordingTranscriber(QObject):
    transcription = pyqtSignal(str)
    # Live subtitles mode: a preview of the sentence being spoken, then the
    # sentence once the speaker pauses, with the same segment id
    segment_draft = pyqtSignal(int, str)
    segment_final = pyqtSignal(int, str)
    # Progress and error messages, kept apart from the transcript so they are
    # not shown as speech or sent for translation
    status = pyqtSignal(str)
    finished = pyqtSignal()
    error = pyqtSignal(str)
    amplitude_changed = pyqtSignal(float)
    average_amplitude_changed = pyqtSignal(float)
    queue_size_changed = pyqtSignal(int)
    is_running = False
    SAMPLE_RATE = whisper_audio.SAMPLE_RATE

    def __init__(
        self,
        transcription_options: TranscriptionOptions,
        input_device_index: Optional[int],
        sample_rate: int,
        model_path: str,
        sounddevice: sounddevice,
        parent: Optional[QObject] = None,
    ) -> None:
        super().__init__(parent)
        self.settings = Settings()
        self.transcriber_mode = list(RecordingTranscriberMode)[
            self.settings.value(key=Settings.Key.RECORDING_TRANSCRIBER_MODE, default_value=0)]
        self.transcription_options = transcription_options
        self.current_stream = None
        self.input_device_index = input_device_index
        self.sample_rate = sample_rate if sample_rate is not None else whisper_audio.SAMPLE_RATE
        self.model_path = model_path
        self.n_batch_samples = int(5 * self.sample_rate)  # 5 seconds
        self.keep_sample_seconds = 0.15
        if self.transcriber_mode == RecordingTranscriberMode.APPEND_AND_CORRECT:
            self.n_batch_samples = int(transcription_options.transcription_step * self.sample_rate)
            self.keep_sample_seconds = 1.5
        # When more than 3 batches behind, skip the oldest audio to catch up
        self.max_queue_size = 3 * self.n_batch_samples
        self.is_live_subtitles = self.transcriber_mode == RecordingTranscriberMode.LIVE_SUBTITLES
        # Live subtitles keep every sentence: the segmenter takes the audio
        # off the queue as it arrives, so this only bounds a stalled loop
        if self.is_live_subtitles:
            self.max_queue_size = int(LIVE_MAX_BACKLOG_SECONDS * self.sample_rate)
        self._skipped_audio_logged = False
        # Seconds the last transcription took, to decide whether drafts fit in
        self.last_inference_seconds = 0.0
        self.queue = np.ndarray([], dtype=np.float32)
        self.mutex = threading.Lock()
        self.sounddevice = sounddevice
        self.openai_client = None
        self.whisper_api_model = self.settings.value(
            key=Settings.Key.OPENAI_API_MODEL, default_value="whisper-1"
        )
        self.process = None
        self._stderr_lines: list[bytes] = []
        self._server_listening = threading.Event()
        self.use_cuda = False
        self._whisper_server_port: int = 3003

    def start(self):
        self.is_running = True
        model = self._load_model()

        if model is None and self.openai_client is None:
            return

        keep_samples = int(self.keep_sample_seconds * self.sample_rate)
        initial_prompt = self.transcription_options.initial_prompt

        logging.debug(
            "Recording, transcription options = %s, model path = %s, sample rate = %s, device = %s",
            self.transcription_options,
            self.model_path,
            self.sample_rate,
            self.input_device_index,
        )

        try:
            stream = self.sounddevice.InputStream(
                samplerate=self.sample_rate,
                device=self.input_device_index,
                dtype="float32",
                channels=1,
                callback=self.stream_callback,
            )
            with stream, registered_stream(stream):
                if self.is_live_subtitles:
                    if not self._live_subtitles_loop(model):
                        return
                while self.is_running and not self.is_live_subtitles:
                    if self.queue.size >= self.n_batch_samples:
                        self.mutex.acquire()
                        cut = self.find_silence_cut_point(
                            self.queue[:self.n_batch_samples], self.sample_rate,
                        )
                        samples = self.queue[:cut]
                        if self.transcriber_mode == RecordingTranscriberMode.APPEND_AND_CORRECT:
                            # A step shorter than the kept overlap would otherwise
                            # slice from the end and lose the audio in between
                            self.queue = self.queue[max(0, cut - keep_samples):]
                        else:
                            self.queue = self.queue[cut:]
                        self.mutex.release()

                        amplitude = self.amplitude(samples)
                        self.average_amplitude_changed.emit(amplitude)
                        self.queue_size_changed.emit(self.queue.size)

                        logging.debug(
                            "Processing next frame, sample size = %s, queue size = %s, amplitude = %s",
                            samples.size,
                            self.queue.size,
                            amplitude,
                        )

                        if amplitude < self.transcription_options.silence_threshold:
                            time.sleep(0.5)
                            continue

                        time_started = datetime.datetime.now()
                        result = self._transcribe(samples, model, initial_prompt)
                        if result is None:
                            return
                        next_text: str = result.get("text", "")

                        initial_prompt = next_text

                        logging.debug(
                            "Received next result, length = %s, time taken = %s",
                            len(next_text),
                            datetime.datetime.now() - time_started,
                        )
                        self.transcription.emit(next_text)
                    else:
                        time.sleep(0.5)

        except PortAudioError as exc:
            self.error.emit(str(exc))
            logging.exception("PortAudio error during recording")
            return
        except Exception as exc:
            logging.exception("Unexpected error during recording")
            self.error.emit(str(exc))
            return

        self._cleanup_model(model)

    @property
    def effective_task(self) -> Task:
        # With AI translation, live subtitles translate the Korean (or other)
        # text with context, which beats Whisper's own translation
        if self.is_live_subtitles and self.transcription_options.enable_llm_translation:
            return Task.TRANSCRIBE
        return self.transcription_options.task

    def _live_subtitles_loop(self, model) -> bool:
        """Transcribe whole sentences found by voice activity detection.

        Returns False if transcription failed and recording has to stop.
        """
        options = self.transcription_options
        segmenter = LiveSegmenter(
            input_sample_rate=self.sample_rate,
            pause_ms=options.sentence_pause_ms,
        )
        finals: deque = deque()
        latest_draft: Optional[SegmentEvent] = None
        previous_sentence = ""

        while self.is_running:
            with self.mutex:
                samples = self.queue
                self.queue = np.zeros(0, dtype=np.float32)

            if samples.size:
                for event in segmenter.feed(samples):
                    if event.is_final:
                        finals.append(event)
                        if latest_draft is not None and latest_draft.segment_id == event.segment_id:
                            latest_draft = None
                    else:
                        latest_draft = event

                waiting_seconds = segmenter.buffered_seconds + sum(
                    e.audio.size for e in finals
                ) / LIVE_SAMPLE_RATE
                self.queue_size_changed.emit(int(waiting_seconds * self.sample_rate))
                self.average_amplitude_changed.emit(self.amplitude(samples))

            # Finished sentences first, in order: they are what gets translated
            if finals:
                event = finals.popleft()
                text = self._transcribe_live(event, model, previous_sentence)
                if text is None:
                    return False
                if text:
                    previous_sentence = text
                    self.segment_final.emit(event.segment_id, text)
                else:
                    # Let the display drop the draft of a sentence that was noise
                    self.segment_final.emit(event.segment_id, "")
                continue

            if (
                latest_draft is not None
                and options.show_drafts
                and self.last_inference_seconds <= LIVE_MAX_DRAFT_INFERENCE_SECONDS
            ):
                event, latest_draft = latest_draft, None
                text = self._transcribe_live(event, model, previous_sentence)
                if text is None:
                    return False
                if text:
                    self.segment_draft.emit(event.segment_id, text)
                continue

            time.sleep(0.05)

        return True

    def _transcribe_live(self, event: SegmentEvent, model, previous_sentence: str) -> Optional[str]:
        prompt = build_live_prompt(
            self.transcription_options.meeting_context,
            self.transcription_options.initial_prompt,
            previous_sentence,
        )
        started = time.monotonic()
        result = self._transcribe(event.audio, model, prompt, sample_rate=LIVE_SAMPLE_RATE)
        self.last_inference_seconds = time.monotonic() - started
        if result is None:
            return None

        text = result.get("text", "") or ""
        logging.debug(
            "Live %s %s took %.2f s: %s",
            event.kind, event.segment_id, self.last_inference_seconds, text,
        )
        # The audio is known to hold speech, so a lone "네" is real
        return hallucination_filter.clean(text, allow_short_acknowledgements=True)

    def _load_model(self):
        model_path = self.model_path

        if self.transcription_options.model.model_type == ModelType.WHISPER_CPP:
            self.start_local_whisper_server()
            if self.openai_client is None:
                if not self.is_running:
                    self.finished.emit()
                else:
                    self.error.emit(
                        _("Whisper server failed to start. Check logs for details."),
                    )
            return None

        if self.transcription_options.model.model_type == ModelType.OPEN_AI_WHISPER_API:
            from openai import OpenAI

            custom_openai_base_url = self.settings.value(
                key=Settings.Key.CUSTOM_OPENAI_BASE_URL, default_value="",
            )
            self.openai_client = OpenAI(
                api_key=self.transcription_options.openai_access_token,
                base_url=custom_openai_base_url if custom_openai_base_url else None,
                max_retries=0,
            )
            logging.debug(
                "Will use whisper API on %s, %s",
                custom_openai_base_url, self.whisper_api_model,
            )
            return None

        # Only the backends that run in this process need torch
        import torch

        force_cpu = os.getenv("BUZZ_FORCE_CPU", "false")
        use_cuda = cuda_works() and force_cpu == "false"
        self.use_cuda = use_cuda

        if torch.cuda.is_available():
            logging.debug(f"CUDA version detected: {torch.version.cuda}")

        if self.transcription_options.model.model_type == ModelType.WHISPER:
            import whisper

            device = "cuda" if use_cuda else "cpu"
            return whisper.load_model(model_path, device=device)

        if self.transcription_options.model.model_type == ModelType.FASTER_WHISPER:
            import faster_whisper

            model_root_dir = user_cache_dir("Buzz")
            model_root_dir = os.path.join(model_root_dir, "models")
            model_root_dir = os.getenv("BUZZ_MODEL_ROOT", model_root_dir)

            device = "auto"
            if not cuda_works():
                logging.debug("CUDA not available or not functional, using CPU")
                device = "cpu"
            elif torch.version.cuda < "12":
                logging.debug("Unsupported CUDA version (<12), using CPU")
                device = "cpu"

            if force_cpu != "false":
                device = "cpu"

            # Check if user wants reduced GPU memory usage (int8 quantization)
            reduce_gpu_memory = os.getenv("BUZZ_REDUCE_GPU_MEMORY", "false") != "false"
            compute_type = "default"
            if reduce_gpu_memory:
                compute_type = "int8" if device == "cpu" else "int8_float16"
                logging.debug(f"Using {compute_type} compute type for reduced memory usage")

            return faster_whisper.WhisperModel(
                model_size_or_path=model_path,
                download_root=model_root_dir,
                device=device,
                compute_type=compute_type,
                cpu_threads=(os.cpu_count() or 8) // 2,
            )

        from buzz.transformers_whisper import TransformersTranscriber

        return TransformersTranscriber(model_path)

    def _transcribe(self, samples, model, initial_prompt, sample_rate: Optional[int] = None):
        model_type = self.transcription_options.model.model_type

        if model_type == ModelType.WHISPER:
            return self._transcribe_whisper(samples, model, initial_prompt)

        if model_type == ModelType.FASTER_WHISPER:
            return self._transcribe_faster_whisper(samples, model, initial_prompt)

        if model_type == ModelType.HUGGING_FACE:
            return self._transcribe_hugging_face(samples, model)

        if self.openai_client is None:
            self.error.emit(_("A connection error occurred"))
            return None

        return self._transcribe_via_api(samples, initial_prompt, sample_rate)

    def _prompt(self, rolling_prompt: str) -> str:
        # Live subtitles build a prompt from the meeting context and the last
        # sentence. The other modes keep using the Initial Prompt setting.
        if self.is_live_subtitles:
            return rolling_prompt
        return self.transcription_options.initial_prompt

    def _transcribe_whisper(self, samples, model, initial_prompt):
        import whisper

        assert isinstance(model, whisper.Whisper)
        return model.transcribe(
            audio=samples,
            language=self.transcription_options.language,
            task=self.effective_task.value,
            initial_prompt=initial_prompt,
            temperature=DEFAULT_WHISPER_TEMPERATURE,
            no_speech_threshold=0.4,
            fp16=self.use_cuda,
        )

    def _transcribe_faster_whisper(self, samples, model, initial_prompt):
        import faster_whisper

        assert isinstance(model, faster_whisper.WhisperModel)
        segments, _ = model.transcribe(
            audio=samples,
            language=self.transcription_options.language
            if self.transcription_options.language != ""
            else None,
            task=self.effective_task.value,
            # Prevent crash on Windows
            # https://github.com/SYSTRAN/faster-whisper/issues/71#issuecomment-1526263764
            temperature=0 if platform.system() == "Windows" else DEFAULT_WHISPER_TEMPERATURE,
            initial_prompt=self._prompt(initial_prompt),
            word_timestamps=False,
            without_timestamps=True,
            no_speech_threshold=0.4,
        )
        return {"text": " ".join(segment.text for segment in segments)}

    def _transcribe_hugging_face(self, samples, model):
        from buzz.transformers_whisper import TransformersTranscriber

        assert isinstance(model, TransformersTranscriber)
        if model.is_mms_model:
            language = map_language_to_mms(
                self.transcription_options.language or "eng",
            )
            effective_task = Task.TRANSCRIBE.value
        else:
            language = (
                self.transcription_options.language
                if self.transcription_options.language is not None
                else "en"
            )
            effective_task = self.effective_task.value

        return model.transcribe(
            audio=samples,
            language=language,
            task=effective_task,
        )

    def _transcribe_via_api(self, samples, initial_prompt, sample_rate: Optional[int] = None):
        pcm_data = (samples * 32767).astype(np.int16).tobytes()

        temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".wav")
        temp_filename = temp_file.name

        with wave.open(temp_filename, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate or self.sample_rate)
            wf.writeframes(pcm_data)

        with open(temp_filename, "rb") as temp_file:
            options = {
                "model": self.whisper_api_model,
                "file": temp_file,
                "response_format": "json",
                "prompt": self._prompt(initial_prompt),
            }

            try:
                is_local_whisper_cpp_server = (
                    self.transcription_options.model.model_type == ModelType.WHISPER_CPP
                )

                use_transcriptions_endpoint = (
                    self.effective_task == Task.TRANSCRIBE
                    or is_local_whisper_cpp_server
                )

                transcript = (
                    self.openai_client.audio.transcriptions.create(
                        **options,
                        language=self.transcription_options.language,
                    )
                    if use_transcriptions_endpoint
                    else self.openai_client.audio.translations.create(**options)
                )

                if "segments" in transcript.model_extra:
                    result = {
                        "text": " ".join(
                            segment["text"]
                            for segment in transcript.model_extra["segments"]
                        ),
                    }
                else:
                    result = {"text": transcript.text}

            except Exception as e:
                # Reported as status, not text, so it is not shown as speech
                # or sent for translation
                if self.is_running:
                    logging.warning("Transcription request failed: %s", e)
                    self.status.emit(_("Transcription error:") + f" {e}")
                result = {"text": ""}

        os.unlink(temp_filename)
        return result

    def _cleanup_model(self, model):
        if model:
            del model
        # Nothing to free if no backend imported torch (whisper.cpp and the API)
        torch = sys.modules.get("torch")
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()

        self.finished.emit()

    @staticmethod
    def get_device_sample_rate(device_id: Optional[int]) -> int:
        """Returns the sample rate to be used for recording. It uses the default sample rate
        provided by Whisper if the microphone supports it, or else it uses the device's default
        sample rate.
        """
        sample_rate = whisper_audio.SAMPLE_RATE
        try:
            sounddevice.check_input_settings(device=device_id, samplerate=sample_rate)
            return sample_rate
        except PortAudioError:
            device_info = sounddevice.query_devices(device=device_id)
            if isinstance(device_info, dict):
                return int(device_info.get("default_samplerate", sample_rate))
            return sample_rate

    def stream_callback(self, in_data: np.ndarray, frame_count, time_info, status):
        # Enqueue the next block, keeping at most max_queue_size samples
        chunk: np.ndarray = in_data.ravel()

        amplitude = self.amplitude(chunk)
        self.amplitude_changed.emit(amplitude)

        with self.mutex:
            self.queue = np.append(self.queue, chunk)
            if self.queue.size > self.max_queue_size:
                # Transcription fell behind: skip the oldest audio, so the
                # subtitles catch up with what is being said now
                if not self._skipped_audio_logged:
                    logging.warning("Transcription is falling behind, skipping old audio")
                    self._skipped_audio_logged = True
                self.queue = self.queue[-self.max_queue_size:]

    @staticmethod
    def find_silence_cut_point(samples: np.ndarray, sample_rate: int,
                               search_seconds: float = 1.5,
                               window_seconds: float = 0.02,
                               silence_ratio: float = 0.5) -> int:
        """Return index of the last quiet point in the final search_seconds of samples.

        Scans backwards through short windows; returns the midpoint of the rightmost
        window whose RMS is below silence_ratio * mean_rms of the search region.
        Falls back to len(samples) if no quiet window is found.
        """
        window = int(window_seconds * sample_rate)
        search_start = max(0, len(samples) - int(search_seconds * sample_rate))
        region = samples[search_start:]
        n_windows = (len(region) - window) // window
        if n_windows < 1:
            return len(samples)

        energies = np.array([
            np.sqrt(np.mean(region[i * window:(i + 1) * window] ** 2))
            for i in range(n_windows)
        ])
        mean_energy = energies.mean()
        threshold = silence_ratio * mean_energy

        for i in range(n_windows - 1, -1, -1):
            if energies[i] < threshold:
                cut = search_start + i * window + window // 2
                return cut

        return len(samples)

    @staticmethod
    def amplitude(arr: np.ndarray):
        return float(np.sqrt(np.mean(arr**2)))

    def _drain_stderr(self):
        if self.process and self.process.stderr:
            for line in self.process.stderr:
                self._stderr_lines.append(line)
                if b"listening at" in line:
                    self._server_listening.set()

    def stop_recording(self):
        self.is_running = False
        if self.process and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                logging.warning("Whisper server process had to be killed after timeout")

    def start_local_whisper_server(self):
        # Reduce verbose HTTP client logging from OpenAI/httpx
        logging.getLogger("httpx").setLevel(logging.WARNING)
        logging.getLogger("httpcore").setLevel(logging.WARNING)
        logging.getLogger("openai").setLevel(logging.WARNING)

        self.status.emit(_("Starting Whisper.cpp..."))

        if platform.system() == "Darwin" and platform.machine() == "arm64":
            self.status.emit(_("First time use of a model may take up to several minutest to load."))

        self.process = None

        server_executable = "whisper-server.exe" if sys.platform == "win32" else "whisper-server"
        server_path = os.path.join(APP_BASE_DIR, "whisper_cpp", server_executable)

        # If running Mac and Windows installed version
        if not os.path.exists(server_path):
            server_path = os.path.join(APP_BASE_DIR, "buzz", "whisper_cpp", server_executable)

        # Pick a free port to avoid conflicts when multiple tests or instances run concurrently
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as _s:
            _s.bind(('127.0.0.1', 0))
            self._whisper_server_port = _s.getsockname()[1]

        cmd = [
            server_path,
            "--port", str(self._whisper_server_port),
            "--inference-path", "/audio/transcriptions",
            "--threads", str(os.getenv("BUZZ_WHISPERCPP_N_THREADS", (os.cpu_count() or 8) // 2)),
            "--model", self.model_path,
            "--no-timestamps",
            # Protections against hallucinated repetition. Seems to be problem on macOS
            # https://github.com/ggml-org/whisper.cpp/issues/1507
            "--max-context", "8",
            "--entropy-thold", "2.8",
            "--suppress-nst"
        ]

        if self.effective_task == Task.TRANSLATE:
            cmd.append("--translate")

        if self.is_live_subtitles:
            # Whole sentences arrive one at a time, so there is time for
            # beam search, which is more accurate than greedy decoding
            cmd.extend(["--beam-size", str(LIVE_BEAM_SIZE)])

        if os.getenv("BUZZ_FORCE_CPU", "false") != "false":
            cmd.append("--no-gpu")

        if self.transcription_options.language is not None:
            cmd.extend(["--language", self.transcription_options.language])
        else:
            cmd.extend(["--language", "auto"])

        logging.debug(f"Starting Whisper server with command: {' '.join(cmd)}")

        # Imported here, as whisper_cpp probes Vulkan devices on import
        from buzz.transcriber.whisper_cpp import WhisperCpp

        env = WhisperCpp._whisper_env()
        try:
            if sys.platform == "win32":
                self.process = subprocess.Popen(
                    cmd,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                    shell=False,
                    env=env,
                    creationflags=subprocess.CREATE_NO_WINDOW
                )
            else:
                self.process = subprocess.Popen(
                    cmd,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                    shell=False,
                    env=env,
                )
        except Exception as e:
            error_msg = f"Failed to start whisper-server subprocess: {str(e)}"
            logging.error(error_msg)
            return

        # Drain stderr in a background thread to prevent pipe buffer from filling
        # up and blocking the subprocess (especially on Windows with compiled exe).
        self._stderr_lines = []
        self._server_listening = threading.Event()
        stderr_thread = threading.Thread(target=self._drain_stderr, daemon=True)
        stderr_thread.start()

        # The server only accepts requests once the model is loaded, which
        # can take a while for large models, so wait until it answers
        self._wait_for_whisper_server([stderr_thread])

        if self.process is not None and self.process.poll() is None:
            self.status.emit(_("Starting transcription..."))
            logging.debug(f"Whisper server started successfully.")
            logging.debug(f"Model: {self.model_path}")
        else:
            stderr_thread.join(timeout=2)
            stderr_output = b"".join(self._stderr_lines).decode(errors="replace")
            logging.error(f"Whisper server failed to start. Error: {stderr_output}")

            self.status.emit(_("Whisper server failed to start. Check logs for details."))

            if "ErrorOutOfDeviceMemory" in stderr_output:
                message = _(
                    "Whisper server failed to start due to insufficient memory. "
                    "Please try again with a smaller model. "
                    "To force CPU mode use BUZZ_FORCE_CPU=TRUE environment variable."
                )
                logging.error(message)
                self.status.emit(message)

            return

        from openai import OpenAI

        self.openai_client = OpenAI(
            api_key="not-used",
            base_url=f"http://127.0.0.1:{self._whisper_server_port}",
            timeout=WHISPER_SERVER_REQUEST_TIMEOUT_SECONDS,
            max_retries=0
        )

        if self.is_live_subtitles:
            self._warm_up_whisper_server()

    def _warm_up_whisper_server(self):
        """Run one short request before recording.

        The first request on a GPU compiles its shaders, which took about
        15 s for large-v3 on an RTX 3070. Without this, the first sentence of
        the meeting would wait for it.
        """
        self.status.emit(_("Preparing the model..."))
        started = time.monotonic()
        try:
            self._transcribe_via_api(np.zeros(LIVE_SAMPLE_RATE, dtype=np.float32), "", LIVE_SAMPLE_RATE)
        except Exception as e:
            logging.warning("Whisper server warm-up failed: %s", e)
        logging.debug("Whisper server warm-up took %.1f s", time.monotonic() - started)
        self.status.emit(_("Listening..."))

    def _wait_for_whisper_server(
        self,
        output_threads: Optional[list] = None,
        timeout: float = WHISPER_SERVER_START_TIMEOUT_SECONDS,
    ):
        """Wait until the server has loaded the model and accepts connections.

        Its "listening" message goes to stdout, which a pipe buffers until
        exit, so the port is probed. On Windows a refused local connection
        waits for the connect timeout, hence the short one.
        """
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if not self.is_running or self.process.poll() is not None:
                return
            if self._server_listening.is_set():
                return
            try:
                with socket.create_connection(("127.0.0.1", self._whisper_server_port), timeout=0.3):
                    return
            except OSError:
                pass
            if output_threads and not any(thread.is_alive() for thread in output_threads):
                # A running server keeps its error output open: this one is
                # exiting, or is not a real process
                return
            time.sleep(0.2)
        logging.warning("Whisper server was not ready within %s s", timeout)

    def __del__(self):
        if self.process and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()