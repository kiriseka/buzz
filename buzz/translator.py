import itertools
import logging
import queue
import re
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, List, Optional, Tuple

from PyQt6.QtCore import QObject, pyqtSignal

from buzz.settings.settings import Settings
from buzz.store.keyring_store import get_password
from buzz.transcriber.transcriber import TranscriptionOptions
from buzz.translation_settings import (
    LIVE_SUBTITLES_PROMPT,
    is_default_prompt,
    migrate_prompt,
    translation_connection,
)
from buzz.widgets.transcriber.advanced_settings_dialog import AdvancedSettingsDialog


BATCH_SIZE = 10
# Local LLMs can be slow, give them plenty of time to respond
TRANSLATION_TIMEOUT_SECONDS = 600.0
# Live subtitles: earlier sentence pairs sent along as context
CONTEXT_PAIRS = 6
LIVE_TEMPERATURE = 0.2
LIVE_TIMEOUT_SECONDS = 60.0

_THINKING = re.compile(r"<think>.*?</think>", re.DOTALL)
_draft_sequence = itertools.count()


@dataclass
class LiveItem:
    """A sentence from live subtitles, translated with the sentences before it"""

    segment_id: int
    text: str
    is_draft: bool
    sequence: int = field(default_factory=lambda: next(_draft_sequence))


def clean_response(text: Optional[str]) -> str:
    """Remove reasoning some local models print before the answer"""
    if not text:
        return ""
    text = _THINKING.sub("", text)
    return text.strip().strip('"').strip()


class Translator(QObject):
    translation = pyqtSignal(str, int)
    # Live subtitles: segment id, translation, whether it is a draft
    segment_translation = pyqtSignal(int, str, bool)
    finished = pyqtSignal()

    def __init__(
        self,
        transcription_options: TranscriptionOptions,
        advanced_settings_dialog: AdvancedSettingsDialog,
        parent: Optional[QObject] = None,
    ) -> None:
        super().__init__(parent)

        logging.debug(f"Translator init: {transcription_options}")

        self.transcription_options = transcription_options
        self.advanced_settings_dialog = advanced_settings_dialog
        self.advanced_settings_dialog.transcription_options_changed.connect(
            self.on_transcription_options_changed
        )

        self.queue = queue.Queue()

        self.openai_base_url, self.openai_api_key = translation_connection(Settings(), get_password)
        self._openai_client = None

        # Live subtitles state. Written from the GUI thread when enqueuing and
        # read from the translation thread; single assignments are atomic.
        self._context: Deque[Tuple[str, str]] = deque(maxlen=CONTEXT_PAIRS)
        self._newest_draft_sequence = -1
        self._finals_enqueued = set()
        self._finals_waiting = 0

    @property
    def openai_client(self):
        # Created on the first translation, as importing openai takes about
        # half a second and every transcription viewer creates a Translator
        if self._openai_client is None:
            from openai import OpenAI

            self._openai_client = OpenAI(
                api_key=self.openai_api_key,
                base_url=self.openai_base_url,
                max_retries=0
            )
        return self._openai_client

    @property
    def llm_prompt(self) -> str:
        return migrate_prompt(self.transcription_options.llm_prompt)

    def _translate_single(self, transcript: str, transcript_id: int) -> Tuple[str, int]:
        """Translate a single transcript via the API. Returns (translation, transcript_id)."""
        try:
            completion = self.openai_client.chat.completions.create(
                model=self.transcription_options.llm_model,
                messages=[
                    {"role": "system", "content": self.llm_prompt},
                    {"role": "user", "content": transcript}
                ],
                timeout=TRANSLATION_TIMEOUT_SECONDS,
            )
        except Exception as e:
            completion = None
            logging.error(f"Translation error! Server response: {e}")

        if completion and completion.choices and completion.choices[0].message:
            logging.debug(f"Received translation response: {completion}")
            return clean_response(completion.choices[0].message.content), transcript_id
        else:
            logging.error(f"Translation error! Server response: {completion}")
            # Translation error
            return "", transcript_id

    def _translate_batch(self, items: List[Tuple[str, int]]) -> List[Tuple[str, int]]:
        """Translate multiple transcripts in a single API call.
        Returns list of (translation, transcript_id) in the same order as input."""
        numbered_parts = []
        for i, (transcript, _) in enumerate(items, 1):
            numbered_parts.append(f"[{i}] {transcript}")
        combined = "\n".join(numbered_parts)

        batch_prompt = (
            f"{self.llm_prompt}\n\n"
            f"You will receive {len(items)} numbered texts. "
            f"Process each one separately according to the instruction above "
            f"and return them in the exact same numbered format, e.g.:\n"
            f"[1] processed text\n[2] processed text"
        )

        try:
            completion = self.openai_client.chat.completions.create(
                model=self.transcription_options.llm_model,
                messages=[
                    {"role": "system", "content": batch_prompt},
                    {"role": "user", "content": combined}
                ],
                timeout=TRANSLATION_TIMEOUT_SECONDS,
            )
        except Exception as e:
            completion = None
            logging.error(f"Batch translation error! Server response: {e}")

        if not (completion and completion.choices and completion.choices[0].message):
            logging.error(f"Batch translation error! Server response: {completion}")
            # Translation error
            return [("", tid) for _, tid in items]

        response_text = clean_response(completion.choices[0].message.content)
        logging.debug(f"Received batch translation response: {response_text}")

        translations = self._parse_batch_response(response_text, len(items))

        results = []
        for i, (_, transcript_id) in enumerate(items):
            if i < len(translations):
                results.append((translations[i], transcript_id))
            else:
                # Translation error
                results.append(("", transcript_id))
        return results

    @staticmethod
    def _parse_batch_response(response: str, expected_count: int) -> List[str]:
        """Parse a numbered batch response like '[1] text\\n[2] text' into a list of strings."""
        # Split on [N] markers — re.split with a group returns: [before, group1, after1, group2, after2, ...]
        parts = re.split(r'\[(\d+)\]\s*', response)

        translations = {}
        for i in range(1, len(parts) - 1, 2):
            num = int(parts[i])
            text = parts[i + 1].strip()
            translations[num] = text

        return [
            translations.get(i, "")
            for i in range(1, expected_count + 1)
        ]

    # ------------------------------------------------------ live subtitles

    def live_messages(self, text: str) -> List[dict]:
        """Chat messages translating text with the meeting notes and earlier sentences"""
        prompt = self.transcription_options.llm_prompt
        system = LIVE_SUBTITLES_PROMPT if is_default_prompt(prompt) else prompt

        meeting_context = self.transcription_options.meeting_context.strip()
        if meeting_context:
            system += "\n\nMeeting notes (topic, names, terms and their spellings):\n" + meeting_context

        # Qwen3 thinks before answering unless told not to, which only adds delay
        if "qwen3" in (self.transcription_options.llm_model or "").lower():
            system += "\n/no_think"

        messages = [{"role": "system", "content": system}]
        for source, translation in list(self._context):
            messages.append({"role": "user", "content": source})
            messages.append({"role": "assistant", "content": translation})
        messages.append({"role": "user", "content": text})
        return messages

    def _translate_live(self, item: LiveItem) -> str:
        try:
            completion = self.openai_client.chat.completions.create(
                model=self.transcription_options.llm_model,
                messages=self.live_messages(item.text),
                temperature=LIVE_TEMPERATURE,
                timeout=LIVE_TIMEOUT_SECONDS,
            )
        except Exception as e:
            logging.error(f"Live translation error: {e}")
            return ""

        if completion and completion.choices and completion.choices[0].message:
            return clean_response(completion.choices[0].message.content)
        logging.error(f"Live translation error! Server response: {completion}")
        return ""

    def is_stale(self, item: LiveItem) -> bool:
        """Whether a draft no longer needs translating"""
        return item.is_draft and (
            item.sequence < self._newest_draft_sequence
            or item.segment_id in self._finals_enqueued
            or self._finals_waiting > 0
        )

    def _process_live(self, item: LiveItem):
        if not item.is_draft:
            self._finals_waiting = max(0, self._finals_waiting - 1)
        elif self.is_stale(item):
            return

        translation = self._translate_live(item)

        if item.is_draft:
            # The final may have arrived while the draft was being translated
            if translation and item.segment_id not in self._finals_enqueued:
                self.segment_translation.emit(item.segment_id, translation, True)
            return

        if translation:
            self._context.append((item.text, translation))
        self.segment_translation.emit(item.segment_id, translation, False)

    def enqueue_segment(self, segment_id: int, text: str, is_draft: bool):
        item = LiveItem(segment_id=segment_id, text=text, is_draft=is_draft)
        if is_draft:
            self._newest_draft_sequence = item.sequence
        else:
            self._finals_enqueued.add(segment_id)
            self._finals_waiting += 1
        self.queue.put(item)

    def reset_context(self):
        self._context.clear()

    # ------------------------------------------------------------- queue

    def start(self):
        logging.debug("Starting translation queue")

        while True:
            item = self.queue.get()  # Block until item available

            # Check for sentinel value (None means stop)
            if item is None:
                logging.debug("Translation queue received stop signal")
                break

            if isinstance(item, LiveItem):
                self._process_live(item)
                continue

            # Collect a batch: start with the first item, then drain more
            batch = [item]
            stop_after_batch = False
            deferred_live: List[LiveItem] = []
            while len(batch) < BATCH_SIZE:
                try:
                    next_item = self.queue.get_nowait()
                    if next_item is None:
                        stop_after_batch = True
                        break
                    if isinstance(next_item, LiveItem):
                        deferred_live.append(next_item)
                        continue
                    batch.append(next_item)
                except queue.Empty:
                    break

            if len(batch) == 1:
                transcript, transcript_id = batch[0]
                translation, tid = self._translate_single(transcript, transcript_id)
                self.translation.emit(translation, tid)
            else:
                logging.debug(f"Translating batch of {len(batch)} in single request")
                results = self._translate_batch(batch)
                for translation, tid in results:
                    self.translation.emit(translation, tid)

            for live_item in deferred_live:
                self._process_live(live_item)

            if stop_after_batch:
                logging.debug("Translation queue received stop signal")
                break

        logging.debug("Translation queue stopped")
        self.finished.emit()

    def on_transcription_options_changed(
        self, transcription_options: TranscriptionOptions
    ):
        self.transcription_options = transcription_options

    def enqueue(self, transcript: str, transcript_id: Optional[int] = None):
        self.queue.put((transcript, transcript_id))

    def stop(self):
        # Send sentinel value to unblock and stop the worker thread
        self.queue.put(None)
