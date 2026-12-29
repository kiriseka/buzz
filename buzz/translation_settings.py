"""Connection settings, presets and prompts for AI translation"""
import os
from dataclasses import dataclass
from typing import Callable, Optional, Tuple

from buzz.locale import _
from buzz.settings.settings import Settings
from buzz.store.keyring_store import Key, get_password


@dataclass(frozen=True)
class TranslationService:
    key: str
    label: str
    base_url: str
    suggested_model: str
    needs_api_key: bool = True


OPENAI = TranslationService("openai", "OpenAI", "https://api.openai.com/v1", "gpt-4.1-mini")
OLLAMA = TranslationService(
    "ollama", "Ollama (local)", "http://localhost:11434/v1", "qwen3:4b", needs_api_key=False
)
CUSTOM = TranslationService("custom", _("Custom (OpenAI-compatible)"), "", "")

TRANSLATION_SERVICES = [OPENAI, OLLAMA, CUSTOM]


def service_by_key(key: str) -> TranslationService:
    return next((s for s in TRANSLATION_SERVICES if s.key == key), CUSTOM)


# The default shipped with Buzz, an example rather than a useful setting. It
# was saved as the real prompt for everyone who opened the dialog.
OLD_DEFAULT_PROMPT = (
    "Please translate each text sent to you from English to Spanish. Translation will be used "
    "in an automated system, please do not add any comments or notes, just the translation."
)

DEFAULT_PROMPT = (
    "Please translate each text sent to you into English. Translation will be used in an "
    "automated system, please do not add any comments or notes, just the translation."
)

LIVE_SUBTITLES_PROMPT = (
    "You are a professional interpreter giving live English subtitles for a work meeting. "
    "Each message is the next utterance from automatic speech recognition, usually Korean. "
    "Translate it into natural, fluent English as a native speaker would say it. "
    "Use the earlier messages to resolve pronouns, omitted subjects and topics. "
    "The recognition may contain errors: if a word is clearly misheard, translate what was "
    "most likely meant given the context and the meeting notes. "
    "Keep names, numbers and technical terms accurate; use the spellings from the meeting notes. "
    "If the utterance is unfinished, translate only what is there without completing it. "
    "Never add explanations, notes, quotes or the original text. Reply with the English "
    "translation only."
)


def migrate_prompt(prompt: str) -> str:
    """Replace the old example prompt, which translated into Spanish"""
    if not prompt or " ".join(prompt.split()) == " ".join(OLD_DEFAULT_PROMPT.split()):
        return DEFAULT_PROMPT
    return prompt


def is_default_prompt(prompt: str) -> bool:
    normalized = " ".join((prompt or "").split())
    return normalized in (
        "",
        " ".join(OLD_DEFAULT_PROMPT.split()),
        " ".join(DEFAULT_PROMPT.split()),
    )


def translation_base_url(settings: Optional[Settings] = None) -> str:
    settings = settings or Settings()
    return (
        os.getenv("BUZZ_TRANSLATION_API_BASE_URL")
        # Earlier name, with a typo, kept working
        or os.getenv("BUZZ_TRANSLATION_API_BASE_URl")
        or settings.value(key=Settings.Key.TRANSLATION_BASE_URL, default_value="")
        or settings.value(key=Settings.Key.CUSTOM_OPENAI_BASE_URL, default_value="")
        or ""
    )


def translation_api_key(password_getter: Callable[[Key], Optional[str]] = get_password) -> str:
    return (
        os.getenv("BUZZ_TRANSLATION_API_KEY")
        or password_getter(Key.TRANSLATION_API_KEY)
        or password_getter(Key.OPENAI_API_KEY)
        or ""
    )


def translation_connection(
    settings: Optional[Settings] = None,
    password_getter: Callable[[Key], Optional[str]] = get_password,
) -> Tuple[Optional[str], str]:
    """Base URL (None for the OpenAI default) and API key for translation requests"""
    base_url = translation_base_url(settings)
    # Local servers such as Ollama ignore the key, but the client needs one
    api_key = translation_api_key(password_getter) or "not-set"
    return (base_url or None), api_key
