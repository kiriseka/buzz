"""Removes text Whisper is known to invent from silence, noise or music.

Whisper was trained on subtitled video, so on quiet or unclear audio it tends
to produce the closing lines of YouTube videos and broadcast credits, or to
repeat a phrase over and over. In a live meeting these appear as subtitles
nobody said, and they also pollute the context given to the next sentence.
"""
import re
import unicodedata
import zlib

# Whole-text matches, compared after normalize(). Korean and English, as the
# Korean model output and Whisper's English translation both produce them.
_HALLUCINATED_PHRASES = [
    # Korean
    "시청해 주셔서 감사합니다",
    "시청해주셔서 감사합니다",
    "시청 해주셔서 감사합니다",
    "시청해 주셔서 고맙습니다",
    "봐주셔서 감사합니다",
    "구독과 좋아요 부탁드립니다",
    "구독과 좋아요",
    "구독 좋아요 알림설정",
    "구독 좋아요 알림 설정 부탁드립니다",
    "좋아요와 구독 부탁드립니다",
    "다음 영상에서 만나요",
    "다음 시간에 만나요",
    "오늘도 시청해 주셔서 감사합니다",
    "감사합니다",
    "고맙습니다",
    "네",
    "음",
    "아",
    # English
    "thank you for watching",
    "thanks for watching",
    "thank you so much for watching",
    "thank you for watching and see you next time",
    "please subscribe",
    "please subscribe to the channel",
    "please like and subscribe",
    "don't forget to like and subscribe",
    "see you in the next video",
    "see you next time",
    "thank you",
    "thank you very much",
    "bye",
    "you",
]

# Phrases that are hallucinated however the rest of the text reads
_HALLUCINATED_PATTERNS = [
    # Broadcast sign-offs such as "MBC 뉴스 홍길동입니다"
    re.compile(r"^(mbc|kbs|sbs|jtbc|ytn|obs)\s*뉴스\s*\S*입니다$"),
    re.compile(r"자막\s*(제공|제작|by)"),
    re.compile(r"\bsubtitles?\s+(by|provided)"),
    re.compile(r"\bcaptions?\s+by\b"),
    re.compile(r"amara\.org"),
    re.compile(r"^(transcribed|translated)\s+by\b"),
]

# Short acknowledgements are real in a meeting, but alone they are also the
# most common output on silence. They are only dropped when that is all there is.
_SHORT_ONLY_PHRASES = {"감사합니다", "고맙습니다", "네", "음", "아", "thank you", "you", "bye"}

MAX_COMPRESSION_RATIO = 2.4
MIN_LENGTH_FOR_COMPRESSION_CHECK = 40
MAX_PHRASE_REPEATS = 3

_REAL_CHARS = re.compile(r"\w")
_PUNCTUATION_EDGES = re.compile(r"^[\W_]+|[\W_]+$")
_SPACES = re.compile(r"\s+")


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower().strip()
    text = _PUNCTUATION_EDGES.sub("", text)
    return _SPACES.sub(" ", text)


def _is_hallucinated_phrase(normalized: str, allow_short_acknowledgements: bool) -> bool:
    if normalized in _SHORT_ONLY_PHRASES:
        return not allow_short_acknowledgements
    if normalized in _NORMALIZED_PHRASES:
        return True
    return any(pattern.search(normalized) for pattern in _HALLUCINATED_PATTERNS)


_NORMALIZED_PHRASES = {normalize(phrase) for phrase in _HALLUCINATED_PHRASES} - _SHORT_ONLY_PHRASES


def collapse_repetitions(text: str, max_repeats: int = MAX_PHRASE_REPEATS) -> str:
    """Shorten a word or phrase repeated back to back to at most max_repeats times"""
    words = text.split()
    if len(words) <= max_repeats:
        return text

    for size in range(1, min(8, len(words) // (max_repeats + 1)) + 1):
        result = []
        i = 0
        changed = False
        while i < len(words):
            phrase = words[i:i + size]
            repeats = 1
            while words[i + repeats * size: i + (repeats + 1) * size] == phrase:
                repeats += 1
            if repeats > max_repeats and len(phrase) == size:
                result.extend(phrase * max_repeats)
                i += repeats * size
                changed = True
            else:
                result.append(words[i])
                i += 1
        if changed:
            words = result
    return " ".join(words)


def compression_ratio(text: str) -> float:
    data = text.encode("utf-8")
    if not data:
        return 0.0
    return len(data) / len(zlib.compress(data))


def clean(text: str, allow_short_acknowledgements: bool = False) -> str:
    """Return the text without hallucinations, or "" if nothing real is left.

    allow_short_acknowledgements keeps a lone "네" or "감사합니다", for
    audio known to contain speech, such as a sentence found by voice activity
    detection.
    """
    if not text:
        return ""
    text = text.strip()
    if not _REAL_CHARS.search(text):
        return ""

    text = collapse_repetitions(text)

    if len(text) >= MIN_LENGTH_FOR_COMPRESSION_CHECK and compression_ratio(text) > MAX_COMPRESSION_RATIO:
        return ""

    # Whisper often appends a closing line to real speech, so check sentence by sentence
    sentences = re.split(r"(?<=[.!?。！？])\s+", text)
    kept = [
        sentence for sentence in sentences
        if normalize(sentence)
        and not _is_hallucinated_phrase(normalize(sentence), allow_short_acknowledgements or len(sentences) > 1)
    ]
    return " ".join(kept).strip()
