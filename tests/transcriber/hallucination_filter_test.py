import pytest

from buzz.transcriber import hallucination_filter
from buzz.transcriber.hallucination_filter import clean, collapse_repetitions, compression_ratio


class TestClean:
    @pytest.mark.parametrize(
        "text",
        [
            "시청해 주셔서 감사합니다.",
            "시청해주셔서 감사합니다!",
            "구독과 좋아요 부탁드립니다",
            "MBC 뉴스 홍길동입니다.",
            "자막 제공: 배달의민족",
            "Thank you for watching!",
            "Thanks for watching.",
            "Please subscribe.",
            "Subtitles by the Amara.org community",
            "...",
            "♪ ♪",
            "",
        ],
    )
    def test_drops_known_hallucinations(self, text):
        assert clean(text) == ""

    @pytest.mark.parametrize(
        "text",
        [
            "그럼 다음 주 화요일까지 배포 일정을 확정하겠습니다.",
            "민수 씨, 카프카 설정은 어떻게 됐어요?",
            "I think we should talk about the contract together.",
            "오늘 뉴스 요약입니다.",
            "자막 기능을 켜 주세요.",
        ],
    )
    def test_keeps_real_speech(self, text):
        assert clean(text) == text

    def test_short_acknowledgement_dropped_by_default(self):
        # On its own it is the most common output on silence
        assert clean("감사합니다.") == ""
        assert clean("Thank you.") == ""

    def test_short_acknowledgement_kept_when_speech_is_known(self):
        assert clean("감사합니다.", allow_short_acknowledgements=True) == "감사합니다."
        assert clean("네.", allow_short_acknowledgements=True) == "네."

    def test_short_acknowledgement_kept_within_longer_text(self):
        assert clean("네. 그렇게 진행하죠.") == "네. 그렇게 진행하죠."

    def test_drops_appended_closing_line(self):
        assert clean("회의는 여기까지 하겠습니다. 시청해 주셔서 감사합니다.") == "회의는 여기까지 하겠습니다."

    def test_collapses_runaway_repetition(self):
        result = clean("그래서 그래서 그래서 그래서 그래서 그래서 결론은 이겁니다")
        assert result == "그래서 그래서 그래서 결론은 이겁니다"

    def test_drops_highly_repetitive_text(self):
        text = "네 알겠습니다 " * 20
        assert compression_ratio(text) > hallucination_filter.MAX_COMPRESSION_RATIO
        # Collapsing leaves the phrase three times, which is short enough to keep
        assert clean(text) == "네 알겠습니다 네 알겠습니다 네 알겠습니다"


class TestCollapseRepetitions:
    def test_multi_word_phrase(self):
        text = "a b a b a b a b a b c"
        assert collapse_repetitions(text) == "a b a b a b c"

    def test_short_text_unchanged(self):
        assert collapse_repetitions("네 네 네") == "네 네 네"
