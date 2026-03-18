"""
Tests for Stage 3c: Mistake Tracker (qvp/transcribe/mistake_tracker.py)

Tests the forward-only visual cursor, mistake detection (repeats, skips),
and the visual timeline builder.
No audio files or Whisper model needed — uses synthetic word dicts.
"""

import pytest

from qvp.transcribe.mistake_tracker import (
    Mistake,
    MistakeResilientTracker,
    TrackingResult,
    WordEvent,
    build_visual_timeline,
    track_ayah,
)


# ─── Helpers ──────────────────────────────────────────────────────


def make_whisper_word(text: str, start: float, end: float, prob: float = 0.9) -> dict:
    return {"word": text, "start": start, "end": end, "probability": prob}


def make_whisper_words(texts: list[str], start_s: float = 0.0, duration_s: float = 0.5) -> list[dict]:
    words = []
    cursor = start_s
    for text in texts:
        words.append(make_whisper_word(text, cursor, cursor + duration_s))
        cursor += duration_s
    return words


# Canonical words for Al-Ikhlas (112)
IKHLAS_CANONICAL = ["قُلْ", "هُوَ", "ٱللَّهُ", "أَحَدٌ"]

# Canonical words for Fatiha ayah 1
FATIHA_1_CANONICAL = ["بِسْمِ", "ٱللَّهِ", "ٱلرَّحْمَـٰنِ", "ٱلرَّحِيمِ"]


# ─── WordEvent tests ─────────────────────────────────────────────


class TestWordEvent:
    def test_to_dict(self):
        we = WordEvent(text="بِسْمِ", start_ms=0, end_ms=500, status="clean")
        d = we.to_dict()
        assert d == {"text": "بِسْمِ", "start_ms": 0, "end_ms": 500, "status": "clean"}

    def test_to_dict_with_visual_held(self):
        we = WordEvent(text="بِسْمِ", start_ms=0, end_ms=500, status="repeat_detected", visual_held=True)
        d = we.to_dict()
        assert d["visual_held"] is True

    def test_to_dict_without_visual_held(self):
        we = WordEvent(text="بِسْمِ", start_ms=0, end_ms=500, status="clean", visual_held=False)
        d = we.to_dict()
        assert "visual_held" not in d


# ─── Mistake tests ──────────────────────────────────────────────


class TestMistake:
    def test_to_dict(self):
        m = Mistake(type="repeat", word="بِسْمِ", at_ms=2000, duration_ms=400)
        d = m.to_dict()
        assert d == {"type": "repeat", "word": "بِسْمِ", "at_ms": 2000, "duration_ms": 400}


# ─── TrackingResult tests ───────────────────────────────────────


class TestTrackingResult:
    def test_to_dict(self):
        result = TrackingResult(
            surah=112,
            ayah=1,
            word_timeline=[
                WordEvent(text="قُلْ", start_ms=0, end_ms=500, status="clean"),
            ],
            mistakes=[],
        )
        d = result.to_dict()
        assert d["ayah"] == "112:1"
        assert len(d["words_timeline"]) == 1
        assert d["mistakes"] == []

    def test_defaults(self):
        result = TrackingResult(surah=1, ayah=1)
        d = result.to_dict()
        assert d["words_timeline"] == []
        assert d["mistakes"] == []


# ─── MistakeResilientTracker tests ──────────────────────────────


class TestMistakeResilientTracker:
    def test_clean_forward_progression(self):
        """All words recited cleanly in order → no mistakes."""
        canonical = IKHLAS_CANONICAL
        tracker = MistakeResilientTracker(canonical)

        whisper = make_whisper_words(["قل", "هو", "الله", "احد"])
        for w in whisper:
            tracker.process_whisper_word(w)

        result = tracker.get_result(112, 1)
        assert len(result.mistakes) == 0
        assert len(result.word_timeline) == 4
        assert all(e.status == "clean" for e in result.word_timeline)

    def test_repeat_detected(self):
        """Reciter repeats a word → mistake logged, visual held."""
        canonical = IKHLAS_CANONICAL
        tracker = MistakeResilientTracker(canonical)

        # Reciter says: "قل هو هو الله احد" (repeated هو)
        whisper = make_whisper_words(["قل", "هو", "هو", "الله", "احد"])
        for w in whisper:
            tracker.process_whisper_word(w)

        result = tracker.get_result(112, 1)

        # Should have at least one repeat mistake
        repeat_mistakes = [m for m in result.mistakes if m.type == "repeat"]
        assert len(repeat_mistakes) >= 1

        # The repeat event should have visual_held=True
        repeat_events = [e for e in result.word_timeline if e.status == "repeat_detected"]
        assert len(repeat_events) >= 1
        assert repeat_events[0].visual_held is True

    def test_visual_never_goes_backward(self):
        """Visual position should only advance forward."""
        canonical = FATIHA_1_CANONICAL
        tracker = MistakeResilientTracker(canonical)

        # Reciter stumbles: "بسم الله بسم الله الرحمن الرحيم"
        whisper = make_whisper_words(["بسم", "الله", "بسم", "الله", "الرحمن", "الرحيم"])
        for w in whisper:
            tracker.process_whisper_word(w)

        # Check visual positions only went forward
        forward_events = [e for e in tracker.timeline if not e.visual_held]
        for i in range(1, len(forward_events)):
            # Each forward event should have a later or equal timestamp
            assert forward_events[i].start_ms >= forward_events[i - 1].start_ms

    def test_skip_detected(self):
        """Reciter skips a word → skip mistake logged."""
        canonical = IKHLAS_CANONICAL  # ["قُلْ", "هُوَ", "ٱللَّهُ", "أَحَدٌ"]
        tracker = MistakeResilientTracker(canonical)

        # Reciter says: "قل الله احد" (skipped هو)
        whisper = make_whisper_words(["قل", "الله", "احد"])
        for w in whisper:
            tracker.process_whisper_word(w)

        result = tracker.get_result(112, 1)

        # Should detect the skip (هو was skipped)
        skip_mistakes = [m for m in result.mistakes if m.type == "skip"]
        assert len(skip_mistakes) >= 1

    def test_empty_whisper_words(self):
        """No Whisper words → empty timeline, no mistakes."""
        tracker = MistakeResilientTracker(IKHLAS_CANONICAL)
        result = tracker.get_result(112, 1)
        assert result.word_timeline == []
        assert result.mistakes == []

    def test_empty_canonical(self):
        """No canonical words → process without crash."""
        tracker = MistakeResilientTracker([])
        whisper = make_whisper_words(["بسم", "الله"])
        for w in whisper:
            tracker.process_whisper_word(w)
        result = tracker.get_result(1, 1)
        assert result.word_timeline == []

    def test_unrecognizable_word_ignored(self):
        """Whisper word not matching any canonical word → ignored."""
        canonical = IKHLAS_CANONICAL
        tracker = MistakeResilientTracker(canonical)

        # "xyz" doesn't match any Arabic word
        whisper = [
            make_whisper_word("قل", 0.0, 0.5),
            make_whisper_word("xyz", 0.5, 1.0),  # garbage
            make_whisper_word("هو", 1.0, 1.5),
        ]
        for w in whisper:
            tracker.process_whisper_word(w)

        result = tracker.get_result(112, 1)
        # "xyz" should be ignored, the clean words should still track
        clean_events = [e for e in result.word_timeline if e.status == "clean"]
        assert len(clean_events) >= 2

    def test_empty_text_word_ignored(self):
        """Whisper word with empty text → ignored."""
        tracker = MistakeResilientTracker(IKHLAS_CANONICAL)
        tracker.process_whisper_word(make_whisper_word("", 0.0, 0.5))
        assert tracker.timeline == []


# ─── track_ayah() tests ─────────────────────────────────────────


class TestTrackAyah:
    def test_basic_tracking(self):
        canonical = IKHLAS_CANONICAL
        whisper = make_whisper_words(["قل", "هو", "الله", "احد"])

        result = track_ayah(112, 1, canonical, whisper)

        assert isinstance(result, TrackingResult)
        assert result.surah == 112
        assert result.ayah == 1
        assert len(result.word_timeline) == 4
        assert len(result.mistakes) == 0

    def test_with_repeat(self):
        canonical = IKHLAS_CANONICAL
        whisper = make_whisper_words(["قل", "هو", "هو", "الله", "احد"])

        result = track_ayah(112, 1, canonical, whisper)

        assert result.surah == 112
        assert len(result.mistakes) >= 1

    def test_to_dict(self):
        canonical = IKHLAS_CANONICAL
        whisper = make_whisper_words(["قل", "هو", "الله", "احد"])

        result = track_ayah(112, 1, canonical, whisper)
        d = result.to_dict()

        assert "ayah" in d
        assert "words_timeline" in d
        assert "mistakes" in d
        assert d["ayah"] == "112:1"


# ─── build_visual_timeline() tests ──────────────────────────────


class TestBuildVisualTimeline:
    def test_basic_timeline(self):
        aligned = [
            {"text": "قُلْ", "start_ms": 0, "end_ms": 500, "confidence": 0.9},
            {"text": "هُوَ", "start_ms": 500, "end_ms": 1000, "confidence": 0.9},
            {"text": "ٱللَّهُ", "start_ms": 1000, "end_ms": 1500, "confidence": 0.9},
            {"text": "أَحَدٌ", "start_ms": 1500, "end_ms": 2000, "confidence": 0.9},
        ]
        whisper = make_whisper_words(["قل", "هو", "الله", "احد"])

        result = build_visual_timeline(aligned, whisper, 112, 1)

        assert result["ayah"] == "112:1"
        assert len(result["words"]) == 4
        assert result["has_mistakes"] is False
        assert result["mistakes"] == []

    def test_timeline_with_mistakes(self):
        aligned = [
            {"text": "قُلْ", "start_ms": 0, "end_ms": 500, "confidence": 0.9},
            {"text": "هُوَ", "start_ms": 500, "end_ms": 1000, "confidence": 0.9},
            {"text": "ٱللَّهُ", "start_ms": 1000, "end_ms": 1500, "confidence": 0.9},
            {"text": "أَحَدٌ", "start_ms": 1500, "end_ms": 2000, "confidence": 0.9},
        ]
        # Reciter repeats "هو"
        whisper = make_whisper_words(["قل", "هو", "هو", "الله", "احد"])

        result = build_visual_timeline(aligned, whisper, 112, 1)

        assert result["has_mistakes"] is True
        assert len(result["mistakes"]) >= 1

    def test_timeline_preserves_timestamps(self):
        aligned = [
            {"text": "بِسْمِ", "start_ms": 1000, "end_ms": 1500, "confidence": 0.9},
            {"text": "ٱللَّهِ", "start_ms": 1500, "end_ms": 2000, "confidence": 0.9},
        ]
        whisper = make_whisper_words(["بسم", "الله"], start_s=1.0)

        result = build_visual_timeline(aligned, whisper, 1, 1)

        assert result["words"][0]["start_ms"] == 1000
        assert result["words"][0]["end_ms"] == 1500
        assert result["words"][1]["start_ms"] == 1500
        assert result["words"][1]["end_ms"] == 2000

    def test_timeline_word_structure(self):
        aligned = [
            {"text": "قُلْ", "start_ms": 0, "end_ms": 500, "confidence": 0.9},
        ]
        whisper = make_whisper_words(["قل"])

        result = build_visual_timeline(aligned, whisper, 112, 1)

        word = result["words"][0]
        assert "text" in word
        assert "start_ms" in word
        assert "end_ms" in word
        assert "status" in word

    def test_empty_aligned_words(self):
        result = build_visual_timeline([], [], 112, 1)
        assert result["words"] == []
        assert result["mistakes"] == []
        assert result["has_mistakes"] is False
