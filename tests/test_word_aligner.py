"""
Tests for Stage 3b: Word Aligner (qvp/transcribe/word_aligner.py)

Tests DTW alignment of Whisper words to canonical Quran words,
timestamp transfer, gap interpolation, and edge cases.
No audio files or Whisper model needed — uses synthetic word dicts.
"""

import pytest

from qvp.quran.text_utils import normalize_arabic
from qvp.transcribe.word_aligner import (
    AlignedWord,
    _build_cost_matrix,
    _fallback_even_distribution,
    _interpolate_gaps,
    _word_similarity,
    align_ayah_words,
    align_words,
)


# ─── Helpers ──────────────────────────────────────────────────────


def make_whisper_word(text: str, start: float, end: float, prob: float = 0.9) -> dict:
    """Create a Whisper word dict."""
    return {"word": text, "start": start, "end": end, "probability": prob}


def make_whisper_words(texts: list[str], start_s: float = 0.0, duration_s: float = 0.5) -> list[dict]:
    """Create evenly spaced Whisper word dicts."""
    words = []
    cursor = start_s
    for text in texts:
        words.append(make_whisper_word(text, cursor, cursor + duration_s))
        cursor += duration_s
    return words


# ─── Normalization tests ─────────────────────────────────────────


class TestNormalizeArabic:
    def test_strips_diacritics(self):
        assert normalize_arabic("بِسْمِ") == "بسم"

    def test_normalizes_alef(self):
        assert normalize_arabic("إأآٱ") == "اااا"

    def test_normalizes_taa_marbuta(self):
        assert normalize_arabic("الرحمة") == "الرحمه"

    def test_empty(self):
        assert normalize_arabic("") == ""


# ─── Word similarity tests ──────────────────────────────────────


class TestWordSimilarity:
    def test_identical(self):
        assert _word_similarity("بسم", "بسم") == 1.0

    def test_with_diacritics(self):
        """Word with and without diacritics should be very similar."""
        score = _word_similarity("بسم", "بِسْمِ")
        assert score > 0.8

    def test_different_words(self):
        score = _word_similarity("بسم", "كتاب")
        assert score < 0.5

    def test_empty(self):
        assert _word_similarity("", "بسم") == 0.0
        assert _word_similarity("بسم", "") == 0.0


# ─── Cost matrix tests ──────────────────────────────────────────


class TestBuildCostMatrix:
    def test_shape(self):
        whisper = ["بسم", "الله"]
        canonical = ["بسم", "الله", "الرحمن"]
        matrix = _build_cost_matrix(whisper, canonical)
        assert len(matrix) == 2  # whisper words
        assert len(matrix[0]) == 3  # canonical words

    def test_low_cost_for_match(self):
        """Matching words should have low cost."""
        whisper = ["بسم"]
        canonical = ["بسم"]
        matrix = _build_cost_matrix(whisper, canonical)
        assert matrix[0][0] < 0.1  # near zero cost for identical

    def test_high_cost_for_mismatch(self):
        """Non-matching words should have higher cost."""
        whisper = ["بسم"]
        canonical = ["كتاب"]
        matrix = _build_cost_matrix(whisper, canonical)
        assert matrix[0][0] > 0.5


# ─── AlignedWord dataclass tests ────────────────────────────────


class TestAlignedWord:
    def test_to_dict(self):
        aw = AlignedWord(
            text="بِسْمِ",
            start_ms=0,
            end_ms=420,
            confidence=0.95,
            whisper_indices=[0],
        )
        d = aw.to_dict()
        assert d["text"] == "بِسْمِ"
        assert d["start_ms"] == 0
        assert d["end_ms"] == 420
        assert d["confidence"] == 0.95
        assert d["whisper_indices"] == [0]

    def test_to_dict_rounds_confidence(self):
        aw = AlignedWord(text="test", start_ms=0, end_ms=100, confidence=0.87654)
        assert aw.to_dict()["confidence"] == 0.877

    def test_defaults(self):
        aw = AlignedWord(text="test", start_ms=0, end_ms=100, confidence=0.5)
        assert aw.whisper_indices == []


# ─── align_words() tests ────────────────────────────────────────


class TestAlignWords:
    def test_basic_alignment(self):
        """Identical Whisper and canonical words should align 1:1."""
        whisper = make_whisper_words(["بسم", "الله", "الرحمن", "الرحيم"])
        canonical = ["بِسْمِ", "ٱللَّهِ", "ٱلرَّحْمَـٰنِ", "ٱلرَّحِيمِ"]

        aligned = align_words(whisper, canonical)

        assert len(aligned) == 4
        # Each canonical word should have timestamps
        for aw in aligned:
            assert aw.start_ms >= 0
            assert aw.end_ms > aw.start_ms
            assert aw.confidence > 0

    def test_preserves_canonical_text(self):
        """Aligned words should have canonical text (with diacritics), not Whisper text."""
        whisper = make_whisper_words(["بسم", "الله"])
        canonical = ["بِسْمِ", "ٱللَّهِ"]

        aligned = align_words(whisper, canonical)

        assert aligned[0].text == "بِسْمِ"
        assert aligned[1].text == "ٱللَّهِ"

    def test_timestamps_from_whisper(self):
        """Timestamps should come from the Whisper words."""
        whisper = [
            make_whisper_word("بسم", 1.0, 1.5),
            make_whisper_word("الله", 1.5, 2.0),
        ]
        canonical = ["بِسْمِ", "ٱللَّهِ"]

        aligned = align_words(whisper, canonical)

        assert aligned[0].start_ms == 1000
        assert aligned[0].end_ms == 1500
        assert aligned[1].start_ms == 1500
        assert aligned[1].end_ms == 2000

    def test_more_whisper_than_canonical(self):
        """More Whisper words than canonical (e.g., repeated words)."""
        whisper = make_whisper_words(["بسم", "بسم", "الله", "الرحمن"])
        canonical = ["بِسْمِ", "ٱللَّهِ", "ٱلرَّحْمَـٰنِ"]

        aligned = align_words(whisper, canonical)
        assert len(aligned) == 3  # one per canonical word

    def test_more_canonical_than_whisper(self):
        """Fewer Whisper words than canonical (e.g., missed words)."""
        whisper = make_whisper_words(["بسم", "الرحيم"])
        canonical = ["بِسْمِ", "ٱللَّهِ", "ٱلرَّحْمَـٰنِ", "ٱلرَّحِيمِ"]

        aligned = align_words(whisper, canonical)
        assert len(aligned) == 4  # still one per canonical word

    def test_empty_whisper(self):
        aligned = align_words([], ["بِسْمِ", "ٱللَّهِ"])
        assert aligned == []

    def test_empty_canonical(self):
        whisper = make_whisper_words(["بسم"])
        aligned = align_words(whisper, [])
        assert aligned == []

    def test_both_empty(self):
        assert align_words([], []) == []

    def test_single_word(self):
        whisper = [make_whisper_word("بسم", 0.0, 0.5)]
        canonical = ["بِسْمِ"]

        aligned = align_words(whisper, canonical)
        assert len(aligned) == 1
        assert aligned[0].text == "بِسْمِ"
        assert aligned[0].start_ms == 0
        assert aligned[0].end_ms == 500

    def test_aligned_words_are_sequential(self):
        """Aligned words should have non-decreasing timestamps."""
        whisper = make_whisper_words(
            ["بسم", "الله", "الرحمن", "الرحيم"],
            start_s=10.0,
            duration_s=0.5,
        )
        canonical = ["بِسْمِ", "ٱللَّهِ", "ٱلرَّحْمَـٰنِ", "ٱلرَّحِيمِ"]

        aligned = align_words(whisper, canonical)

        for i in range(1, len(aligned)):
            assert aligned[i].start_ms >= aligned[i - 1].start_ms


# ─── Fallback distribution tests ────────────────────────────────


class TestFallbackEvenDistribution:
    def test_distributes_evenly(self):
        whisper = [
            make_whisper_word("x", 0.0, 0.5),
            make_whisper_word("y", 0.5, 1.0),
        ]
        canonical = ["a", "b", "c", "d"]

        aligned = _fallback_even_distribution(whisper, canonical)
        assert len(aligned) == 4

        # Check timestamps span the full range
        assert aligned[0].start_ms == 0
        assert aligned[-1].end_ms == 1000

    def test_empty_whisper(self):
        aligned = _fallback_even_distribution([], ["a", "b"])
        assert len(aligned) == 2
        assert all(a.confidence == 0.0 for a in aligned)


# ─── Gap interpolation tests ────────────────────────────────────


class TestInterpolateGaps:
    def test_no_gaps(self):
        """Words with all valid timestamps should be unchanged."""
        aligned = [
            AlignedWord(text="a", start_ms=0, end_ms=500, confidence=0.9, whisper_indices=[0]),
            AlignedWord(text="b", start_ms=500, end_ms=1000, confidence=0.9, whisper_indices=[1]),
        ]
        _interpolate_gaps(aligned)
        assert aligned[0].start_ms == 0
        assert aligned[1].start_ms == 500

    def test_gap_between_valid(self):
        """A gap between two valid words should be interpolated."""
        aligned = [
            AlignedWord(text="a", start_ms=0, end_ms=500, confidence=0.9, whisper_indices=[0]),
            AlignedWord(text="b", start_ms=0, end_ms=0, confidence=0.0, whisper_indices=[]),
            AlignedWord(text="c", start_ms=1000, end_ms=1500, confidence=0.9, whisper_indices=[2]),
        ]
        _interpolate_gaps(aligned)
        # The middle word should get interpolated timestamps
        assert aligned[1].start_ms > 0
        assert aligned[1].end_ms <= 1000

    def test_empty_list(self):
        """Empty list should not crash."""
        _interpolate_gaps([])

    def test_all_unmapped(self):
        """All unmapped words should remain as-is (no valid anchors)."""
        aligned = [
            AlignedWord(text="a", start_ms=0, end_ms=0, confidence=0.0),
            AlignedWord(text="b", start_ms=0, end_ms=0, confidence=0.0),
        ]
        _interpolate_gaps(aligned)
        # No valid anchors, so nothing changes


# ─── align_ayah_words() convenience wrapper ─────────────────────


class TestAlignAyahWords:
    def test_returns_dicts(self):
        boundary = {
            "surah": 1,
            "ayah": 1,
            "start_ms": 0,
            "end_ms": 2000,
            "words": make_whisper_words(["بسم", "الله"], start_s=0.0),
        }
        canonical = ["بِسْمِ", "ٱللَّهِ"]

        result = align_ayah_words(boundary, canonical)

        assert isinstance(result, list)
        assert len(result) == 2
        for r in result:
            assert isinstance(r, dict)
            assert "text" in r
            assert "start_ms" in r
            assert "end_ms" in r
            assert "confidence" in r

    def test_empty_words(self):
        boundary = {"words": []}
        result = align_ayah_words(boundary, ["بِسْمِ"])
        assert result == []

    def test_no_words_key(self):
        boundary = {}
        result = align_ayah_words(boundary, ["بِسْمِ"])
        assert result == []
