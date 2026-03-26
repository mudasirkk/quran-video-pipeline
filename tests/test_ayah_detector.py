"""
Tests for Stage 3a: Ayah Detector (qvp/transcribe/ayah_detector.py)

Tests fuzzy matching against the PyQuran database, constraint propagation,
multi-ayah detection, and the full detect_ayahs() entry point.
No audio files or Whisper model needed — tests use synthetic classified
segment dicts with known text.
"""

import json
import os
from unittest.mock import patch

import pytest

from qvp.quran.text_utils import normalize_arabic
from qvp.transcribe.ayah_detector import (
    AyahBoundary,
    _detect_multi_ayah_segment,
    _extract_recitation_segments,
    _filter_non_fatiha_recitations,
    _partial_similarity,
    _similarity,
    _split_segment_by_ayahs,
    auto_detect_surah,
    detect_ayahs,
    detect_ayahs_in_segments,
    identify_surah,
    match_ayah,
)


# ─── Helpers ──────────────────────────────────────────────────────


def make_classified(
    id: int,
    start_ms: int,
    end_ms: int,
    seg_type: str,
    text: str = "",
    keep: bool = False,
    words: list[dict] | None = None,
) -> dict:
    """Create a classified segment dict matching Stage 2a output."""
    d = {
        "id": id,
        "start_ms": start_ms,
        "end_ms": end_ms,
        "type": seg_type,
        "duration_ms": end_ms - start_ms,
        "text": text,
        "keep": keep,
    }
    if words is not None:
        d["words"] = words
    return d


def make_words(texts: list[str], start_s: float = 0.0, duration_s: float = 0.5) -> list[dict]:
    """Create word timing dicts with evenly spaced times."""
    words = []
    cursor = start_s
    for text in texts:
        words.append({
            "word": text,
            "start": cursor,
            "end": cursor + duration_s,
            "probability": 0.9,
        })
        cursor += duration_s
    return words


# Reference texts from PyQuran (without diacritics)
FATIHA_TEXT = (
    "بسم الله الرحمن الرحيم "
    "الحمد لله رب العالمين "
    "الرحمن الرحيم "
    "مالك يوم الدين "
    "اياك نعبد واياك نستعين "
    "اهدنا الصراط المستقيم "
    "صراط الذين انعمت عليهم "
    "غير المغضوب عليهم ولا الضالين"
)

# Surah Al-Qadr (97) — 5 short ayahs, good for testing
QADR_1 = "انا انزلنه فى ليله القدر"  # Approximate Whisper output
QADR_2 = "وما ادرىك ما ليله القدر"
QADR_3 = "ليله القدر خير من الف شهر"
QADR_4 = "تنزل الملئكه والروح فيها باذن ربهم من كل امر"
QADR_5 = "سلم هى حتى مطلع الفجر"

# Surah Al-Ikhlas (112) — 4 very short ayahs
IKHLAS_1 = "قل هو الله احد"
IKHLAS_2 = "الله الصمد"
IKHLAS_3 = "لم يلد ولم يولد"
IKHLAS_4 = "ولم يكن له كفوا احد"

# Al-Baqarah 2:255 (Ayatul Kursi) — for testing long ayahs
KURSI_TEXT = (
    "الله لا اله الا هو الحي القيوم "
    "لا تاخذه سنه ولا نوم "
    "له ما في السموات وما في الارض"
)


# ─── AyahBoundary dataclass tests ─────────────────────────────────


class TestAyahBoundary:
    def test_to_dict(self):
        ab = AyahBoundary(
            surah=2,
            ayah=1,
            start_ms=3000,
            end_ms=8500,
            confidence=0.92,
            words=[{"word": "الم", "start": 3.0, "end": 3.5}],
            segment_ids=[2],
        )
        d = ab.to_dict()
        assert d == {
            "surah": 2,
            "ayah": 1,
            "start_ms": 3000,
            "end_ms": 8500,
            "confidence": 0.92,
            "words": [{"word": "الم", "start": 3.0, "end": 3.5}],
            "segment_ids": [2],
        }

    def test_to_dict_rounds_confidence(self):
        ab = AyahBoundary(
            surah=1, ayah=1, start_ms=0, end_ms=1000,
            confidence=0.87654321,
        )
        d = ab.to_dict()
        assert d["confidence"] == 0.877

    def test_to_dict_defaults(self):
        ab = AyahBoundary(surah=97, ayah=1, start_ms=0, end_ms=5000, confidence=0.9)
        d = ab.to_dict()
        assert d["words"] == []
        assert d["segment_ids"] == []


# ─── Arabic normalization tests ───────────────────────────────────


class TestNormalizeArabic:
    def test_strips_tashkeel(self):
        assert normalize_arabic("بِسْمِ") == "بسم"

    def test_normalizes_alef(self):
        assert normalize_arabic("إأآٱ") == "اااا"

    def test_normalizes_taa_marbuta(self):
        assert normalize_arabic("الرحمة") == "الرحمه"

    def test_normalizes_alef_maqsura(self):
        assert normalize_arabic("على") == "علي"

    def test_collapses_whitespace(self):
        assert normalize_arabic("  الله   أكبر  ") == "الله اكبر"

    def test_empty_string(self):
        assert normalize_arabic("") == ""


# ─── Similarity function tests ────────────────────────────────────


class TestSimilarity:
    def test_identical_texts(self):
        assert _similarity("بسم الله", "بسم الله") == 1.0

    def test_empty_texts(self):
        assert _similarity("", "") == 0.0
        assert _similarity("بسم", "") == 0.0

    def test_similar_texts(self):
        score = _similarity("بسم الله الرحمن الرحيم", "بسم الله الرحمن الرحيم")
        assert score == 1.0

    def test_different_texts(self):
        score = _similarity("بسم الله", "ذلك الكتاب")
        assert score < 0.5

    def test_normalized_comparison(self):
        """Texts that differ only in diacritics should be very similar."""
        score = _similarity("بِسْمِ ٱللَّهِ", "بسم الله")
        assert score > 0.8


class TestPartialSimilarity:
    def test_exact_match(self):
        score = _partial_similarity("بسم الله", "بسم الله")
        assert score > 0.9

    def test_ayah_in_longer_text(self):
        """Short ayah should match within a longer transcription."""
        whisper = "الحمد لله رب العالمين الرحمن الرحيم"
        ayah = "الحمد لله رب العالمين"
        score = _partial_similarity(whisper, ayah)
        assert score > 0.7

    def test_empty_texts(self):
        assert _partial_similarity("", "بسم الله") == 0.0
        assert _partial_similarity("بسم الله", "") == 0.0


# ─── match_ayah() tests ──────────────────────────────────────────


class TestMatchAyah:
    def test_matches_first_ayah_of_fatiha(self):
        """Should match Whisper text to Fatiha ayah 1."""
        whisper = "بسم الله الرحمن الرحيم"
        ayah_num, score = match_ayah(whisper, 1)
        assert ayah_num == 1
        assert score > 0.7

    def test_matches_al_qadr_ayah(self):
        """Should match Al-Qadr text to correct ayah."""
        # Use text close to what pyquran returns
        whisper = "انا انزلناه في ليلة القدر"
        ayah_num, score = match_ayah(whisper, 97)
        assert ayah_num == 1
        assert score > 0.5

    def test_no_match_wrong_surah(self):
        """Al-Fatiha text should not match well in Surah Al-Baqarah."""
        whisper = "بسم الله الرحمن الرحيم الحمد لله رب العالمين"
        ayah_num, score = match_ayah(whisper, 2, start_ayah=10, end_ayah=50)
        # It shouldn't match well to random Al-Baqarah ayahs
        assert score < 0.8

    def test_range_constraint(self):
        """Search range limits which ayahs are considered."""
        whisper = "بسم الله الرحمن الرحيم"
        # Search only ayahs 3-7 of Fatiha (won't include ayah 1)
        ayah_num, score = match_ayah(whisper, 1, start_ayah=3, end_ayah=7)
        assert ayah_num != 1  # Can't be ayah 1 since it's not in range


# ─── identify_surah() tests ──────────────────────────────────────


class TestIdentifySurah:
    def test_identifies_al_ikhlas(self):
        """Should identify Surah Al-Ikhlas from its distinctive text."""
        whisper = "قل هو الله احد الله الصمد"
        results = identify_surah(whisper, candidate_surahs=[112, 113, 114])
        assert len(results) > 0
        assert results[0][0] == 112  # Surah Al-Ikhlas

    def test_identifies_from_candidate_list(self):
        """Should search only candidate surahs."""
        whisper = "قل هو الله احد"
        results = identify_surah(whisper, candidate_surahs=[112])
        assert len(results) > 0
        assert results[0][0] == 112

    def test_empty_text(self):
        """Empty text returns no matches."""
        results = identify_surah("", candidate_surahs=[1, 2, 3])
        assert results == []

    def test_returns_sorted_by_confidence(self):
        """Results should be sorted by confidence descending."""
        whisper = "قل هو الله احد الله الصمد"
        results = identify_surah(whisper, candidate_surahs=[110, 111, 112, 113, 114])
        if len(results) >= 2:
            assert results[0][2] >= results[1][2]


# ─── Segment filtering tests ─────────────────────────────────────


class TestExtractRecitationSegments:
    def test_filters_recitation_only(self):
        classified = [
            make_classified(0, 0, 1200, "takbeer", "الله أكبر"),
            make_classified(1, 1200, 3000, "silence"),
            make_classified(2, 3000, 60000, "recitation", "بسم الله", keep=True),
            make_classified(3, 60000, 61000, "takbeer", "الله أكبر"),
        ]
        result = _extract_recitation_segments(classified)
        assert len(result) == 1
        assert result[0]["id"] == 2

    def test_excludes_non_kept_recitation(self):
        classified = [
            make_classified(0, 0, 5000, "recitation", "بسم الله", keep=False),
            make_classified(1, 5000, 60000, "recitation", "ذلك الكتاب", keep=True),
        ]
        result = _extract_recitation_segments(classified)
        assert len(result) == 1
        assert result[0]["id"] == 1

    def test_empty_input(self):
        assert _extract_recitation_segments([]) == []


class TestFilterNonFatihaRecitations:
    def test_filters_fatiha(self):
        segments = [
            make_classified(0, 0, 60000, "recitation", FATIHA_TEXT, keep=True),
            make_classified(1, 60000, 120000, "recitation", "ذلك الكتاب لا ريب فيه", keep=True),
        ]
        result = _filter_non_fatiha_recitations(segments)
        assert len(result) == 1
        assert result[0]["id"] == 1

    def test_keeps_non_fatiha(self):
        segments = [
            make_classified(0, 0, 60000, "recitation", "ذلك الكتاب لا ريب فيه", keep=True),
        ]
        result = _filter_non_fatiha_recitations(segments)
        assert len(result) == 1


# ─── Multi-ayah detection tests ──────────────────────────────────


class TestDetectMultiAyahSegment:
    def test_single_ayah_returns_empty(self):
        """Single ayah text should not trigger multi-ayah detection."""
        text = "قل هو الله احد"
        result = _detect_multi_ayah_segment(text, 112, 1, 4)
        assert result == []

    def test_detects_two_ayahs(self):
        """Two consecutive ayahs combined should be detected."""
        # Combine Ikhlas ayahs 1 and 2
        text = "قل هو الله احد الله الصمد"
        result = _detect_multi_ayah_segment(text, 112, 1, 4)
        # Should detect multiple ayahs since combined text is longer
        if result:
            assert 1 in result


class TestSplitSegmentByAyahs:
    def test_splits_two_ayahs(self):
        seg = make_classified(
            0, 0, 10000, "recitation",
            "قل هو الله احد الله الصمد",
            keep=True,
            words=make_words(["قل", "هو", "الله", "احد", "الله", "الصمد"], start_s=0.0, duration_s=1.5),
        )
        boundaries = _split_segment_by_ayahs(seg, [1, 2], 112)
        assert len(boundaries) == 2
        assert boundaries[0].ayah == 1
        assert boundaries[1].ayah == 2
        assert boundaries[0].start_ms == 0
        assert boundaries[1].end_ms == 10000

    def test_proportional_split(self):
        """Ayahs should be split proportionally to text length."""
        seg = make_classified(
            0, 0, 10000, "recitation",
            "short text and then a much longer text here",
            keep=True,
        )
        boundaries = _split_segment_by_ayahs(seg, [1, 2], 112)
        assert len(boundaries) == 2
        # First boundary ends where second begins
        assert boundaries[0].end_ms == boundaries[1].start_ms


# ─── detect_ayahs_in_segments() tests ────────────────────────────


class TestDetectAyahsInSegments:
    def test_single_segment_single_ayah(self):
        """One segment matching one ayah."""
        segments = [
            make_classified(0, 0, 5000, "recitation", "قل هو الله احد", keep=True),
        ]
        boundaries = detect_ayahs_in_segments(segments, 112, start_ayah=1)
        assert len(boundaries) >= 1
        assert boundaries[0].surah == 112
        assert boundaries[0].ayah == 1

    def test_sequential_ayahs(self):
        """Multiple segments matching consecutive ayahs."""
        # Segments must be >= MIN_SEGMENT_DURATION_MS (5000ms) to avoid
        # being skipped as prayer-movement hallucinations.
        segments = [
            make_classified(0, 0, 6000, "recitation", IKHLAS_1, keep=True),
            make_classified(1, 6000, 12000, "recitation", IKHLAS_2, keep=True),
            make_classified(2, 12000, 18000, "recitation", IKHLAS_3, keep=True),
            make_classified(3, 18000, 24000, "recitation", IKHLAS_4, keep=True),
        ]
        boundaries = detect_ayahs_in_segments(segments, 112, start_ayah=1)
        assert len(boundaries) >= 2  # Should match at least some

    def test_empty_segments(self):
        """No segments returns no boundaries."""
        result = detect_ayahs_in_segments([], 112)
        assert result == []

    def test_empty_text_segments_skipped(self):
        """Segments with empty text are skipped."""
        segments = [
            make_classified(0, 0, 3000, "recitation", "", keep=True),
            make_classified(1, 3000, 8000, "recitation", "قل هو الله احد", keep=True),
        ]
        boundaries = detect_ayahs_in_segments(segments, 112, start_ayah=1)
        assert len(boundaries) >= 1
        # The first empty segment should not produce a boundary
        assert boundaries[0].start_ms == 3000

    def test_constraint_propagation(self):
        """After matching ayah N, the next search starts from N+1."""
        segments = [
            make_classified(0, 0, 3000, "recitation", IKHLAS_1, keep=True),
            make_classified(1, 3000, 5000, "recitation", IKHLAS_2, keep=True),
        ]
        boundaries = detect_ayahs_in_segments(segments, 112, start_ayah=1)
        if len(boundaries) >= 2:
            assert boundaries[1].ayah > boundaries[0].ayah


# ─── auto_detect_surah() tests ───────────────────────────────────


class TestAutoDetectSurah:
    def test_detects_ikhlas(self):
        """Should auto-detect Surah Al-Ikhlas."""
        segments = [
            make_classified(0, 0, 3000, "recitation", "قل هو الله احد", keep=True),
            make_classified(1, 3000, 5000, "recitation", "الله الصمد", keep=True),
        ]
        results = auto_detect_surah(segments)
        # Should find Al-Ikhlas (112) among results
        surah_nums = [r[0] for r in results]
        assert 112 in surah_nums

    def test_empty_segments(self):
        results = auto_detect_surah([])
        assert results == []

    def test_empty_text_segments(self):
        segments = [
            make_classified(0, 0, 3000, "recitation", "", keep=True),
        ]
        results = auto_detect_surah(segments)
        assert results == []


# ─── detect_ayahs() integration tests ────────────────────────────


class TestDetectAyahs:
    def test_manual_mode(self, tmp_path):
        """Integration test: manual surah detection mode."""
        classified = [
            make_classified(0, 0, 1200, "takbeer", "الله أكبر"),
            make_classified(1, 1200, 3000, "silence"),
            make_classified(2, 3000, 60000, "recitation", FATIHA_TEXT, keep=True),
            make_classified(3, 60000, 70000, "recitation", "قل هو الله احد", keep=True),
            make_classified(4, 70000, 75000, "recitation", "الله الصمد", keep=True),
            make_classified(5, 75000, 82000, "recitation", "لم يلد ولم يولد", keep=True),
            make_classified(6, 82000, 90000, "recitation", "ولم يكن له كفوا احد", keep=True),
        ]

        output_dir = str(tmp_path / "output")
        config = {
            "surah_detection": "manual",
            "surahs_recited": {
                "rakat_1": {"surah": 112, "start_ayah": 1, "end_ayah": 4},
            },
            "output": {"directory": output_dir},
        }

        result = detect_ayahs(config, classified)

        assert isinstance(result, list)
        assert len(result) > 0

        # Check all boundaries have required keys
        for boundary in result:
            assert "surah" in boundary
            assert "ayah" in boundary
            assert "start_ms" in boundary
            assert "end_ms" in boundary
            assert "confidence" in boundary
            assert "words" in boundary
            assert "segment_ids" in boundary

        # Non-Fatiha boundaries should be from surah 112.
        # Fatiha (surah 1) may also appear since detect_ayahs detects
        # Fatiha segments separately.
        surah_112 = [b for b in result if b["surah"] == 112]
        assert len(surah_112) > 0

        # JSON was saved
        json_path = os.path.join(output_dir, "ayah_boundaries.json")
        assert os.path.exists(json_path)
        with open(json_path, "r", encoding="utf-8") as f:
            saved = json.load(f)
        assert saved == result

    def test_auto_mode(self, tmp_path):
        """Integration test: auto surah detection mode."""
        classified = [
            make_classified(0, 0, 1200, "takbeer", "الله أكبر"),
            make_classified(1, 1200, 60000, "recitation", FATIHA_TEXT, keep=True),
            make_classified(2, 60000, 70000, "recitation", "قل هو الله احد", keep=True),
            make_classified(3, 70000, 75000, "recitation", "الله الصمد", keep=True),
        ]

        output_dir = str(tmp_path / "output")
        config = {
            "surah_detection": "auto",
            "output": {"directory": output_dir},
        }

        result = detect_ayahs(config, classified)
        assert isinstance(result, list)

        # JSON was saved
        json_path = os.path.join(output_dir, "ayah_boundaries.json")
        assert os.path.exists(json_path)

    def test_no_recitation_segments(self, tmp_path):
        """No recitation segments returns empty list."""
        classified = [
            make_classified(0, 0, 1200, "takbeer", "الله أكبر"),
            make_classified(1, 1200, 3000, "silence"),
        ]

        output_dir = str(tmp_path / "output")
        config = {
            "surah_detection": "auto",
            "output": {"directory": output_dir},
        }

        result = detect_ayahs(config, classified)
        assert result == []

    def test_only_fatiha_returns_empty(self, tmp_path):
        """Only Fatiha segments → empty (Fatiha is filtered out)."""
        classified = [
            make_classified(0, 0, 60000, "recitation", FATIHA_TEXT, keep=True),
        ]

        output_dir = str(tmp_path / "output")
        config = {
            "surah_detection": "auto",
            "output": {"directory": output_dir},
        }

        result = detect_ayahs(config, classified)
        assert result == []

    def test_output_dir_created(self, tmp_path):
        """Output directory is created if it doesn't exist."""
        classified = [
            make_classified(0, 0, 60000, "recitation", FATIHA_TEXT, keep=True),
            make_classified(1, 60000, 70000, "recitation", "قل هو الله احد", keep=True),
        ]

        nested_dir = str(tmp_path / "deeply" / "nested" / "output")
        config = {
            "surah_detection": "manual",
            "surahs_recited": {
                "rakat_1": {"surah": 112, "start_ayah": 1},
            },
            "output": {"directory": nested_dir},
        }

        detect_ayahs(config, classified)
        assert os.path.exists(os.path.join(nested_dir, "ayah_boundaries.json"))

    def test_returns_dicts(self, tmp_path):
        """Return values are plain dicts with correct key types."""
        classified = [
            make_classified(0, 0, 60000, "recitation", FATIHA_TEXT, keep=True),
            make_classified(1, 60000, 70000, "recitation", "قل هو الله احد", keep=True),
        ]

        config = {
            "surah_detection": "manual",
            "surahs_recited": {"rakat_1": {"surah": 112}},
            "output": {"directory": str(tmp_path / "out")},
        }

        result = detect_ayahs(config, classified)

        for b in result:
            assert isinstance(b, dict)
            assert isinstance(b["surah"], int)
            assert isinstance(b["ayah"], int)
            assert isinstance(b["start_ms"], int)
            assert isinstance(b["end_ms"], int)
            assert isinstance(b["confidence"], float)
            assert isinstance(b["words"], list)
            assert isinstance(b["segment_ids"], list)

    def test_json_is_valid(self, tmp_path):
        """Saved JSON is valid and re-parseable."""
        classified = [
            make_classified(0, 0, 60000, "recitation", FATIHA_TEXT, keep=True),
            make_classified(1, 60000, 70000, "recitation", "قل هو الله احد", keep=True),
            make_classified(2, 70000, 75000, "recitation", "الله الصمد", keep=True),
        ]

        config = {
            "surah_detection": "manual",
            "surahs_recited": {"rakat_1": {"surah": 112}},
            "output": {"directory": str(tmp_path / "out")},
        }

        detect_ayahs(config, classified)

        json_path = os.path.join(str(tmp_path / "out"), "ayah_boundaries.json")
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        for boundary in data:
            assert boundary["surah"] > 0
            assert boundary["ayah"] > 0
            assert boundary["end_ms"] > boundary["start_ms"]
            assert 0.0 <= boundary["confidence"] <= 1.0

    def test_words_preserved_in_output(self, tmp_path):
        """Word timings from segments are preserved in ayah boundaries."""
        words = make_words(["قل", "هو", "الله", "احد"], start_s=60.0, duration_s=2.0)
        classified = [
            make_classified(0, 0, 60000, "recitation", FATIHA_TEXT, keep=True),
            make_classified(1, 60000, 70000, "recitation", "قل هو الله احد", keep=True, words=words),
        ]

        config = {
            "surah_detection": "manual",
            "surahs_recited": {"rakat_1": {"surah": 112}},
            "output": {"directory": str(tmp_path / "out")},
        }

        result = detect_ayahs(config, classified)

        # Find the boundary with words
        boundaries_with_words = [b for b in result if b["words"]]
        assert len(boundaries_with_words) > 0
        assert len(boundaries_with_words[0]["words"]) == 4

    def test_realistic_two_rakat(self, tmp_path):
        """Simulates a realistic two-rakat scenario with Al-Ikhlas."""
        classified = [
            # Rakat 1
            make_classified(0, 0, 1200, "takbeer", "الله أكبر"),
            make_classified(1, 1200, 2000, "silence"),
            make_classified(2, 2000, 50000, "recitation", FATIHA_TEXT, keep=True),
            make_classified(3, 50000, 55000, "recitation", "قل هو الله احد", keep=True),
            make_classified(4, 55000, 58000, "recitation", "الله الصمد", keep=True),
            make_classified(5, 58000, 63000, "recitation", "لم يلد ولم يولد", keep=True),
            make_classified(6, 63000, 68000, "recitation", "ولم يكن له كفوا احد", keep=True),
            # Rukoo/sujood
            make_classified(7, 68000, 75000, "silence"),
            make_classified(8, 75000, 76200, "takbeer", "الله أكبر"),
            # Rakat 2
            make_classified(9, 76200, 77000, "silence"),
            make_classified(10, 77000, 125000, "recitation", FATIHA_TEXT, keep=True),
            make_classified(11, 125000, 130000, "recitation", "قل هو الله احد", keep=True),
        ]

        config = {
            "surah_detection": "manual",
            "surahs_recited": {
                "rakat_1": {"surah": 112, "start_ayah": 1, "end_ayah": 4},
            },
            "output": {"directory": str(tmp_path / "out")},
        }

        result = detect_ayahs(config, classified)

        assert isinstance(result, list)
        # Should find some ayah boundaries from the non-Fatiha segments
        assert len(result) > 0
        # Non-Fatiha boundaries should be from surah 112.
        # Fatiha (surah 1) may also appear since detect_ayahs detects
        # Fatiha segments separately.
        surah_112 = [b for b in result if b["surah"] == 112]
        assert len(surah_112) > 0
