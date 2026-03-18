"""
Tests for Stage 2b: Rakat Detector (qvp/transcribe/rakat_detector.py)

Tests Al-Fatiha detection and rakat boundary building with known
text patterns — no audio or Whisper model needed.
"""

import pytest

from qvp.transcribe.rakat_detector import (
    RakatBoundary,
    build_rakat_boundaries,
    detect_rakat_boundaries,
    find_fatiha_segments,
    is_fatiha,
)


# ─── Helpers ──────────────────────────────────────────────────────────


def make_classified(
    id: int,
    start_ms: int,
    end_ms: int,
    seg_type: str,
    text: str = "",
    keep: bool = False,
) -> dict:
    """Create a classified segment dict."""
    d = {
        "id": id,
        "start_ms": start_ms,
        "end_ms": end_ms,
        "type": seg_type,
        "duration_ms": end_ms - start_ms,
        "text": text,
        "keep": keep,
    }
    return d


# Full Fatiha text (without diacritics) for testing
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

FATIHA_TEXT_WITH_DIACRITICS = (
    "بِسْمِ اللَّهِ الرَّحْمَنِ الرَّحِيمِ "
    "الْحَمْدُ لِلَّهِ رَبِّ الْعَالَمِينَ "
    "الرَّحْمَنِ الرَّحِيمِ "
    "مَالِكِ يَوْمِ الدِّينِ "
    "إِيَّاكَ نَعْبُدُ وَإِيَّاكَ نَسْتَعِينُ "
    "اهْدِنَا الصِّرَاطَ الْمُسْتَقِيمَ "
    "صِرَاطَ الَّذِينَ أَنْعَمْتَ عَلَيْهِمْ "
    "غَيْرِ الْمَغْضُوبِ عَلَيْهِمْ وَلَا الضَّالِّينَ"
)


# ─── RakatBoundary dataclass tests ───────────────────────────────────


class TestRakatBoundary:
    def test_to_dict(self):
        rb = RakatBoundary(rakat=1, start_ms=3000, end_ms=120000, fatiha_segment_id=2)
        d = rb.to_dict()
        assert d == {
            "rakat": 1,
            "start_ms": 3000,
            "end_ms": 120000,
            "fatiha_segment_id": 2,
        }

    def test_to_dict_values(self):
        rb = RakatBoundary(rakat=5, start_ms=500000, end_ms=600000, fatiha_segment_id=42)
        d = rb.to_dict()
        assert d["rakat"] == 5
        assert d["fatiha_segment_id"] == 42


# ─── is_fatiha() unit tests ──────────────────────────────────────────


class TestIsFatiha:
    def test_full_fatiha(self):
        """Full Fatiha text is detected."""
        assert is_fatiha(FATIHA_TEXT)

    def test_full_fatiha_with_diacritics(self):
        """Full Fatiha with tashkeel is detected."""
        assert is_fatiha(FATIHA_TEXT_WITH_DIACRITICS)

    def test_partial_fatiha_enough_phrases(self):
        """Partial Fatiha with enough matching phrases is detected."""
        text = "الحمد لله رب العالمين مالك يوم الدين اهدنا الصراط المستقيم"
        assert is_fatiha(text, min_matches=3)

    def test_partial_fatiha_not_enough(self):
        """Too few matching phrases returns False."""
        text = "الحمد لله رب العالمين"
        assert not is_fatiha(text, min_matches=3)

    def test_empty_text(self):
        """Empty text is not Fatiha."""
        assert not is_fatiha("")

    def test_whitespace_only(self):
        """Whitespace-only text is not Fatiha."""
        assert not is_fatiha("   ")

    def test_non_fatiha_quran(self):
        """Other Quran text is not Fatiha."""
        text = "ذلك الكتاب لا ريب فيه هدى للمتقين"
        assert not is_fatiha(text)

    def test_takbeer_not_fatiha(self):
        """Takbeer text is not Fatiha."""
        assert not is_fatiha("الله أكبر")

    def test_custom_min_matches(self):
        """Custom min_matches threshold works."""
        text = "الحمد لله رب العالمين الرحمن الرحيم"
        assert is_fatiha(text, min_matches=2)
        assert not is_fatiha(text, min_matches=5)

    def test_malik_vs_maalik(self):
        """Both مالك and ملك variants are accepted."""
        text_maalik = "الحمد لله رب العالمين مالك يوم الدين اهدنا الصراط المستقيم"
        text_malik = "الحمد لله رب العالمين ملك يوم الدين اهدنا الصراط المستقيم"
        assert is_fatiha(text_maalik, min_matches=3)
        assert is_fatiha(text_malik, min_matches=3)


# ─── find_fatiha_segments() unit tests ────────────────────────────────


class TestFindFatihaSegments:
    def test_no_fatiha(self):
        """No Fatiha segments in the list."""
        classified = [
            make_classified(0, 0, 1200, "takbeer", "الله أكبر"),
            make_classified(1, 1200, 3000, "silence"),
            make_classified(2, 3000, 60000, "recitation", "ذلك الكتاب لا ريب فيه"),
        ]
        assert find_fatiha_segments(classified) == []

    def test_one_fatiha(self):
        """Single Fatiha detected."""
        classified = [
            make_classified(0, 0, 1200, "takbeer", "الله أكبر"),
            make_classified(1, 1200, 3000, "silence"),
            make_classified(2, 3000, 60000, "recitation", FATIHA_TEXT),
        ]
        assert find_fatiha_segments(classified) == [2]

    def test_multiple_fatiha(self):
        """Multiple Fatiha recitations found (multiple rakats)."""
        classified = [
            make_classified(0, 0, 60000, "recitation", FATIHA_TEXT),
            make_classified(1, 60000, 120000, "recitation", "ذلك الكتاب لا ريب فيه"),
            make_classified(2, 120000, 125000, "silence"),
            make_classified(3, 125000, 185000, "recitation", FATIHA_TEXT),
            make_classified(4, 185000, 245000, "recitation", "الم تنزيل الكتاب"),
        ]
        assert find_fatiha_segments(classified) == [0, 3]

    def test_ignores_non_recitation(self):
        """Fatiha-like text in non-recitation segments is ignored."""
        classified = [
            make_classified(0, 0, 60000, "dua", FATIHA_TEXT),  # dua, not recitation
        ]
        assert find_fatiha_segments(classified) == []

    def test_empty_classified(self):
        """Empty classified list returns empty."""
        assert find_fatiha_segments([]) == []


# ─── build_rakat_boundaries() unit tests ──────────────────────────────


class TestBuildRakatBoundaries:
    def test_no_fatiha(self):
        """No Fatiha → no boundaries."""
        classified = [make_classified(0, 0, 60000, "recitation", "some text")]
        assert build_rakat_boundaries(classified, []) == []

    def test_single_rakat(self):
        """One Fatiha → one rakat boundary covering to end."""
        classified = [
            make_classified(0, 0, 1200, "takbeer", "الله أكبر"),
            make_classified(1, 1200, 60000, "recitation", FATIHA_TEXT),
            make_classified(2, 60000, 120000, "recitation", "ذلك الكتاب"),
        ]
        boundaries = build_rakat_boundaries(classified, [1])
        assert len(boundaries) == 1
        assert boundaries[0].rakat == 1
        assert boundaries[0].start_ms == 1200
        assert boundaries[0].end_ms == 120000
        assert boundaries[0].fatiha_segment_id == 1

    def test_two_rakats(self):
        """Two Fatihas → two rakat boundaries."""
        classified = [
            make_classified(0, 0, 60000, "recitation", FATIHA_TEXT),
            make_classified(1, 60000, 100000, "recitation", "ذلك الكتاب"),
            make_classified(2, 100000, 105000, "silence"),
            make_classified(3, 105000, 165000, "recitation", FATIHA_TEXT),
            make_classified(4, 165000, 240000, "recitation", "الم تنزيل"),
        ]
        boundaries = build_rakat_boundaries(classified, [0, 3])

        assert len(boundaries) == 2

        # Rakat 1: from Fatiha 0 to just before Fatiha 3
        assert boundaries[0].rakat == 1
        assert boundaries[0].start_ms == 0
        assert boundaries[0].end_ms == 105000  # end of segment 2 (before segment 3)

        # Rakat 2: from Fatiha 3 to end
        assert boundaries[1].rakat == 2
        assert boundaries[1].start_ms == 105000
        assert boundaries[1].end_ms == 240000

    def test_three_rakats(self):
        """Three Fatihas → three rakat boundaries."""
        classified = [
            make_classified(0, 0, 50000, "recitation", FATIHA_TEXT),
            make_classified(1, 50000, 100000, "recitation", "quran text 1"),
            make_classified(2, 100000, 150000, "recitation", FATIHA_TEXT),
            make_classified(3, 150000, 200000, "recitation", "quran text 2"),
            make_classified(4, 200000, 250000, "recitation", FATIHA_TEXT),
            make_classified(5, 250000, 300000, "recitation", "quran text 3"),
        ]
        boundaries = build_rakat_boundaries(classified, [0, 2, 4])

        assert len(boundaries) == 3
        assert boundaries[0].rakat == 1
        assert boundaries[1].rakat == 2
        assert boundaries[2].rakat == 3
        assert boundaries[2].end_ms == 300000  # last rakat extends to end

    def test_empty_classified(self):
        """Empty classified list → no boundaries."""
        assert build_rakat_boundaries([], []) == []

    def test_rakat_numbering_starts_at_one(self):
        """Rakat numbers are 1-based."""
        classified = [make_classified(0, 0, 60000, "recitation", FATIHA_TEXT)]
        boundaries = build_rakat_boundaries(classified, [0])
        assert boundaries[0].rakat == 1

    def test_consecutive_fatihas(self):
        """Two consecutive Fatiha segments (no gap between rakats)."""
        classified = [
            make_classified(0, 0, 60000, "recitation", FATIHA_TEXT),
            make_classified(1, 60000, 120000, "recitation", FATIHA_TEXT),
        ]
        boundaries = build_rakat_boundaries(classified, [0, 1])

        assert len(boundaries) == 2
        assert boundaries[0].rakat == 1
        assert boundaries[0].end_ms == 60000  # ends at own segment (no gap before next fatiha)
        assert boundaries[1].rakat == 2
        assert boundaries[1].end_ms == 120000


# ─── detect_rakat_boundaries() integration tests ─────────────────────


class TestDetectRakatBoundaries:
    def test_full_pipeline(self):
        """Integration test: classified segments → detect boundaries."""
        classified = [
            make_classified(0, 0, 1200, "takbeer", "الله أكبر"),
            make_classified(1, 1200, 3000, "silence"),
            make_classified(2, 3000, 60000, "recitation", FATIHA_TEXT, keep=True),
            make_classified(3, 60000, 120000, "recitation", "ذلك الكتاب لا ريب فيه", keep=True),
            make_classified(4, 120000, 125000, "silence"),
            make_classified(5, 125000, 126200, "takbeer", "الله أكبر"),
            make_classified(6, 126200, 135000, "silence"),
            make_classified(7, 135000, 195000, "recitation", FATIHA_TEXT, keep=True),
            make_classified(8, 195000, 260000, "recitation", "الم تنزيل الكتاب", keep=True),
        ]

        result = detect_rakat_boundaries(classified)

        assert isinstance(result, list)
        assert len(result) == 2

        # Rakat 1
        assert result[0]["rakat"] == 1
        assert result[0]["start_ms"] == 3000
        assert result[0]["fatiha_segment_id"] == 2

        # Rakat 2
        assert result[1]["rakat"] == 2
        assert result[1]["start_ms"] == 135000
        assert result[1]["fatiha_segment_id"] == 7
        assert result[1]["end_ms"] == 260000

    def test_no_fatiha_found(self):
        """No Fatiha → empty boundaries."""
        classified = [
            make_classified(0, 0, 60000, "recitation", "ذلك الكتاب لا ريب فيه", keep=True),
        ]
        result = detect_rakat_boundaries(classified)
        assert result == []

    def test_empty_classified(self):
        """Empty classified list → empty result."""
        result = detect_rakat_boundaries([])
        assert result == []

    def test_returns_dicts(self):
        """Return values are plain dicts with correct keys."""
        classified = [
            make_classified(0, 0, 60000, "recitation", FATIHA_TEXT, keep=True),
        ]
        result = detect_rakat_boundaries(classified)
        assert len(result) == 1
        assert set(result[0].keys()) == {"rakat", "start_ms", "end_ms", "fatiha_segment_id"}

    def test_realistic_ten_rakat(self):
        """Simulates 10-rakat Taraweeh with interleaved segments."""
        classified = []
        seg_id = 0
        cursor_ms = 0

        for rakat_num in range(1, 11):
            # Takbeer
            classified.append(make_classified(seg_id, cursor_ms, cursor_ms + 1200, "takbeer", "الله أكبر"))
            seg_id += 1
            cursor_ms += 1200

            # Silence
            classified.append(make_classified(seg_id, cursor_ms, cursor_ms + 2000, "silence"))
            seg_id += 1
            cursor_ms += 2000

            # Fatiha
            classified.append(make_classified(seg_id, cursor_ms, cursor_ms + 45000, "recitation", FATIHA_TEXT, keep=True))
            seg_id += 1
            cursor_ms += 45000

            # Additional recitation
            classified.append(make_classified(seg_id, cursor_ms, cursor_ms + 60000, "recitation", "ذلك الكتاب لا ريب فيه", keep=True))
            seg_id += 1
            cursor_ms += 60000

            # Silence (rukoo/sujood)
            classified.append(make_classified(seg_id, cursor_ms, cursor_ms + 15000, "silence"))
            seg_id += 1
            cursor_ms += 15000

        result = detect_rakat_boundaries(classified)
        assert len(result) == 10

        for i, boundary in enumerate(result):
            assert boundary["rakat"] == i + 1
