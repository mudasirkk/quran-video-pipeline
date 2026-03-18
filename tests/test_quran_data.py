"""
Tests for Quran Data module (api, cache, word_db).

Tests are organized to work offline using PyQuran fallback and
mock API responses. No network calls are made during testing.
"""

from __future__ import annotations

import json
import os
from unittest import mock

import pytest

from qvp.quran.cache import (
    cache_exists,
    clear_cache,
    get_cache_dir,
    get_cache_path,
    load_cache,
    save_cache,
)
from qvp.quran.api import (
    _build_index,
    _fetch_edition,
    fetch_quran_uthmani,
    get_ayah,
    get_ayah_count,
    get_english,
    get_surah_ayahs,
    get_surah_name,
    initialize,
    is_online,
)
from qvp.quran.word_db import (
    get_ayah_words,
    get_surah_words,
    normalize_word,
    split_ayah_text,
    word_count,
)


# ══════════════════════════════════════════════════════════════════════
# Helpers
# ══════════════════════════════════════════════════════════════════════


def _make_api_response(surahs: list[dict]) -> dict:
    """Build a mock API response dict."""
    return {
        "code": 200,
        "status": "OK",
        "data": {"surahs": surahs},
    }


def _make_surah(number: int, name: str, ayahs: list[tuple[int, str]]) -> dict:
    """Build a surah dict for mock API data."""
    return {
        "number": number,
        "name": name,
        "englishName": f"Surah {number}",
        "numberOfAyahs": len(ayahs),
        "ayahs": [
            {"number": i, "text": text, "numberInSurah": num}
            for i, (num, text) in enumerate(ayahs, start=1)
        ],
    }


MOCK_FATIHA = _make_surah(1, "الفاتحة", [
    (1, "بِسْمِ ٱللَّهِ ٱلرَّحْمَـٰنِ ٱلرَّحِيمِ"),
    (2, "ٱلْحَمْدُ لِلَّهِ رَبِّ ٱلْعَـٰلَمِينَ"),
    (3, "ٱلرَّحْمَـٰنِ ٱلرَّحِيمِ"),
    (4, "مَـٰلِكِ يَوْمِ ٱلدِّينِ"),
    (5, "إِيَّاكَ نَعْبُدُ وَإِيَّاكَ نَسْتَعِينُ"),
    (6, "ٱهْدِنَا ٱلصِّرَ ٰ طَ ٱلْمُسْتَقِيمَ"),
    (7, "صِرَ ٰ طَ ٱلَّذِينَ أَنْعَمْتَ عَلَيْهِمْ غَيْرِ ٱلْمَغْضُوبِ عَلَيْهِمْ وَلَا ٱلضَّآلِّينَ"),
])

MOCK_BAQARAH_PARTIAL = _make_surah(2, "البقرة", [
    (1, "الٓمٓ"),
    (2, "ذَٰلِكَ ٱلْكِتَـٰبُ لَا رَيْبَ ۛ فِيهِ ۛ هُدًى لِّلْمُتَّقِينَ"),
    (3, "ٱلَّذِينَ يُؤْمِنُونَ بِٱلْغَيْبِ وَيُقِيمُونَ ٱلصَّلَوٰةَ"),
])

MOCK_API_DATA = _make_api_response([MOCK_FATIHA, MOCK_BAQARAH_PARTIAL])


# ══════════════════════════════════════════════════════════════════════
# Cache tests
# ══════════════════════════════════════════════════════════════════════


class TestCachePaths:
    def test_cache_dir_exists(self):
        assert os.path.isdir(get_cache_dir())

    def test_cache_path_has_json_extension(self):
        path = get_cache_path("test-key")
        assert path.endswith("test-key.json")

    def test_cache_path_is_absolute(self):
        path = get_cache_path("test")
        assert os.path.isabs(path)


class TestSaveAndLoad:
    def test_round_trip(self, tmp_path):
        with mock.patch("qvp.quran.cache._DATA_DIR", str(tmp_path)):
            data = {"surahs": [{"number": 1}]}
            save_cache("test-round-trip", data)
            loaded = load_cache("test-round-trip")
            assert loaded == data

    def test_load_missing_returns_none(self, tmp_path):
        with mock.patch("qvp.quran.cache._DATA_DIR", str(tmp_path)):
            assert load_cache("nonexistent") is None

    def test_cache_exists_false_when_missing(self, tmp_path):
        with mock.patch("qvp.quran.cache._DATA_DIR", str(tmp_path)):
            assert cache_exists("missing") is False

    def test_cache_exists_true_after_save(self, tmp_path):
        with mock.patch("qvp.quran.cache._DATA_DIR", str(tmp_path)):
            save_cache("exists-test", {"data": True})
            assert cache_exists("exists-test") is True

    def test_load_corrupt_returns_none(self, tmp_path):
        with mock.patch("qvp.quran.cache._DATA_DIR", str(tmp_path)):
            path = os.path.join(str(tmp_path), "corrupt.json")
            with open(path, "w") as f:
                f.write("{invalid json!!!")
            assert load_cache("corrupt") is None

    def test_unicode_preserved(self, tmp_path):
        with mock.patch("qvp.quran.cache._DATA_DIR", str(tmp_path)):
            data = {"text": "بِسْمِ ٱللَّهِ"}
            save_cache("unicode-test", data)
            loaded = load_cache("unicode-test")
            assert loaded["text"] == "بِسْمِ ٱللَّهِ"


class TestClearCache:
    def test_removes_json_files(self, tmp_path):
        with mock.patch("qvp.quran.cache._DATA_DIR", str(tmp_path)):
            save_cache("a", {"x": 1})
            save_cache("b", {"y": 2})
            # Add a non-json file
            with open(os.path.join(str(tmp_path), ".gitkeep"), "w") as f:
                f.write("")

            clear_cache()

            assert not cache_exists("a")
            assert not cache_exists("b")
            # .gitkeep preserved
            assert os.path.exists(os.path.join(str(tmp_path), ".gitkeep"))


# ══════════════════════════════════════════════════════════════════════
# API tests (mocked — no network)
# ══════════════════════════════════════════════════════════════════════


class TestBuildIndex:
    def test_builds_from_api_data(self):
        index = _build_index(MOCK_API_DATA)
        assert "1" in index
        assert "2" in index
        assert index["1"]["name"] == "الفاتحة"
        assert index["1"]["ayah_count"] == 7
        assert "1" in index["1"]["ayahs"]

    def test_ayah_text_preserved(self):
        index = _build_index(MOCK_API_DATA)
        text = index["2"]["ayahs"]["1"]
        assert text == "الٓمٓ"


class TestGetAyah:
    def test_from_index(self, tmp_path):
        """When index is cached, returns from index."""
        index = _build_index(MOCK_API_DATA)
        with mock.patch("qvp.quran.api.load_cache", return_value=index):
            result = get_ayah(1, 1)
            assert "بِسْمِ" in result

    def test_fallback_to_pyquran(self, tmp_path):
        """When no index, falls back to pyquran."""
        with mock.patch("qvp.quran.api.load_cache", return_value=None):
            with mock.patch("qvp.quran.api.fetch_quran_uthmani", return_value=None):
                with mock.patch(
                    "qvp.quran.api._pyquran_get_verse",
                    return_value="بِسْمِ ٱللَّهِ",
                ) as mock_pq:
                    result = get_ayah(1, 1)
                    assert result == "بِسْمِ ٱللَّهِ"
                    mock_pq.assert_called_once_with(1, 1)


class TestGetSurahAyahs:
    def test_from_index(self):
        index = _build_index(MOCK_API_DATA)
        with mock.patch("qvp.quran.api.load_cache", return_value=index):
            result = get_surah_ayahs(1)
            assert len(result) == 7
            assert "بِسْمِ" in result[0]

    def test_fallback_to_pyquran(self):
        with mock.patch("qvp.quran.api.load_cache", return_value=None):
            with mock.patch("qvp.quran.api.fetch_quran_uthmani", return_value=None):
                with mock.patch(
                    "qvp.quran.api._pyquran_get_sura",
                    return_value=["ayah1", "ayah2"],
                ):
                    result = get_surah_ayahs(1)
                    assert result == ["ayah1", "ayah2"]


class TestGetSurahName:
    def test_from_index(self):
        index = _build_index(MOCK_API_DATA)
        with mock.patch("qvp.quran.api.load_cache", return_value=index):
            assert get_surah_name(1) == "الفاتحة"
            assert get_surah_name(2) == "البقرة"


class TestGetAyahCount:
    def test_from_index(self):
        index = _build_index(MOCK_API_DATA)
        with mock.patch("qvp.quran.api.load_cache", return_value=index):
            assert get_ayah_count(1) == 7
            assert get_ayah_count(2) == 3


class TestGetEnglish:
    def test_returns_empty_when_no_translation(self):
        with mock.patch("qvp.quran.api.load_cache", return_value=None):
            with mock.patch("qvp.quran.api.fetch_english_translation", return_value=None):
                assert get_english(1, 1) == ""

    def test_from_cached_translation(self):
        tr_index = {
            "1": {
                "name": "Al-Fatihah",
                "ayah_count": 7,
                "ayahs": {"1": "In the name of Allah"},
            },
        }
        with mock.patch("qvp.quran.api.load_cache", return_value=tr_index):
            assert get_english(1, 1) == "In the name of Allah"


class TestIsOnline:
    def test_returns_false_when_offline(self):
        import requests as req
        with mock.patch("requests.get", side_effect=req.ConnectionError("offline")):
            assert is_online() is False

    def test_returns_true_when_online(self):
        mock_resp = mock.Mock(status_code=200)
        with mock.patch("requests.get", return_value=mock_resp):
            assert is_online() is True


class TestFetchEdition:
    def test_returns_none_on_failure(self):
        import requests as req
        with mock.patch("requests.get", side_effect=req.ConnectionError("error")):
            assert _fetch_edition("quran-uthmani") is None

    def test_returns_data_on_success(self):
        mock_resp = mock.Mock()
        mock_resp.json.return_value = MOCK_API_DATA
        mock_resp.raise_for_status = mock.Mock()
        with mock.patch("requests.get", return_value=mock_resp):
            result = _fetch_edition("quran-uthmani")
            assert result is not None
            assert result["code"] == 200


# ══════════════════════════════════════════════════════════════════════
# Word DB tests
# ══════════════════════════════════════════════════════════════════════


class TestSplitAyahText:
    def test_basic_split(self):
        text = "بِسْمِ ٱللَّهِ ٱلرَّحْمَـٰنِ ٱلرَّحِيمِ"
        words = split_ayah_text(text)
        assert len(words) == 4
        assert words[0] == "بِسْمِ"
        assert words[1] == "ٱللَّهِ"

    def test_filters_pause_marks(self):
        """Standalone pause marks (ۛ) should be removed."""
        text = "ذَٰلِكَ ٱلْكِتَـٰبُ لَا رَيْبَ ۛ فِيهِ ۛ هُدًى لِّلْمُتَّقِينَ"
        words = split_ayah_text(text)
        assert "ۛ" not in words
        # Should have 7 words without the marks
        assert len(words) == 7

    def test_empty_string(self):
        assert split_ayah_text("") == []
        assert split_ayah_text("   ") == []

    def test_single_word(self):
        assert split_ayah_text("الٓمٓ") == ["الٓمٓ"]

    def test_preserves_diacritics(self):
        text = "ذَٰلِكَ"
        words = split_ayah_text(text)
        assert words[0] == "ذَٰلِكَ"

    def test_long_ayah(self):
        text = (
            "صِرَ ٰ طَ ٱلَّذِينَ أَنْعَمْتَ عَلَيْهِمْ "
            "غَيْرِ ٱلْمَغْضُوبِ عَلَيْهِمْ وَلَا ٱلضَّآلِّينَ"
        )
        words = split_ayah_text(text)
        assert len(words) > 5


class TestGetAyahWords:
    def test_returns_word_list(self):
        index = _build_index(MOCK_API_DATA)
        with mock.patch("qvp.quran.api.load_cache", return_value=index):
            words = get_ayah_words(1, 1)
            assert isinstance(words, list)
            assert len(words) == 4
            assert words[0] == "بِسْمِ"

    def test_filters_marks(self):
        index = _build_index(MOCK_API_DATA)
        with mock.patch("qvp.quran.api.load_cache", return_value=index):
            words = get_ayah_words(2, 2)
            assert "ۛ" not in words


class TestGetSurahWords:
    def test_returns_dict(self):
        index = _build_index(MOCK_API_DATA)
        with mock.patch("qvp.quran.api.load_cache", return_value=index):
            result = get_surah_words(1)
            assert isinstance(result, dict)
            assert 1 in result
            assert 7 in result
            assert isinstance(result[1], list)


class TestWordCount:
    def test_fatiha_first_ayah(self):
        index = _build_index(MOCK_API_DATA)
        with mock.patch("qvp.quran.api.load_cache", return_value=index):
            count = word_count(1, 1)
            assert count == 4  # بسم الله الرحمن الرحيم


class TestNormalizeWord:
    def test_strips_diacritics(self):
        assert normalize_word("بِسْمِ") == "بسم"

    def test_normalizes_alef(self):
        assert normalize_word("إِبراهيم") == normalize_word("ابراهيم")
        # Alef with hamza above → plain alef
        result = normalize_word("أَحَدٌ")
        assert "أ" not in result
        assert result.startswith("ا")

    def test_normalizes_taa_marbuta(self):
        assert normalize_word("رَحْمَة") == normalize_word("رَحْمَه")

    def test_normalizes_alef_maqsura(self):
        assert normalize_word("هُدَى") == normalize_word("هُدَي")

    def test_removes_tatweel(self):
        assert normalize_word("الرَّحمـٰن") == normalize_word("الرَّحمٰن")

    def test_empty_string(self):
        assert normalize_word("") == ""

    def test_idempotent(self):
        word = "ٱلرَّحِيمِ"
        assert normalize_word(normalize_word(word)) == normalize_word(word)


# ══════════════════════════════════════════════════════════════════════
# Integration: Quran module imports
# ══════════════════════════════════════════════════════════════════════


class TestPackageExports:
    def test_imports_from_package(self):
        from qvp.quran import (
            get_ayah,
            get_ayah_count,
            get_ayah_words,
            get_english,
            get_surah_ayahs,
            get_surah_name,
            get_surah_words,
            initialize,
            normalize_word,
            split_ayah_text,
            word_count,
        )
        # All should be callable
        assert callable(get_ayah)
        assert callable(get_ayah_words)
        assert callable(normalize_word)
        assert callable(initialize)
