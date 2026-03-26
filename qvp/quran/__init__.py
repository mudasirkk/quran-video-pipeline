"""
Quran Data Package

Provides cached access to Quran text (Arabic + English) with
word-level granularity.  Falls back to PyQuran when offline.

Typical usage::

    from qvp.quran import get_ayah_words, get_ayah, get_english

    words = get_ayah_words(2, 255)   # Word list for Ayat al-Kursi
    text  = get_ayah(2, 255)         # Full ayah text
    eng   = get_english(2, 255)      # English translation
"""

from qvp.quran.api import (
    get_ayah,
    get_ayah_count,
    get_english,
    get_surah_ayahs,
    get_surah_name,
    initialize,
)
from qvp.quran.text_utils import normalize_arabic, text_contains_phrase
from qvp.quran.word_db import (
    get_ayah_words,
    get_surah_words,
    normalize_word,
    split_ayah_text,
    word_count,
)

__all__ = [
    "get_ayah",
    "get_ayah_count",
    "get_ayah_words",
    "get_english",
    "get_surah_ayahs",
    "get_surah_name",
    "get_surah_words",
    "initialize",
    "normalize_arabic",
    "normalize_word",
    "split_ayah_text",
    "text_contains_phrase",
    "word_count",
]
