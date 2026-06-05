"""
Quran Data: Word-Level Database

Provides word-by-word access to canonical Quran text.  Each ayah's
text is split into individual words preserving full diacritics.

Kept for translations and the planned opt-in word-by-word highlight; the
default overlay pipeline matches at the ayah level (see qvp/overlay/).

Usage::

    from qvp.quran.word_db import get_ayah_words

    words = get_ayah_words(2, 2)
    # ["ذَٰلِكَ", "ٱلْكِتَـٰبُ", "لَا", "رَيْبَ", "فِيهِ", "هُدًى", "لِّلْمُتَّقِينَ"]
"""

from __future__ import annotations

import re

from qvp.quran.api import get_ayah, get_surah_ayahs
from qvp.quran.text_utils import normalize_arabic

# Unicode ranges for Arabic diacritics / tashkeel
_TASHKEEL_RE = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]")

# Quran pause/stop marks and other non-word symbols
_PAUSE_MARKS = frozenset(
    "\u06d6\u06d7\u06d8\u06d9\u06da\u06db\u06dc\u06dd\u06de\u06df"
    "\u06e0\u06e1\u06e2\u06e3\u06e4\u06e5\u06e6\u06e7\u06e8\u06e9"
    "\u06ea\u06eb\u06ec\u06ed"
    "\u0600\u0601\u0602\u0603\u0604\u0605\u0606\u0607\u0608"
    "\u060b\u060d\u060e\u060f"
    "\u0615\u061b\u061e\u061f"
    "\u066d\u06fd\u06fe"
    "\u08e2"
    # Common standalone marks in Quran text
    "\u06e5\u06e6"  # small waw/yaa
    "\u06db"  # three dots below
    "\u06dc"  # small sin
    # Sajdah marker (۩)
    "\u06e9"
)

# Standalone mark tokens that are not real words
_STANDALONE_MARK_RE = re.compile(r"^[\u06D6-\u06ED\u08E2\u0600-\u0605\u06E5\u06E6ۛ۞]+$")


def split_ayah_text(text: str) -> list[str]:
    """Split an ayah string into canonical words.

    Splits on whitespace, filters out standalone pause/stop marks
    (such as ``ۛ`` or ``۩``), and strips leading/trailing whitespace
    from each token.

    Args:
        text: Full ayah text (with diacritics).

    Returns:
        List of word strings, preserving diacritics.
    """
    if not text or not text.strip():
        return []

    tokens = text.split()
    words: list[str] = []

    for token in tokens:
        token = token.strip()
        if not token:
            continue
        # Skip standalone Quranic marks (not real words)
        if _STANDALONE_MARK_RE.match(token):
            continue
        # Strip trailing/leading pause marks that got attached to a word
        cleaned = token.strip("".join(_PAUSE_MARKS))
        if cleaned:
            words.append(cleaned)

    return words


def get_ayah_words(surah: int, ayah: int) -> list[str]:
    """Get the canonical word list for an ayah.

    Args:
        surah: 1-based surah number (1–114).
        ayah: 1-based ayah number.

    Returns:
        List of Arabic words with full diacritics.
    """
    text = get_ayah(surah, ayah)
    return split_ayah_text(text)


def get_surah_words(surah: int) -> dict[int, list[str]]:
    """Get word lists for every ayah in a surah.

    Returns:
        ``{ayah_number: [word, word, ...], ...}``  (1-based ayah keys).
    """
    ayah_texts = get_surah_ayahs(surah)
    result: dict[int, list[str]] = {}
    for i, text in enumerate(ayah_texts):
        result[i + 1] = split_ayah_text(text)
    return result


def word_count(surah: int, ayah: int) -> int:
    """Return the number of words in an ayah."""
    return len(get_ayah_words(surah, ayah))


def normalize_word(word: str) -> str:
    """Strip diacritics and normalize an Arabic word for fuzzy matching.

    Delegates to the shared ``normalize_arabic`` in ``qvp.quran.text_utils``
    which provides identical normalization with LRU caching.

    Args:
        word: Arabic word (may include diacritics).

    Returns:
        Normalised word suitable for Levenshtein comparison.
    """
    return normalize_arabic(word)
