"""
Quran Data: Word-Level Database

Provides word-by-word access to canonical Quran text.  Each ayah's
text is split into individual words preserving full diacritics.

The word list is what the visual renderer uses — each word becomes a
separate highlighted element on screen, and word_aligner maps Whisper
timestamps onto these canonical words.

Usage::

    from qvp.quran.word_db import get_ayah_words

    words = get_ayah_words(2, 2)
    # ["ذَٰلِكَ", "ٱلْكِتَـٰبُ", "لَا", "رَيْبَ", "فِيهِ", "هُدًى", "لِّلْمُتَّقِينَ"]
"""

from __future__ import annotations

import re

from qvp.quran.api import get_ayah, get_ayah_count, get_surah_ayahs

# Unicode ranges for Arabic diacritics / tashkeel
_TASHKEEL_RE = re.compile(
    r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]"
)

# Quran pause/stop marks and other non-word symbols
_PAUSE_MARKS = frozenset(
    "\u06D6\u06D7\u06D8\u06D9\u06DA\u06DB\u06DC\u06DD\u06DE\u06DF"
    "\u06E0\u06E1\u06E2\u06E3\u06E4\u06E5\u06E6\u06E7\u06E8\u06E9"
    "\u06EA\u06EB\u06EC\u06ED"
    "\u0600\u0601\u0602\u0603\u0604\u0605\u0606\u0607\u0608"
    "\u060B\u060D\u060E\u060F"
    "\u0615\u061B\u061E\u061F"
    "\u066D\u06FD\u06FE"
    "\u08E2"
    # Common standalone marks in Quran text
    "\u06E5\u06E6"  # small waw/yaa
    "\u06DB"  # three dots below
    "\u06DC"  # small sin
    # Sajdah marker (۩)
    "\u06E9"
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

    Removes tashkeel, normalises alef/taa-marbuta/alef-maqsura
    variations, and strips the tatweel (kashida) character.

    Args:
        word: Arabic word (may include diacritics).

    Returns:
        Normalised word suitable for Levenshtein comparison.
    """
    # Remove tatweel
    text = word.replace("\u0640", "")
    # Remove tashkeel
    text = _TASHKEEL_RE.sub("", text)
    # Normalise alef variants → plain alef
    text = re.sub(r"[إأآٱ]", "ا", text)
    # Taa marbuta → haa
    text = text.replace("ة", "ه")
    # Alef maqsura → yaa
    text = text.replace("ى", "ي")
    # Collapse whitespace
    text = re.sub(r"\s+", " ", text).strip()
    return text
