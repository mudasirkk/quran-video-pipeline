"""
Shared Arabic text normalization and similarity utilities.

Provides the canonical `normalize_arabic()` function used across the
pipeline for fuzzy matching Whisper output against Quran text.
Previously duplicated in 5+ files — now lives here with LRU caching.

Usage::

    from qvp.quran.text_utils import normalize_arabic, text_similarity

    norm = normalize_arabic("بِسْمِ اللَّهِ")
    score = text_similarity("بسم الله", "بسم الله الرحمن")
"""

from __future__ import annotations

import re
from functools import lru_cache


# Pre-compiled regex patterns (compiled once, reused on every call)
_TASHKEEL_RE = re.compile(
    r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]"
)
_ALEF_VARIANTS_RE = re.compile(r"[إأآٱ]")
_WHITESPACE_RE = re.compile(r"\s+")


@lru_cache(maxsize=8192)
def normalize_arabic(text: str) -> str:
    """Strip diacritics and normalize common Arabic character variations.

    This is the single canonical implementation used across the entire
    pipeline.  Results are LRU-cached (up to 8192 entries) since the
    same strings are normalized repeatedly during ayah matching.

    Normalizations applied:
    - Remove tatweel (kashida, U+0640)
    - Remove tashkeel / diacritical marks / superscript alef
    - Normalize alef variants (إأآٱ) → ا
    - Normalize taa marbuta (ة) → haa (ه)
    - Normalize alef maqsura (ى) → yaa (ي)
    - Collapse whitespace

    Args:
        text: Arabic text, possibly with diacritics.

    Returns:
        Normalized text suitable for fuzzy comparison.
    """
    # Remove tatweel (kashida, U+0640)
    text = text.replace("\u0640", "")
    # Remove tashkeel (diacritical marks) and superscript alef
    text = _TASHKEEL_RE.sub("", text)
    # Normalize alef variations to plain alef
    text = _ALEF_VARIANTS_RE.sub("ا", text)
    # Normalize taa marbuta to haa
    text = text.replace("ة", "ه")
    # Normalize alef maqsura to yaa
    text = text.replace("ى", "ي")
    # Collapse whitespace
    text = _WHITESPACE_RE.sub(" ", text).strip()
    return text


def text_contains_phrase(text: str, phrases: list[str]) -> bool:
    """Check if normalized text contains any of the normalized phrases.

    Args:
        text: Text to search in.
        phrases: List of phrases to look for.

    Returns:
        True if any phrase is found in the text (after normalization).
    """
    norm_text = normalize_arabic(text)
    return any(normalize_arabic(p) in norm_text for p in phrases)
