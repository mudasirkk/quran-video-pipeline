"""
Pre-indexed Verse Database for Fast Ayah Matching

Pre-computes normalized text for all 6,236 Quran verses and builds a
character n-gram index for rapid candidate filtering.  Instead of
normalizing every verse on every comparison (O(6236) normalizations
per query), the index is built once and cached in memory.

The n-gram index maps character trigrams to sets of (surah, ayah) tuples,
enabling sub-millisecond candidate filtering before expensive Levenshtein
scoring.

Usage::

    from qvp.quran.verse_index import get_verse_index

    idx = get_verse_index()
    candidates = idx.find_candidates("بسم الله الرحمن الرحيم", max_candidates=100)
    # → [(surah, ayah, norm_text), ...] — pre-filtered candidates
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from qvp.quran.api import get_ayah, get_ayah_count, get_surah_ayahs
from qvp.quran.text_utils import normalize_arabic

# Number of surahs in the Quran
TOTAL_SURAHS = 114

# N-gram size for the index (trigrams balance specificity vs coverage)
NGRAM_SIZE = 3

# Minimum n-gram overlap ratio to consider a candidate
MIN_NGRAM_OVERLAP = 0.15


@dataclass
class VerseEntry:
    """A single verse in the pre-computed index."""

    surah: int
    ayah: int
    raw_text: str
    norm_text: str
    norm_length: int


class VerseIndex:
    """Pre-indexed database of all Quran verses for fast fuzzy matching.

    Builds two structures on initialization:
    1. Flat list of ``VerseEntry`` with pre-normalized text
    2. N-gram inverted index mapping trigrams → verse indices
    """

    def __init__(self) -> None:
        self.verses: list[VerseEntry] = []
        self._by_surah: dict[int, list[VerseEntry]] = defaultdict(list)
        self._ngram_index: dict[str, set[int]] = defaultdict(set)
        self._built = False

    def build(self) -> None:
        """Load all verses from the Quran API/cache and build the index."""
        if self._built:
            return

        for surah_num in range(1, TOTAL_SURAHS + 1):
            ayah_count = get_ayah_count(surah_num)
            ayah_texts = get_surah_ayahs(surah_num)

            for ayah_num in range(1, ayah_count + 1):
                # ayah_texts is 0-indexed
                raw_text = (
                    ayah_texts[ayah_num - 1]
                    if ayah_num <= len(ayah_texts)
                    else get_ayah(surah_num, ayah_num)
                )
                norm_text = normalize_arabic(raw_text)

                entry = VerseEntry(
                    surah=surah_num,
                    ayah=ayah_num,
                    raw_text=raw_text,
                    norm_text=norm_text,
                    norm_length=len(norm_text),
                )

                verse_idx = len(self.verses)
                self.verses.append(entry)
                self._by_surah[surah_num].append(entry)

                # Build n-gram index
                for ngram in _extract_ngrams(norm_text, NGRAM_SIZE):
                    self._ngram_index[ngram].add(verse_idx)

        self._built = True

    @property
    def total_verses(self) -> int:
        return len(self.verses)

    def get_surah_verses(self, surah_num: int) -> list[VerseEntry]:
        """Get all pre-indexed verses for a surah."""
        return self._by_surah.get(surah_num, [])

    def get_verse(self, surah_num: int, ayah_num: int) -> VerseEntry | None:
        """Get a specific verse entry."""
        for entry in self._by_surah.get(surah_num, []):
            if entry.ayah == ayah_num:
                return entry
        return None

    def get_verse_count(self, surah_num: int) -> int:
        """Get the number of verses in a surah."""
        return len(self._by_surah.get(surah_num, []))

    def get_normalized_text(self, surah_num: int, ayah_num: int) -> str:
        """Get the pre-computed normalized text for a verse."""
        entry = self.get_verse(surah_num, ayah_num)
        return entry.norm_text if entry else ""

    def find_candidates(
        self,
        query_text: str,
        max_candidates: int = 100,
        surah_filter: int | None = None,
    ) -> list[VerseEntry]:
        """Find candidate verses that share significant n-gram overlap with the query.

        This is the fast pre-filter step. Instead of running Levenshtein
        against all 6,236 verses, we find the ~50-100 that share the most
        trigrams with the query text, then only run expensive scoring on those.

        Args:
            query_text: The text to match against (will be normalized).
            max_candidates: Maximum number of candidates to return.
            surah_filter: If set, only return candidates from this surah.

        Returns:
            List of VerseEntry objects, sorted by n-gram overlap (descending).
        """
        norm_query = normalize_arabic(query_text)
        query_ngrams = _extract_ngrams(norm_query, NGRAM_SIZE)

        if not query_ngrams:
            return []

        # Count how many query n-grams each verse shares
        overlap_counts: dict[int, int] = defaultdict(int)
        for ngram in query_ngrams:
            for verse_idx in self._ngram_index.get(ngram, set()):
                overlap_counts[verse_idx] += 1

        # Filter by minimum overlap and optional surah filter
        min_overlap = max(1, int(len(query_ngrams) * MIN_NGRAM_OVERLAP))
        candidates: list[tuple[int, int]] = []  # (verse_idx, overlap)

        for verse_idx, count in overlap_counts.items():
            if count < min_overlap:
                continue
            if (
                surah_filter is not None
                and self.verses[verse_idx].surah != surah_filter
            ):
                continue
            candidates.append((verse_idx, count))

        # Sort by overlap count descending, take top N
        candidates.sort(key=lambda x: x[1], reverse=True)
        return [self.verses[idx] for idx, _ in candidates[:max_candidates]]

    def find_candidates_in_range(
        self,
        surah_num: int,
        start_ayah: int,
        end_ayah: int,
    ) -> list[VerseEntry]:
        """Get pre-indexed verses in a specific ayah range (no n-gram filtering).

        Used when the surah and approximate position are already known
        (constraint propagation in ayah detection). Returns entries with
        pre-computed normalized text, avoiding redundant normalization.

        Args:
            surah_num: 1-based surah number.
            start_ayah: First ayah (inclusive).
            end_ayah: Last ayah (inclusive).

        Returns:
            List of VerseEntry objects in the range.
        """
        return [
            entry
            for entry in self._by_surah.get(surah_num, [])
            if start_ayah <= entry.ayah <= end_ayah
        ]


def _extract_ngrams(text: str, n: int = 3) -> set[str]:
    """Extract character n-grams from text (ignoring spaces)."""
    # Remove spaces for n-gram extraction (Arabic words run together in speech)
    compact = text.replace(" ", "")
    if len(compact) < n:
        return {compact} if compact else set()
    return {compact[i : i + n] for i in range(len(compact) - n + 1)}


# ── Singleton instance ─────────────────────────────────────────────────

_instance: VerseIndex | None = None


def get_verse_index() -> VerseIndex:
    """Get the global pre-built verse index (built on first call).

    The index is built once and cached as a module-level singleton.
    Building takes ~0.5-1s as it normalizes all 6,236 verses.
    """
    global _instance
    if _instance is None:
        _instance = VerseIndex()
        _instance.build()
    return _instance
