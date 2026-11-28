"""Flat Quran corpus index for sequence alignment.

The accuracy core treats the whole Quran as one long sequence of ~77k
words, each tagged with its ``(surah, ayah, word_index)``.  A reciter
recites a *contiguous* slice of this sequence, so locating "which ayahs
were recited" becomes a local-alignment (sequence-search) problem rather
than fragile per-verse fuzzy matching.

This module builds that sequence once (cached) and provides an inverted
n-gram index used to *seed* the aligner so it never brute-forces all 77k
positions on every recitation run.

Text comes from :mod:`pyquran` (6,236 verses).  Tokens are normalized
with the project-wide :func:`normalize_arabic` so they compare cleanly to
Whisper output.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

from qvp.quran.text_utils import normalize_arabic


@dataclass(frozen=True)
class CorpusToken:
    """One word position in the flat Quran sequence."""

    norm: str  # normalized (diacritic-stripped) token
    surah: int
    ayah: int
    word_index: int  # 0-based index within its ayah


@dataclass
class Corpus:
    """The flat Quran word sequence plus an n-gram seed index.

    Attributes:
        tokens:   ordered list of :class:`CorpusToken`, length ~77k.
        verse_text: ``(surah, ayah) -> canonical verse string`` for rendering.
        ngram_index: ``ngram_tuple -> list[int]`` start positions, used by the
                     aligner to find candidate regions to align against.
    """

    tokens: list[CorpusToken]
    verse_text: dict[tuple[int, int], str]
    ngram_index: dict[tuple[str, ...], list[int]]
    ngram_n: int

    def __len__(self) -> int:
        return len(self.tokens)

    def seed_positions(self, ngram: tuple[str, ...]) -> list[int]:
        """Return corpus start positions where ``ngram`` occurs (may be empty)."""
        return self.ngram_index.get(ngram, [])


# Default n-gram width for seeding.  3 is a good balance: long enough to be
# reasonably distinctive, short enough that ASR errors rarely break every
# n-gram in a recitation run.
DEFAULT_NGRAM_N = 3


@lru_cache(maxsize=2)
def load_corpus(ngram_n: int = DEFAULT_NGRAM_N) -> Corpus:
    """Build (and cache) the flat Quran corpus with its seed index.

    Cached because building touches all 6,236 verses; subsequent calls in
    the same process are free.

    Args:
        ngram_n: width of the seeding n-gram index.

    Returns:
        A :class:`Corpus`.

    Raises:
        ImportError: if :mod:`pyquran` is not installed.
    """
    try:
        import pyquran as pq
    except ImportError as e:  # pragma: no cover - environment dependent
        raise ImportError(
            "pyquran is required to build the Quran corpus. "
            "Install it with `pip install pyquran`."
        ) from e

    tokens: list[CorpusToken] = []
    verse_text: dict[tuple[int, int], str] = {}

    for surah in range(1, 115):
        verses = pq.quran.get_sura(surah)
        for ai, raw in enumerate(verses, start=1):
            verse_text[(surah, ai)] = raw
            norm = normalize_arabic(raw)
            for wi, w in enumerate(norm.split()):
                if w:
                    tokens.append(CorpusToken(w, surah, ai, wi))

    ngram_index = _build_ngram_index(tokens, ngram_n)
    return Corpus(tokens, verse_text, ngram_index, ngram_n)


def _build_ngram_index(
    tokens: list[CorpusToken], n: int
) -> dict[tuple[str, ...], list[int]]:
    """Map every length-``n`` token window to the corpus positions it starts at."""
    index: dict[tuple[str, ...], list[int]] = {}
    if len(tokens) < n:
        return index
    norms = [t.norm for t in tokens]
    for i in range(len(norms) - n + 1):
        key = tuple(norms[i : i + n])
        index.setdefault(key, []).append(i)
    return index


def verse_word_count(corpus: Corpus, surah: int, ayah: int) -> int:
    """Number of (normalized) words in a given ayah."""
    text = corpus.verse_text.get((surah, ayah), "")
    return len(normalize_arabic(text).split())


@lru_cache(maxsize=1)
def _ayah_offsets() -> tuple[int, ...]:
    """Cumulative ayah count before each surah (index = surah number)."""
    import pyquran as pq

    offsets = [0, 0]
    for surah in range(1, 115):
        offsets.append(offsets[-1] + len(pq.quran.get_sura(surah)))
    return tuple(offsets)


def ayah_order(surah: int, ayah: int) -> int:
    """Position of an ayah in mushaf order (1:1 -> 1, 114:6 -> 6236)."""
    return _ayah_offsets()[surah] + ayah
