"""
Stage 3b: Word-Level Alignment (Whisper → Canonical Quran)

Aligns Whisper's imperfect word-level timestamps to the canonical Quran
word list for each ayah using Dynamic Time Warping (DTW).

Whisper produces stripped/approximate Arabic without diacritics. The canonical
Quran text (from PyQuran) has full diacritics and proper word divisions.
DTW finds the optimal mapping between the two sequences so each canonical
word receives accurate (start_ms, end_ms) timestamps.

Input:  - whisper_words: list of {word, start, end, probability} dicts
        - canonical_words: list of canonical Arabic word strings (with diacritics)
Output: list of AlignedWord with canonical text + transferred timestamps
"""

import re
from dataclasses import dataclass, field


# ─── Constants ──────────────────────────────────────────────────────

# Minimum Levenshtein similarity for a word pair to be considered a match
MIN_WORD_SIMILARITY = 0.40

# Maximum cost value in the DTW distance matrix (for unmatched pairs)
MAX_DTW_COST = 1.0


# ─── Data model ─────────────────────────────────────────────────────


@dataclass
class AlignedWord:
    """A canonical Quran word with timing transferred from Whisper."""

    text: str  # canonical Arabic with diacritics
    start_ms: int  # start timestamp in ms (absolute)
    end_ms: int  # end timestamp in ms (absolute)
    confidence: float  # alignment confidence (0.0–1.0)
    whisper_indices: list[int] = field(default_factory=list)  # which Whisper words mapped here

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "start_ms": self.start_ms,
            "end_ms": self.end_ms,
            "confidence": round(self.confidence, 3),
            "whisper_indices": self.whisper_indices,
        }


# ─── Arabic normalization ──────────────────────────────────────────


def _normalize_arabic(text: str) -> str:
    """Strip diacritics and normalize common Arabic character variations."""
    # Remove tatweel (kashida, U+0640)
    text = text.replace("\u0640", "")
    # Remove tashkeel (diacritical marks) and superscript alef
    text = re.sub(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]", "", text)
    # Normalize alef variations to plain alef
    text = re.sub(r"[إأآٱ]", "ا", text)
    # Normalize taa marbuta to haa
    text = text.replace("ة", "ه")
    # Normalize alef maqsura to yaa
    text = text.replace("ى", "ي")
    # Collapse whitespace
    text = re.sub(r"\s+", " ", text).strip()
    return text


# ─── Similarity ─────────────────────────────────────────────────────


def _word_similarity(word_a: str, word_b: str) -> float:
    """
    Compute normalized Levenshtein similarity between two Arabic words.

    Both words are normalized (diacritics stripped) before comparison.

    Returns:
        Similarity score 0.0–1.0.
    """
    import Levenshtein

    norm_a = _normalize_arabic(word_a)
    norm_b = _normalize_arabic(word_b)

    if not norm_a or not norm_b:
        return 0.0

    return Levenshtein.ratio(norm_a, norm_b)


def _build_cost_matrix(
    whisper_words: list[str],
    canonical_words: list[str],
) -> list[list[float]]:
    """
    Build a cost matrix for DTW alignment.

    cost[i][j] = 1.0 - similarity(whisper_words[i], canonical_words[j])

    Lower cost = better match.
    """
    n = len(whisper_words)
    m = len(canonical_words)
    cost = []

    for i in range(n):
        row = []
        for j in range(m):
            sim = _word_similarity(whisper_words[i], canonical_words[j])
            row.append(MAX_DTW_COST - sim)
        cost.append(row)

    return cost


# ─── DTW alignment ──────────────────────────────────────────────────


def _dtw_align(
    whisper_texts: list[str],
    canonical_texts: list[str],
) -> list[tuple[int, int]]:
    """
    Compute DTW alignment path between Whisper words and canonical words.

    Returns:
        List of (whisper_index, canonical_index) pairs representing the
        optimal alignment path.
    """
    from dtw import dtw
    import numpy as np

    if not whisper_texts or not canonical_texts:
        return []

    # Build the cost matrix
    cost_matrix = _build_cost_matrix(whisper_texts, canonical_texts)
    cost_array = np.array(cost_matrix)

    # Run DTW
    alignment = dtw(cost_array)

    # Extract the alignment path
    path = list(zip(alignment.index1.tolist(), alignment.index2.tolist()))
    return path


def _group_path_by_canonical(
    path: list[tuple[int, int]],
    num_canonical: int,
) -> list[list[int]]:
    """
    Group the DTW path by canonical word index.

    Returns:
        For each canonical word index, a list of the Whisper word indices
        that were aligned to it.
    """
    groups: list[list[int]] = [[] for _ in range(num_canonical)]

    for whisper_idx, canonical_idx in path:
        if whisper_idx not in groups[canonical_idx]:
            groups[canonical_idx].append(whisper_idx)

    return groups


# ─── Main alignment function ────────────────────────────────────────


def align_words(
    whisper_words: list[dict],
    canonical_words: list[str],
) -> list[AlignedWord]:
    """
    Align Whisper word timestamps to canonical Quran words using DTW.

    Takes imperfect Whisper output and maps each canonical Quran word
    to the corresponding Whisper word(s), transferring timing information.

    Args:
        whisper_words: List of dicts with {word, start, end, probability}.
                       Times are in seconds (absolute).
        canonical_words: List of canonical Arabic word strings (with diacritics).

    Returns:
        List of AlignedWord objects, one per canonical word, each with
        start_ms/end_ms timestamps transferred from the matching Whisper words.
    """
    if not whisper_words or not canonical_words:
        return []

    # Extract text from whisper word dicts
    whisper_texts = [w.get("word", "") for w in whisper_words]

    # Run DTW alignment
    path = _dtw_align(whisper_texts, [_normalize_arabic(c) for c in canonical_words])

    if not path:
        # Fallback: evenly distribute timestamps across canonical words
        return _fallback_even_distribution(whisper_words, canonical_words)

    # Group whisper indices by canonical word
    groups = _group_path_by_canonical(path, len(canonical_words))

    # Build aligned words with transferred timestamps
    aligned = []

    for canon_idx, whisper_indices in enumerate(groups):
        canonical_text = canonical_words[canon_idx]

        if whisper_indices:
            # Transfer timestamps from the mapped Whisper words
            start_s = min(whisper_words[wi]["start"] for wi in whisper_indices)
            end_s = max(whisper_words[wi]["end"] for wi in whisper_indices)

            # Confidence = average similarity of mapped words
            sims = [
                _word_similarity(whisper_texts[wi], canonical_text)
                for wi in whisper_indices
            ]
            confidence = sum(sims) / len(sims)

            aligned.append(
                AlignedWord(
                    text=canonical_text,
                    start_ms=int(start_s * 1000),
                    end_ms=int(end_s * 1000),
                    confidence=confidence,
                    whisper_indices=whisper_indices,
                )
            )
        else:
            # No Whisper words mapped — interpolate from neighbors
            aligned.append(
                AlignedWord(
                    text=canonical_text,
                    start_ms=0,
                    end_ms=0,
                    confidence=0.0,
                    whisper_indices=[],
                )
            )

    # Fix any gaps: interpolate timestamps for unmapped canonical words
    _interpolate_gaps(aligned)

    return aligned


def _fallback_even_distribution(
    whisper_words: list[dict],
    canonical_words: list[str],
) -> list[AlignedWord]:
    """
    Fallback when DTW fails: evenly distribute the full time range
    across canonical words.
    """
    if not whisper_words:
        return [
            AlignedWord(text=c, start_ms=0, end_ms=0, confidence=0.0)
            for c in canonical_words
        ]

    total_start_s = whisper_words[0]["start"]
    total_end_s = whisper_words[-1]["end"]
    total_duration = total_end_s - total_start_s

    if total_duration <= 0:
        total_duration = 0.001

    word_duration = total_duration / len(canonical_words)

    aligned = []
    for i, canon_text in enumerate(canonical_words):
        start_s = total_start_s + i * word_duration
        end_s = start_s + word_duration
        aligned.append(
            AlignedWord(
                text=canon_text,
                start_ms=int(start_s * 1000),
                end_ms=int(end_s * 1000),
                confidence=0.0,
            )
        )

    return aligned


def _interpolate_gaps(aligned: list[AlignedWord]) -> None:
    """
    Fill in timestamps for any canonical words that had no Whisper mapping.

    Uses linear interpolation between the nearest mapped neighbors.
    Modifies the list in place.
    """
    n = len(aligned)
    if n == 0:
        return

    # Find indices with valid timestamps
    valid = [i for i in range(n) if aligned[i].whisper_indices]

    if not valid:
        return

    # Fill gaps before the first valid word
    if valid[0] > 0:
        first = aligned[valid[0]]
        for i in range(valid[0]):
            proportion = i / valid[0]
            aligned[i].start_ms = int(first.start_ms * proportion)
            aligned[i].end_ms = aligned[i + 1].start_ms if i + 1 < valid[0] else first.start_ms

    # Fill gaps between valid words
    for vi in range(len(valid) - 1):
        left_idx = valid[vi]
        right_idx = valid[vi + 1]
        gap_size = right_idx - left_idx

        if gap_size <= 1:
            continue

        left_end = aligned[left_idx].end_ms
        right_start = aligned[right_idx].start_ms
        gap_duration = right_start - left_end

        for offset in range(1, gap_size):
            proportion = offset / gap_size
            start = int(left_end + gap_duration * (offset - 1) / (gap_size - 1))
            end = int(left_end + gap_duration * offset / (gap_size - 1))
            aligned[left_idx + offset].start_ms = start
            aligned[left_idx + offset].end_ms = end

    # Fill gaps after the last valid word
    if valid[-1] < n - 1:
        last = aligned[valid[-1]]
        remaining = n - valid[-1] - 1
        avg_duration = (last.end_ms - last.start_ms) if last.end_ms > last.start_ms else 200
        for offset in range(1, remaining + 1):
            aligned[valid[-1] + offset].start_ms = last.end_ms + (offset - 1) * avg_duration
            aligned[valid[-1] + offset].end_ms = last.end_ms + offset * avg_duration


# ─── Batch alignment for ayah boundaries ────────────────────────────


def align_ayah_words(
    ayah_boundary: dict,
    canonical_words: list[str],
) -> list[dict]:
    """
    Align Whisper words from an ayah boundary to the canonical word list.

    Convenience wrapper that takes an ayah boundary dict (from ayah_detector)
    and returns a list of aligned word dicts.

    Args:
        ayah_boundary: Dict with 'words' key containing Whisper word dicts.
        canonical_words: List of canonical Arabic words for this ayah.

    Returns:
        List of aligned word dicts with {text, start_ms, end_ms, confidence}.
    """
    whisper_words = ayah_boundary.get("words", [])
    aligned = align_words(whisper_words, canonical_words)
    return [aw.to_dict() for aw in aligned]
