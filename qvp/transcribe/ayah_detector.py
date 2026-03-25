"""
Stage 3a: Ayah Boundary Detection

Fuzzy-matches Whisper transcription text against the PyQuran database
(6,236 verses) to identify which ayahs are being recited and where
their boundaries fall in time.

Uses constraint propagation: once a surah is identified, subsequent
matches are constrained to consecutive ayahs within that surah.
Handles backward gap filling (missed ayahs) and forward consecutive
matching (repeated phrases like in Surah Ar-Rahman).

Input:  list of classified segment dicts from Stage 2a (recitation segments
        with text and word-level timestamps)
Output: list of ayah boundary dicts with {surah, ayah, start_ms, end_ms,
        confidence, words, segment_ids}
        Saved as ayah_boundaries.json
"""

import json
import logging
import os
from dataclasses import dataclass, field

from qvp.quran.text_utils import normalize_arabic
from qvp.quran.verse_index import get_verse_index

logger = logging.getLogger(__name__)


# ─── Constants ──────────────────────────────────────────────────────

# Minimum similarity ratio (Levenshtein) to consider a match
MIN_MATCH_RATIO = 0.45

# Minimum similarity ratio for surah identification (initial detection)
MIN_SURAH_ID_RATIO = 0.50

# Number of top ayah candidates to consider when identifying surah
SURAH_ID_TOP_N = 5

# Confidence thresholds
HIGH_CONFIDENCE = 0.80
LOW_CONFIDENCE = 0.60

# Maximum number of ayahs to skip when looking for next match
MAX_AYAH_GAP = 5

# Maximum range for broad fallback search (prevents distant false positives)
MAX_BROAD_GAP = 20

# Minimum similarity ratio for broad fallback matches (stricter than narrow)
MIN_BROAD_MATCH_RATIO = 0.50

# Stop processing after this many consecutive unmatched segments
MAX_CONSECUTIVE_MISSES = 20

# Maximum consecutive ayahs a single segment can span (for multi-ayah detection)
MAX_MULTI_AYAH_SPAN = 30

# Very short ayahs (like الم, حم, يس, etc.) are false-positive magnets
# because almost any text fuzzy-matches a 3-character string.
# Require the segment to be at most this many times longer than the ayah.
SHORT_AYAH_THRESHOLD = 10  # normalized chars below which an ayah is "short"
SHORT_AYAH_MAX_LENGTH_RATIO = 3  # segment must be <= 3x the ayah length

# Minimum segment duration (ms) for ayah matching.  Short segments are
# typically prayer movements (takbeer, ruku, sujood) where Whisper
# hallucinates Arabic text.  They waste match attempts and trigger
# consecutive-miss stops before real recitation segments are reached.
MIN_SEGMENT_DURATION_MS = 5000  # 5 seconds

# Normalized character count above which a segment is "long" (mega-segment).
# Long segments need head-based matching to find the correct starting ayah.
# Set low enough to cover Fatiha (~150-180 chars) as well as Baqarah mega-segments.
LONG_SEGMENT_CHAR_THRESHOLD = 100

# Number of surahs in the Quran
TOTAL_SURAHS = 114


# ─── Data model ─────────────────────────────────────────────────────


@dataclass
class AyahBoundary:
    """A detected ayah boundary with timing information."""

    surah: int  # 1-based surah number
    ayah: int  # 1-based ayah number
    start_ms: int  # start timestamp in ms (absolute)
    end_ms: int  # end timestamp in ms (absolute)
    confidence: float  # match confidence 0.0–1.0
    words: list[dict] = field(default_factory=list)  # word timings within this ayah
    segment_ids: list[int] = field(default_factory=list)  # contributing segment IDs

    def to_dict(self) -> dict:
        return {
            "surah": self.surah,
            "ayah": self.ayah,
            "start_ms": self.start_ms,
            "end_ms": self.end_ms,
            "confidence": round(self.confidence, 3),
            "words": self.words,
            "segment_ids": self.segment_ids,
        }


# ─── Arabic normalization ──────────────────────────────────────────


def _normalize_arabic(text: str) -> str:
    """Strip diacritics and normalize common Arabic character variations.

    Delegates to the shared ``normalize_arabic`` in ``qvp.quran.text_utils``.
    """
    return normalize_arabic(text)


# ─── Quran database access ─────────────────────────────────────────
# Uses the pre-indexed verse database for fast lookups with
# pre-computed normalized text (avoids re-normalizing on every call).


def _get_surah_text(surah_num: int) -> list[str]:
    """
    Get all ayahs for a surah from the verse index.

    Args:
        surah_num: 1-based surah number (1–114).

    Returns:
        List of ayah texts (0-indexed: index 0 = ayah 1).
    """
    idx = get_verse_index()
    return [v.raw_text for v in idx.get_surah_verses(surah_num)]


def _get_ayah_text(surah_num: int, ayah_num: int) -> str:
    """
    Get a specific ayah text from the verse index.

    Args:
        surah_num: 1-based surah number.
        ayah_num: 1-based ayah number.

    Returns:
        The ayah text string.
    """
    idx = get_verse_index()
    entry = idx.get_verse(surah_num, ayah_num)
    return entry.raw_text if entry else ""


def _get_verse_count(surah_num: int) -> int:
    """Get the number of ayahs in a surah."""
    idx = get_verse_index()
    return idx.get_verse_count(surah_num)


def _get_surah_name(surah_num: int) -> str:
    """Get the Arabic name of a surah."""
    from qvp.quran.api import get_surah_name
    return get_surah_name(surah_num)


# ─── Fuzzy matching ────────────────────────────────────────────────


def _similarity(text_a: str, text_b: str) -> float:
    """
    Compute normalized similarity between two Arabic texts.

    Both texts are normalized before comparison. Uses rapidfuzz
    (C++ backed) for ~2-10x faster Levenshtein ratio.
    """
    from rapidfuzz.fuzz import ratio as fuzz_ratio

    norm_a = _normalize_arabic(text_a)
    norm_b = _normalize_arabic(text_b)

    if not norm_a or not norm_b:
        return 0.0

    # rapidfuzz returns 0-100, convert to 0.0-1.0
    return fuzz_ratio(norm_a, norm_b) / 100.0


def _partial_similarity(whisper_text: str, ayah_text: str) -> float:
    """
    Compute how well the whisper_text matches a portion or all of ayah_text.

    Uses rapidfuzz's ``partial_ratio`` which natively implements optimal
    sliding-window matching in C++, replacing the manual Python loop.
    Handles both directions (shorter text slides across longer text).

    Returns:
        Similarity score 0.0–1.0.
    """
    from rapidfuzz.fuzz import partial_ratio, ratio as fuzz_ratio

    norm_w = _normalize_arabic(whisper_text)
    norm_a = _normalize_arabic(ayah_text)

    if not norm_w or not norm_a:
        return 0.0

    # rapidfuzz partial_ratio automatically slides the shorter string
    # across the longer one and returns the best window match.
    # This replaces the manual O(n) sliding window loop.
    return partial_ratio(norm_w, norm_a) / 100.0


def match_ayah(
    whisper_text: str,
    surah_num: int,
    start_ayah: int = 1,
    end_ayah: int | None = None,
) -> tuple[int, float]:
    """
    Find the best matching ayah within a surah range.

    Args:
        whisper_text: Transcribed text from Whisper.
        surah_num: Surah to search in.
        start_ayah: First ayah to consider (1-based, inclusive).
        end_ayah: Last ayah to consider (1-based, inclusive). None = all.

    Returns:
        (best_ayah_number, confidence) — 1-based ayah number and score.
        Returns (0, 0.0) if no match found above threshold.
    """
    idx = get_verse_index()
    verse_count = idx.get_verse_count(surah_num)
    if end_ayah is None:
        end_ayah = verse_count
    end_ayah = min(end_ayah, verse_count)

    best_ayah = 0
    best_score = 0.0
    norm_whisper = _normalize_arabic(whisper_text)

    # Use pre-indexed verses (already normalized) instead of re-normalizing each time
    candidates = idx.find_candidates_in_range(surah_num, start_ayah, end_ayah)

    for entry in candidates:
        # Guard against false positives from very short ayahs (e.g. الم, حم, يس).
        if (
            entry.norm_length < SHORT_AYAH_THRESHOLD
            and len(norm_whisper) > entry.norm_length * SHORT_AYAH_MAX_LENGTH_RATIO
        ):
            continue

        score = _partial_similarity(whisper_text, entry.raw_text)
        if score > best_score:
            best_score = score
            best_ayah = entry.ayah

    return best_ayah, best_score


def _match_segment_head(
    seg_text: str,
    surah_num: int,
    start_ayah: int,
    end_ayah: int | None = None,
) -> tuple[int, float]:
    """
    Find the starting ayah by matching candidates against the beginning
    of a long segment's text.

    For each candidate ayah, compares it against a head slice of the
    segment (proportional to the ayah's length) using full Levenshtein
    similarity.  This ensures the ayah that actually *starts* the
    segment wins, rather than a short ayah that happens to be a perfect
    substring somewhere in the middle.

    Returns:
        (best_ayah_number, confidence) — 1-based ayah number and score.
    """
    idx = get_verse_index()
    verse_count = idx.get_verse_count(surah_num)
    if end_ayah is None:
        end_ayah = verse_count
    end_ayah = min(end_ayah, verse_count)

    norm_seg = _normalize_arabic(seg_text)
    seg_len = len(seg_text)
    norm_len = max(len(norm_seg), 1)

    best_ayah = 0
    best_score = 0.0

    # Use pre-indexed verses (already normalized)
    candidates = idx.find_candidates_in_range(surah_num, start_ayah, end_ayah)

    for entry in candidates:
        # Same short-ayah guard as match_ayah
        if (
            entry.norm_length < SHORT_AYAH_THRESHOLD
            and norm_len > entry.norm_length * SHORT_AYAH_MAX_LENGTH_RATIO
        ):
            continue

        # Compare ayah against a head of the segment proportional to
        # ~2x the ayah length.  This gives the ayah enough context
        # without drowning the score in unrelated trailing text.
        head_norm_len = min(entry.norm_length * 2, norm_len)
        head_char_len = int(head_norm_len * seg_len / norm_len)
        head = seg_text[:head_char_len]

        score = _similarity(head, entry.raw_text)
        if score > best_score:
            best_score = score
            best_ayah = entry.ayah

    return best_ayah, best_score


# ─── Surah identification ──────────────────────────────────────────


def identify_surah(
    whisper_text: str,
    candidate_surahs: list[int] | None = None,
) -> list[tuple[int, int, float]]:
    """
    Identify which surah and ayah best matches the Whisper text.

    Uses n-gram pre-filtering to narrow candidates from 6,236 verses
    down to ~50-100 before running expensive partial similarity scoring.
    Falls back to per-surah search when candidate_surahs is specified.

    Args:
        whisper_text: Transcribed text from one or more segments.
        candidate_surahs: List of surah numbers to search. None = all.

    Returns:
        List of (surah, ayah, confidence) tuples, sorted by confidence desc.
    """
    if candidate_surahs is not None:
        # Specific surahs requested — search each one directly
        results = []
        for surah_num in candidate_surahs:
            best_ayah, best_score = match_ayah(whisper_text, surah_num)
            if best_score >= MIN_SURAH_ID_RATIO:
                results.append((surah_num, best_ayah, best_score))
        results.sort(key=lambda x: x[2], reverse=True)
        return results[:SURAH_ID_TOP_N]

    # N-gram pre-filtering: find candidate verses across all surahs
    idx = get_verse_index()
    candidates = idx.find_candidates(whisper_text, max_candidates=150)
    norm_whisper = _normalize_arabic(whisper_text)

    results = []
    seen_surahs: dict[int, tuple[int, float]] = {}  # surah → (best_ayah, best_score)

    for entry in candidates:
        # Short-ayah guard
        if (
            entry.norm_length < SHORT_AYAH_THRESHOLD
            and len(norm_whisper) > entry.norm_length * SHORT_AYAH_MAX_LENGTH_RATIO
        ):
            continue

        score = _partial_similarity(whisper_text, entry.raw_text)

        if score >= MIN_SURAH_ID_RATIO:
            prev = seen_surahs.get(entry.surah)
            if prev is None or score > prev[1]:
                seen_surahs[entry.surah] = (entry.ayah, score)

    results = [(s, a, sc) for s, (a, sc) in seen_surahs.items()]
    results.sort(key=lambda x: x[2], reverse=True)
    return results[:SURAH_ID_TOP_N]


# ─── Constraint propagation ────────────────────────────────────────


def _extract_recitation_segments(classified: list[dict]) -> list[dict]:
    """Filter to only recitation segments that should be kept."""
    kept = [
        seg
        for seg in classified
        if seg.get("type") == "recitation" and seg.get("keep", False)
    ]
    skipped = sum(
        1 for seg in classified
        if seg.get("type") == "recitation" and not seg.get("keep", False)
    )
    logger.debug(
        "Recitation segments: %d kept, %d skipped (keep=False)",
        len(kept), skipped,
    )
    return kept


def _get_segment_text(segment: dict) -> str:
    """Extract text from a classified segment."""
    return segment.get("text", "")


def _get_segment_words(segment: dict) -> list[dict]:
    """Extract word timing dicts from a classified segment."""
    return segment.get("words", [])


def _words_in_time_range(
    words: list[dict], start_ms: int, end_ms: int
) -> list[dict]:
    """Filter words that fall within a time range."""
    return [
        w
        for w in words
        if w.get("start", 0) * 1000 >= start_ms - 50
        and w.get("end", 0) * 1000 <= end_ms + 50
    ]


def detect_ayahs_in_segments(
    recitation_segments: list[dict],
    surah_num: int,
    start_ayah: int = 1,
) -> list[AyahBoundary]:
    """
    Detect ayah boundaries within recitation segments for a known surah.

    Uses constraint propagation: processes segments sequentially,
    matching each against consecutive ayahs. Once an ayah is matched,
    the next segment is constrained to match the next ayah or a small
    gap ahead.

    Args:
        recitation_segments: List of recitation segment dicts (with text, words).
        surah_num: The surah being recited (1-based).
        start_ayah: The first ayah to look for (1-based).

    Returns:
        List of AyahBoundary objects.
    """
    verse_count = _get_verse_count(surah_num)
    boundaries = []
    current_ayah = start_ayah
    consecutive_misses = 0

    for seg in recitation_segments:
        if current_ayah > verse_count:
            break

        seg_text = _get_segment_text(seg)
        if not seg_text.strip():
            continue

        seg_words = _get_segment_words(seg)
        seg_start = seg["start_ms"]
        seg_end = seg["end_ms"]
        seg_id = seg["id"]
        seg_duration = seg.get("duration_ms", seg_end - seg_start)

        # Skip short segments — they are typically prayer movements
        # (takbeer, ruku, sujood) where Whisper hallucinates Arabic text
        if seg_duration < MIN_SEGMENT_DURATION_MS:
            continue

        # For long segments (mega-segments with many ayahs), find the
        # starting ayah by matching against the beginning of the text.
        # Standard partial similarity fails because short ayahs get
        # perfect window matches anywhere in the text.
        norm_seg_text = _normalize_arabic(seg_text)
        is_long = len(norm_seg_text) > LONG_SEGMENT_CHAR_THRESHOLD

        search_end = min(current_ayah + MAX_AYAH_GAP, verse_count)
        if is_long:
            best_ayah, best_score = _match_segment_head(
                seg_text, surah_num, current_ayah, search_end
            )
        else:
            best_ayah, best_score = match_ayah(
                seg_text, surah_num, current_ayah, search_end
            )

        if best_score < MIN_MATCH_RATIO:
            # Try a broader search in case we skipped ahead (capped range)
            broad_end = min(current_ayah + MAX_BROAD_GAP, verse_count)
            if is_long:
                best_ayah, best_score = _match_segment_head(
                    seg_text, surah_num, current_ayah, broad_end
                )
            else:
                best_ayah, best_score = match_ayah(
                    seg_text, surah_num, current_ayah, broad_end
                )

        if best_score < MIN_BROAD_MATCH_RATIO:
            consecutive_misses += 1
            logger.debug(
                "Seg %d: no match (best=%.3f for ayah %d, misses=%d/%d)",
                seg_id, best_score, best_ayah, consecutive_misses,
                MAX_CONSECUTIVE_MISSES,
            )
            snippet = seg_text[:60].replace("\n", " ")
            print(f"    [skip] seg {seg_id}: no match (best={best_score:.2f} for ayah {best_ayah}) '{snippet}...'")
            if consecutive_misses >= MAX_CONSECUTIVE_MISSES:
                logger.debug("Stopping: %d consecutive misses reached", MAX_CONSECUTIVE_MISSES)
                print(f"  -> Stopping: {MAX_CONSECUTIVE_MISSES} consecutive misses")
                break
            continue

        consecutive_misses = 0  # reset on successful match
        logger.debug(
            "Seg %d: matched ayah %d (score=%.3f)",
            seg_id, best_ayah, best_score,
        )

        # Check if this segment spans multiple ayahs
        multi_ayah = _detect_multi_ayah_segment(
            seg_text, surah_num, best_ayah, verse_count
        )

        if multi_ayah:
            # Split segment into multiple ayah boundaries
            word_boundaries = _split_segment_by_ayahs(
                seg, multi_ayah, surah_num
            )
            boundaries.extend(word_boundaries)
            current_ayah = multi_ayah[-1] + 1
        else:
            boundary = AyahBoundary(
                surah=surah_num,
                ayah=best_ayah,
                start_ms=seg_start,
                end_ms=seg_end,
                confidence=best_score,
                words=seg_words,
                segment_ids=[seg_id],
            )
            boundaries.append(boundary)
            current_ayah = best_ayah + 1

    return boundaries


def _detect_multi_ayah_segment(
    seg_text: str,
    surah_num: int,
    first_ayah: int,
    verse_count: int,
) -> list[int]:
    """
    Detect if a segment contains multiple consecutive ayahs.

    Uses full Levenshtein similarity (not partial/windowed) so that
    concatenating more ayahs genuinely improves coverage and score.
    Stops when adding more ayahs causes the combined text to overshoot
    the segment length or the score stops improving.

    Returns:
        List of ayah numbers if multi-ayah detected, empty list otherwise.
    """
    first_text = _get_ayah_text(surah_num, first_ayah)

    norm_seg = _normalize_arabic(seg_text)
    norm_first = _normalize_arabic(first_text)

    # Only check for multi-ayah if the segment is significantly longer
    # than the first ayah text
    if len(norm_seg) < len(norm_first) * 1.5:
        return []

    # Use FULL similarity (not partial) to reward coverage
    ayahs = [first_ayah]
    combined_text = first_text
    best_score = _similarity(seg_text, first_text)

    for next_ayah in range(first_ayah + 1, min(first_ayah + MAX_MULTI_AYAH_SPAN, verse_count + 1)):
        next_text = _get_ayah_text(surah_num, next_ayah)
        new_combined = combined_text + " " + next_text
        norm_combined = _normalize_arabic(new_combined)

        # Stop if combined text significantly exceeds segment text
        if len(norm_combined) > len(norm_seg) * 1.3:
            break

        new_score = _similarity(seg_text, new_combined)

        if new_score > best_score:
            ayahs.append(next_ayah)
            combined_text = new_combined
            best_score = new_score
        else:
            break

    # Prepend short "letter" ayahs (الم, حم, يس, etc.) that were
    # skipped by the short-ayah guard.  These are always recited as the
    # first ayah of a surah and are present in the audio even though
    # they can't be reliably fuzzy-matched against the transcript.
    while ayahs and ayahs[0] > 1:
        prev = ayahs[0] - 1
        prev_text = _get_ayah_text(surah_num, prev)
        norm_prev = _normalize_arabic(prev_text)
        if len(norm_prev) < SHORT_AYAH_THRESHOLD:
            ayahs.insert(0, prev)
        else:
            break

    return ayahs if len(ayahs) > 1 else []


def _split_segment_by_ayahs(
    segment: dict,
    ayah_numbers: list[int],
    surah_num: int,
) -> list[AyahBoundary]:
    """
    Split a multi-ayah segment into individual ayah boundaries.

    Uses word timings to estimate where each ayah boundary falls
    within the segment, proportional to ayah text lengths.
    """
    seg_words = _get_segment_words(segment)
    seg_start = segment["start_ms"]
    seg_end = segment["end_ms"]
    seg_id = segment["id"]
    seg_text = _get_segment_text(segment)

    # Get normalized length of each ayah to estimate proportions
    ayah_lengths = []
    for ayah_num in ayah_numbers:
        ayah_text = _get_ayah_text(surah_num, ayah_num)
        ayah_lengths.append(len(_normalize_arabic(ayah_text)))

    total_len = sum(ayah_lengths)
    if total_len == 0:
        total_len = 1

    # Calculate time proportions
    seg_duration = seg_end - seg_start
    boundaries = []
    cursor_ms = seg_start

    for i, ayah_num in enumerate(ayah_numbers):
        proportion = ayah_lengths[i] / total_len
        ayah_duration = int(seg_duration * proportion)

        ayah_start = cursor_ms
        if i == len(ayah_numbers) - 1:
            ayah_end = seg_end  # Last ayah gets remaining time
        else:
            ayah_end = cursor_ms + ayah_duration

        # Get words in this time range
        ayah_words = _words_in_time_range(seg_words, ayah_start, ayah_end)

        ayah_text = _get_ayah_text(surah_num, ayah_num)
        confidence = _partial_similarity(seg_text, ayah_text)

        boundaries.append(
            AyahBoundary(
                surah=surah_num,
                ayah=ayah_num,
                start_ms=ayah_start,
                end_ms=ayah_end,
                confidence=confidence,
                words=ayah_words,
                segment_ids=[seg_id],
            )
        )
        cursor_ms = ayah_end

    return boundaries


# ─── Auto-detect surah from segments ───────────────────────────────


def auto_detect_surah(
    recitation_segments: list[dict],
) -> list[tuple[int, int, float]]:
    """
    Auto-detect which surah is being recited from the recitation segments.

    Concatenates the first few segments' text and searches all 114 surahs.

    Args:
        recitation_segments: Recitation segment dicts.

    Returns:
        Top surah matches as (surah, start_ayah, confidence) tuples.
    """
    # Use the LONGEST recitation segments for identification, not the first
    # few.  Short segments are often Whisper hallucinations from prayer
    # movements (takbeer, ruku, sujood) and produce garbage matches.
    by_duration = sorted(
        recitation_segments,
        key=lambda s: s.get("duration_ms", s["end_ms"] - s["start_ms"]),
        reverse=True,
    )
    texts = []
    for seg in by_duration:
        text = _get_segment_text(seg)
        if text.strip():
            texts.append(text)
        if len(texts) >= 3:
            break

    if not texts:
        return []

    combined = " ".join(texts)
    logger.debug("auto_detect_surah combined text: '%.120s...'", combined)
    matches = identify_surah(combined)
    for surah, ayah, score in matches:
        logger.debug(
            "  candidate: surah %d (%s) ayah %d score=%.3f",
            surah, _get_surah_name(surah), ayah, score,
        )
    return matches


# ─── Manual surah configuration ────────────────────────────────────


def _parse_manual_surahs(config: dict) -> list[dict]:
    """
    Parse the surahs_recited config for manual surah specification.

    Config format:
        surahs_recited:
          rakat_1: { surah: 2, start_ayah: 1, end_ayah: 20 }
          rakat_2: { surah: 2, start_ayah: 21, end_ayah: 40 }

    Returns:
        List of {surah, start_ayah, end_ayah} dicts.
    """
    surahs_recited = config.get("surahs_recited", {})
    if not surahs_recited:
        return []

    result = []
    for key in sorted(surahs_recited.keys()):
        entry = surahs_recited[key]
        result.append(
            {
                "surah": entry["surah"],
                "start_ayah": entry.get("start_ayah", 1),
                "end_ayah": entry.get("end_ayah", _get_verse_count(entry["surah"])),
            }
        )
    return result


# ─── Fatiha filtering ──────────────────────────────────────────────


def _is_fatiha_segment(seg_text: str) -> bool:
    """Check if a segment's text looks like Al-Fatiha."""
    from qvp.transcribe.rakat_detector import is_fatiha

    return is_fatiha(seg_text)


def _filter_non_fatiha_recitations(
    recitation_segments: list[dict],
) -> list[dict]:
    """
    Filter out Al-Fatiha segments, keeping only surah recitation segments.

    Al-Fatiha is recited in every rakat and is handled separately by the
    rakat detector — we don't want to match it against surahs here.

    A length guard prevents long segments from being misclassified as
    Fatiha even if they contain overlapping phrases.
    """
    # Typical Fatiha is short — segments much longer than this are likely
    # from other surahs that happen to share some phrases with Fatiha.
    MAX_FATIHA_NORM_LEN = 200

    result = []
    for i, seg in enumerate(recitation_segments):
        seg_text = _get_segment_text(seg)
        norm_text = _normalize_arabic(seg_text)
        if _is_fatiha_segment(seg_text) and len(norm_text) <= MAX_FATIHA_NORM_LEN:
            snippet = seg_text[:60].replace("\n", " ")
            logger.debug(
                "Fatiha filter: removed segment %d (len=%d) — '%.60s...'",
                i, len(norm_text), snippet,
            )
        else:
            result.append(seg)
    return result


# ─── Entry point ────────────────────────────────────────────────────


def detect_ayahs(config: dict, classified: list[dict]) -> list[dict]:
    """
    Main entry point for Stage 3a. Called by pipeline.py.

    Detects ayah boundaries from classified segments by fuzzy-matching
    against the PyQuran database. Supports both auto-detection and
    manual surah specification.

    Args:
        config: Full pipeline config dict.
        classified: List of classified segment dicts from Stage 2a.

    Returns:
        List of ayah boundary dicts.
    """
    print("  Detecting ayah boundaries...")

    # Print classification breakdown for diagnostics
    type_counts: dict[str, int] = {}
    for seg in classified:
        t = seg.get("type", "unknown")
        type_counts[t] = type_counts.get(t, 0) + 1
    print(
        f"  Input: {len(classified)} total segments — "
        + ", ".join(f"{count} {t}" for t, count in sorted(type_counts.items()))
    )

    recitation_segments = _extract_recitation_segments(classified)
    print(f"  -> {len(recitation_segments)} recitation segments to process")

    # Filter out Al-Fatiha segments (keep them for separate detection)
    surah_segments = _filter_non_fatiha_recitations(recitation_segments)
    fatiha_segments = [seg for seg in recitation_segments if seg not in surah_segments]
    print(f"  -> {len(surah_segments)} non-Fatiha segments, {len(fatiha_segments)} Fatiha segments")

    if not surah_segments:
        print("  -> No surah recitation segments found")
        return []

    # Determine detection mode
    surah_detection = config.get("surah_detection", "auto")
    all_boundaries = []

    if surah_detection == "manual":
        # Manual: use config-specified surah ranges
        manual_surahs = _parse_manual_surahs(config)
        print(f"  -> Manual mode: {len(manual_surahs)} surah ranges specified")

        for spec in manual_surahs:
            surah_num = spec["surah"]
            start_ayah = spec["start_ayah"]
            print(f"    Matching surah {surah_num} starting at ayah {start_ayah}...")
            boundaries = detect_ayahs_in_segments(
                surah_segments, surah_num, start_ayah
            )
            all_boundaries.extend(boundaries)
    else:
        # Auto: identify surah from text content
        print("  -> Auto-detecting surahs...")
        matches = auto_detect_surah(surah_segments)

        if matches:
            best_surah, best_ayah, best_conf = matches[0]
            # Search backward from detected start to catch earlier ayahs.
            # Auto-detect returns whichever ayah best matches the combined
            # text, which may not be the first ayah in the recitation.
            start_ayah = max(1, best_ayah - 10)
            surah_name = _get_surah_name(best_surah)
            print(
                f"  -> Best match: Surah {best_surah} ({surah_name}), "
                f"ayah {best_ayah}, confidence {best_conf:.2f}"
            )
            print(f"  -> Searching from ayah {start_ayah}")

            boundaries = detect_ayahs_in_segments(
                surah_segments, best_surah, start_ayah
            )

            # Fallback re-detection: if the first candidate yielded very
            # few boundaries despite many recitation segments, try the
            # remaining candidates and keep whichever is better.
            MIN_SEGMENTS_FOR_FALLBACK = 5
            if (
                len(boundaries) <= 1
                and len(surah_segments) > MIN_SEGMENTS_FOR_FALLBACK
                and len(matches) >= 2
            ):
                for fallback_idx in range(1, len(matches)):
                    fallback_surah, fallback_ayah, fallback_conf = matches[fallback_idx]
                    fb_name = _get_surah_name(fallback_surah)
                    logger.debug(
                        "Fallback #%d: first candidate yielded %d boundaries "
                        "from %d segments — retrying with surah %d (%s) "
                        "ayah %d (score=%.3f)",
                        fallback_idx, len(boundaries), len(surah_segments),
                        fallback_surah, fb_name, fallback_ayah, fallback_conf,
                    )
                    print(
                        f"  -> Fallback #{fallback_idx}: trying Surah "
                        f"{fallback_surah} ({fb_name}), ayah {fallback_ayah}, "
                        f"confidence {fallback_conf:.2f}"
                    )
                    fb_start = max(1, fallback_ayah - 10)
                    fallback_boundaries = detect_ayahs_in_segments(
                        surah_segments, fallback_surah, fb_start
                    )
                    if len(fallback_boundaries) > len(boundaries):
                        logger.debug(
                            "Fallback #%d accepted: %d boundaries (was %d)",
                            fallback_idx, len(fallback_boundaries),
                            len(boundaries),
                        )
                        print(
                            f"  -> Fallback #{fallback_idx} accepted: "
                            f"{len(fallback_boundaries)} boundaries "
                            f"(was {len(boundaries)})"
                        )
                        boundaries = fallback_boundaries
                        break
                    else:
                        logger.debug(
                            "Fallback #%d rejected: only %d boundaries",
                            fallback_idx, len(fallback_boundaries),
                        )

            all_boundaries.extend(boundaries)
        else:
            print("  -> Could not auto-detect surah")

    # Detect Fatiha ayahs
    if fatiha_segments:
        print(f"  -> Detecting Fatiha ayahs in {len(fatiha_segments)} segments...")
        for fatiha_seg in fatiha_segments:
            fatiha_boundaries = detect_ayahs_in_segments([fatiha_seg], surah_num=1, start_ayah=1)
            all_boundaries.extend(fatiha_boundaries)
            if fatiha_boundaries:
                print(f"    Fatiha: {len(fatiha_boundaries)} ayahs detected in segment")

    # Sort all boundaries by time
    all_boundaries.sort(key=lambda b: b.start_ms)

    boundary_dicts = [b.to_dict() for b in all_boundaries]

    # Summary
    print(f"  -> Detected {len(boundary_dicts)} ayah boundaries")
    low_conf = sum(1 for b in all_boundaries if b.confidence < LOW_CONFIDENCE)
    if low_conf:
        print(f"  -> {low_conf} boundaries with low confidence (< {LOW_CONFIDENCE})")

    for b in all_boundaries:
        duration_s = (b.end_ms - b.start_ms) / 1000
        flag = " [!]" if b.confidence < LOW_CONFIDENCE else ""
        print(
            f"    {b.surah}:{b.ayah} "
            f"({b.start_ms}ms-{b.end_ms}ms, {duration_s:.1f}s) "
            f"conf={b.confidence:.2f}{flag}"
        )

    # Save ayah_boundaries.json
    output_dir = config.get("output", {}).get("directory", "output/")
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "ayah_boundaries.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(boundary_dicts, f, indent=2, ensure_ascii=False)
    print(f"  -> Saved: {output_path}")

    return boundary_dicts
