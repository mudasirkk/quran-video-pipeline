"""
Stage 3b: Per-Rakat Ayah Matching (Transcript-First Pipeline)

Takes the per-rakat structured data from Phase 2 (structural_detector) and
performs per-rakat surah identification + sliding-window ayah matching.

The old pipeline tried to identify ONE surah for ALL recitation segments,
but Taraweeh has a DIFFERENT surah per rakat.  This module identifies each
rakat's surah independently and matches individual ayahs using a sliding
window over the word stream.

Input:  list of RakatWindow dicts from structural_detector, each containing
        rakat number, recitation_words, fatiha region, etc.
Output: (ayah_boundaries, rakat_boundaries) -- both lists of dicts
        compatible with the existing pipeline's clean_timeline format.

Saved:  output/ayah_boundaries.json, output/rakat_boundaries.json
"""

from __future__ import annotations

import json
import logging
import os

from rapidfuzz.fuzz import ratio as fuzz_ratio

from qvp.quran.api import get_surah_name
from qvp.quran.text_utils import normalize_arabic
from qvp.quran.verse_index import get_verse_index
from qvp.transcribe.ayah_detector import identify_surah

logger = logging.getLogger(__name__)


# ─── Constants ──────────────────────────────────────────────────────

# Minimum full-Levenshtein similarity to accept an ayah match
MIN_MATCH_RATIO = 0.45

# Default max look-ahead when scanning words for a single ayah span
DEFAULT_MAX_LOOK_AHEAD = 50

# Minimum number of recitation words to attempt surah identification
MIN_WORDS_FOR_SURAH_ID = 3

# Number of Fatiha ayahs (always 7)
FATIHA_AYAH_COUNT = 7


# ─── Helpers ────────────────────────────────────────────────────────


def _get_ayah_text(surah: int, ayah: int) -> str:
    """Get the raw text of a specific ayah from the verse index."""
    idx = get_verse_index()
    entry = idx.get_verse(surah, ayah)
    return entry.raw_text if entry else ""


def _get_verse_count(surah: int) -> int:
    """Get the number of ayahs in a surah."""
    idx = get_verse_index()
    return idx.get_verse_count(surah)


def _get_surah_name(surah: int) -> str:
    """Get the Arabic name of a surah (e.g. 'Al-Mulk')."""
    return get_surah_name(surah)


def _words_to_text(words: list[dict]) -> str:
    """Concatenate word dicts into a single text string."""
    return " ".join(w.get("text", "") for w in words if w.get("text"))


def _word_start_ms(word: dict) -> int:
    """Extract start time in ms from a word dict (seconds -> ms)."""
    return int(word.get("start", 0) * 1000)


def _word_end_ms(word: dict) -> int:
    """Extract end time in ms from a word dict (seconds -> ms)."""
    return int(word.get("end", 0) * 1000)


# ─── Sliding-window ayah matching ──────────────────────────────────


def _find_best_word_span(
    words: list[dict],
    word_idx: int,
    canonical_text: str,
    max_look_ahead: int = DEFAULT_MAX_LOOK_AHEAD,
) -> tuple[int, float]:
    """
    Starting from word_idx, try accumulating 1..N words and find the
    span that best matches canonical_text.

    Uses full Levenshtein similarity (not partial!) so that:
    - Too few words -> low score (canonical text not covered)
    - Too many words -> low score (extra text dilutes match)
    - Right amount -> high score

    The optimal span length approximately equals len(canonical_words).
    Limit look-ahead to 2x the canonical word count to avoid O(n^2)
    blow-up.

    Args:
        words: Full word list for the rakat.
        word_idx: Starting index in words.
        canonical_text: The canonical ayah text to match against.
        max_look_ahead: Absolute maximum words to try.

    Returns:
        (best_end_idx, best_score) where best_end_idx is the exclusive
        end index (i.e., the matched span is words[word_idx:best_end_idx]).
        Returns (word_idx, 0.0) if no words are available.
    """
    if word_idx >= len(words):
        return word_idx, 0.0

    norm_canonical = normalize_arabic(canonical_text)
    if not norm_canonical:
        return word_idx, 0.0

    # Estimate optimal span length from canonical word count
    canonical_word_count = len(norm_canonical.split())
    # Limit look-ahead to 2x canonical words (but at least 3, at most max_look_ahead)
    effective_max = min(
        max(canonical_word_count * 2, 3),
        max_look_ahead,
        len(words) - word_idx,
    )

    best_end = word_idx
    best_score = 0.0
    accumulated_text = ""

    for offset in range(effective_max):
        idx = word_idx + offset
        w_text = words[idx].get("text", "")
        if accumulated_text:
            accumulated_text += " " + w_text
        else:
            accumulated_text = w_text

        norm_accumulated = normalize_arabic(accumulated_text)
        if not norm_accumulated:
            continue

        # Full Levenshtein ratio (0-100 from rapidfuzz, convert to 0-1)
        score = fuzz_ratio(norm_accumulated, norm_canonical) / 100.0

        if score > best_score:
            best_score = score
            best_end = word_idx + offset + 1  # exclusive end index

        # Early exit: if we've gone well past the canonical length and
        # score is dropping, no point continuing
        if (
            offset > canonical_word_count + 5
            and score < best_score * 0.8
        ):
            break

    return best_end, best_score


def _match_ayahs_sliding(
    words: list[dict],
    surah: int,
    start_ayah: int,
    config: dict,
) -> list[dict]:
    """
    Walk through words, greedily matching consecutive ayahs using a
    sliding window.

    Algorithm:
    1. Start at word_idx=0, ayah_num=start_ayah
    2. For the current ayah, get canonical text from the verse index
    3. Try accumulating words[word_idx..word_idx+N] and compute
       similarity against the canonical ayah text
    4. Find the best endpoint N where similarity is maximized
    5. If best score >= MIN_MATCH_RATIO, record the ayah boundary
    6. Advance word_idx past the matched words, advance ayah_num
    7. If no match, advance word_idx by 1 (skip unmatched word)
    8. Stop when word_idx exhausts the word list or ayah_num > verse_count

    Args:
        words: List of word dicts with {text, start, end, probability}.
        surah: 1-based surah number.
        start_ayah: First ayah number to look for.
        config: Pipeline config dict.

    Returns:
        List of ayah boundary dicts.
    """
    verse_count = _get_verse_count(surah)
    if not words or start_ayah > verse_count:
        return []

    boundaries: list[dict] = []
    word_idx = 0
    ayah_num = start_ayah

    while word_idx < len(words) and ayah_num <= verse_count:
        canonical_text = _get_ayah_text(surah, ayah_num)
        if not canonical_text:
            ayah_num += 1
            continue

        best_end, best_score = _find_best_word_span(
            words, word_idx, canonical_text
        )

        if best_score >= MIN_MATCH_RATIO and best_end > word_idx:
            matched_words = words[word_idx:best_end]
            boundary = {
                "surah": surah,
                "ayah": ayah_num,
                "start_ms": _word_start_ms(matched_words[0]),
                "end_ms": _word_end_ms(matched_words[-1]),
                "confidence": round(best_score, 3),
                "words": matched_words,
                "segment_ids": [],
            }
            boundaries.append(boundary)

            logger.debug(
                "Matched %d:%d (words %d-%d, score=%.3f)",
                surah, ayah_num, word_idx, best_end - 1, best_score,
            )

            word_idx = best_end
            ayah_num += 1
        else:
            # No match -- skip this word and retry the same ayah
            logger.debug(
                "No match for %d:%d at word %d (best=%.3f), skipping word",
                surah, ayah_num, word_idx, best_score,
            )
            word_idx += 1

    return boundaries


# ─── Fatiha ayah extraction ───────────────────────────────────────


def _extract_fatiha_ayahs(rakat_window: dict) -> list[dict]:
    """
    Build ayah boundaries for Al-Fatiha (1:1 through 1:7) using the
    words in the fatiha region of a rakat window.

    Uses simple proportional splitting: divides the fatiha duration
    into 7 proportional slices based on canonical ayah text lengths.
    Fatiha is highly consistent, so proportional splitting works well.

    Args:
        rakat_window: A rakat window dict with fatiha_start_s, fatiha_end_s,
            and optionally fatiha_words.

    Returns:
        List of 7 ayah boundary dicts for Fatiha (1:1 - 1:7), or an
        empty list if fatiha region data is insufficient.
    """
    fatiha_start_s = rakat_window.get("fatiha_start_s")
    fatiha_end_s = rakat_window.get("fatiha_end_s")

    if fatiha_start_s is None or fatiha_end_s is None:
        return []

    fatiha_start_ms = int(fatiha_start_s * 1000)
    fatiha_end_ms = int(fatiha_end_s * 1000)
    total_duration_ms = fatiha_end_ms - fatiha_start_ms

    if total_duration_ms <= 0:
        return []

    # Get canonical text lengths for proportional splitting
    ayah_norm_lengths: list[int] = []
    for ayah_num in range(1, FATIHA_AYAH_COUNT + 1):
        text = _get_ayah_text(1, ayah_num)
        ayah_norm_lengths.append(max(len(normalize_arabic(text)), 1))

    total_norm_length = sum(ayah_norm_lengths)

    # Collect fatiha words if available
    fatiha_words = rakat_window.get("fatiha_words", [])

    boundaries: list[dict] = []
    cursor_ms = fatiha_start_ms

    for ayah_num in range(1, FATIHA_AYAH_COUNT + 1):
        proportion = ayah_norm_lengths[ayah_num - 1] / total_norm_length
        ayah_duration_ms = int(total_duration_ms * proportion)

        ayah_start_ms = cursor_ms
        if ayah_num == FATIHA_AYAH_COUNT:
            # Last ayah gets any remaining time to avoid rounding gaps
            ayah_end_ms = fatiha_end_ms
        else:
            ayah_end_ms = cursor_ms + ayah_duration_ms

        # Filter fatiha words falling in this time slice
        ayah_words = [
            w for w in fatiha_words
            if _word_start_ms(w) >= ayah_start_ms - 50
            and _word_end_ms(w) <= ayah_end_ms + 50
        ]

        boundaries.append({
            "surah": 1,
            "ayah": ayah_num,
            "start_ms": ayah_start_ms,
            "end_ms": ayah_end_ms,
            "confidence": 0.95,  # Fatiha is highly consistent
            "words": ayah_words,
            "segment_ids": [],
        })

        cursor_ms = ayah_end_ms

    return boundaries


# ─── Per-rakat processing ──────────────────────────────────────────


def _match_rakat(
    rakat_window: dict,
    config: dict,
) -> tuple[list[dict], dict | None]:
    """
    Process a single rakat window: identify the surah and match ayahs.

    Steps:
    1. Extract recitation_words from the rakat window
    2. Build combined text from recitation words
    3. Call identify_surah() to detect which surah
    4. Run sliding-window ayah matching
    5. Build Fatiha ayah boundaries from the fatiha region
    6. Return list of ayah boundary dicts for this rakat

    Args:
        rakat_window: A rakat window dict from structural_detector.
        config: Pipeline config dict.

    Returns:
        (ayah_boundaries, rakat_info) where rakat_info is a dict with
        surah/ayah metadata for the rakat boundary, or None if surah
        identification failed.
    """
    rakat_num = rakat_window.get("rakat", 0)
    recitation_words = rakat_window.get("recitation_words", [])

    # ── Fatiha ayahs ──────────────────────────────────────────
    fatiha_ayahs = _extract_fatiha_ayahs(rakat_window)
    # Tag fatiha ayahs with rakat number
    for ayah in fatiha_ayahs:
        ayah["rakat"] = rakat_num

    # ── Surah identification ──────────────────────────────────
    if len(recitation_words) < MIN_WORDS_FOR_SURAH_ID:
        logger.warning(
            "Rakat %d: too few recitation words (%d) for surah identification",
            rakat_num, len(recitation_words),
        )
        print(f"  Rakat {rakat_num}: [SKIP] too few recitation words ({len(recitation_words)})")
        return fatiha_ayahs, None

    combined_text = _words_to_text(recitation_words)
    if not combined_text.strip():
        logger.warning("Rakat %d: empty recitation text", rakat_num)
        print(f"  Rakat {rakat_num}: [SKIP] empty recitation text")
        return fatiha_ayahs, None

    # Check if config specifies a manual surah for this rakat
    surahs_recited = config.get("surahs_recited", {})
    rakat_key = f"rakat_{rakat_num}"
    manual_spec = surahs_recited.get(rakat_key)

    if manual_spec:
        surah = manual_spec["surah"]
        start_ayah = manual_spec.get("start_ayah", 1)
        surah_name = _get_surah_name(surah)
        print(f"  Rakat {rakat_num}: manual surah {surah} ({surah_name}), start ayah {start_ayah}")
    else:
        # Auto-detect surah using a head-sample strategy.
        #
        # The surah is always recited right after Fatiha, so the strongest
        # signal is at the START of the recitation words.  Noise accumulates
        # at the tail: transition markers ("سمع الله لمن حمده"), Whisper
        # hallucinations, and in the witr rakat, Qunoot du'a.  Passing the
        # full text dilutes the signal and causes misidentification for
        # long or noisy rakats.
        #
        # We try progressively larger head samples.  Shorter samples are
        # cleaner but may lack enough text for rare surahs, so we grow
        # the window until we get a match (or fall back to full text).
        HEAD_SAMPLE_SIZES = [30, 60, 100]
        matches = None

        for sample_size in HEAD_SAMPLE_SIZES:
            if len(recitation_words) < sample_size:
                # Not enough words for this sample — try with what we have
                # only on the last attempt (avoids duplicate full-text calls)
                continue
            head_text = _words_to_text(recitation_words[:sample_size])
            matches = identify_surah(head_text)
            if matches:
                logger.debug(
                    "Rakat %d: surah identified from first %d words",
                    rakat_num, sample_size,
                )
                break

        # Fall back to full text if head samples didn't work
        if not matches:
            matches = identify_surah(combined_text)

        if not matches:
            logger.warning(
                "Rakat %d: surah identification failed", rakat_num,
            )
            print(f"  Rakat {rakat_num}: [WARN] surah identification failed")
            return fatiha_ayahs, None

        surah, best_ayah, confidence = matches[0]
        # Start from ayah 1 unless the detected ayah is far into the surah,
        # in which case start a few before the detected position
        start_ayah = max(1, best_ayah - 5)
        surah_name = _get_surah_name(surah)
        print(
            f"  Rakat {rakat_num}: detected Surah {surah} ({surah_name}), "
            f"near ayah {best_ayah} (conf={confidence:.2f}), searching from ayah {start_ayah}"
        )

    # ── Sliding-window ayah matching ──────────────────────────
    ayah_boundaries = _match_ayahs_sliding(
        recitation_words, surah, start_ayah, config,
    )

    # Tag all matched ayahs with rakat number
    for ayah in ayah_boundaries:
        ayah["rakat"] = rakat_num

    # Combine Fatiha + surah ayahs
    all_ayahs = fatiha_ayahs + ayah_boundaries

    # Build rakat info for the rakat boundary record
    rakat_info = {
        "surah": surah,
        "start_ayah": start_ayah,
        "matched_count": len(ayah_boundaries),
    }

    return all_ayahs, rakat_info


# ─── Entry point ───────────────────────────────────────────────────


def match_all_rakats(
    rakat_windows: list,
    config: dict,
) -> tuple[list[dict], list[dict]]:
    """
    Match ayahs in every rakat window.

    This is Phase 3 of the transcript-first pipeline.  Each rakat's surah
    is identified independently, then a sliding window over the word stream
    matches individual ayahs.

    Args:
        rakat_windows: List of RakatWindow dicts from structural_detector.
            Each has: rakat, recitation_words, fatiha_start_s, fatiha_end_s,
            and optionally fatiha_words.
        config: Pipeline config dict.

    Returns:
        (ayah_boundaries, rakat_boundaries) where:
        - ayah_boundaries: list of ayah dicts compatible with existing pipeline
        - rakat_boundaries: list of rakat boundary dicts with
          {rakat, start_ms, end_ms, fatiha_segment_id, surah, start_ayah}
    """
    print("  Matching ayahs per rakat (transcript-first pipeline)...")

    if not rakat_windows:
        print("  -> No rakat windows to process")
        return [], []

    print(f"  -> {len(rakat_windows)} rakat windows to process")

    all_ayah_boundaries: list[dict] = []
    rakat_boundaries: list[dict] = []

    for rakat_window in rakat_windows:
        rakat_num = rakat_window.get("rakat", 0)

        ayahs, rakat_info = _match_rakat(rakat_window, config)
        all_ayah_boundaries.extend(ayahs)

        # Build rakat boundary record
        fatiha_start_s = rakat_window.get("fatiha_start_s")
        fatiha_end_s = rakat_window.get("fatiha_end_s")
        rakat_start_ms = int(fatiha_start_s * 1000) if fatiha_start_s is not None else 0
        # end_s is in seconds (from structural_detector's RakatWindow)
        rakat_end_s = rakat_window.get("end_s", 0)
        rakat_end_ms = int(rakat_end_s * 1000) if rakat_end_s else 0

        # If we have matched ayahs, use their time range for the rakat end
        if ayahs:
            last_ayah_end = max(a["end_ms"] for a in ayahs)
            rakat_end_ms = max(rakat_end_ms, last_ayah_end)

        rakat_boundary = {
            "rakat": rakat_num,
            "start_ms": rakat_start_ms,
            "end_ms": rakat_end_ms,
            "fatiha_segment_id": rakat_window.get("fatiha_segment_id", -1),
            "surah": rakat_info["surah"] if rakat_info else None,
            "start_ayah": rakat_info["start_ayah"] if rakat_info else None,
        }
        rakat_boundaries.append(rakat_boundary)

    # Sort all ayah boundaries by time
    all_ayah_boundaries.sort(key=lambda a: a["start_ms"])

    # ── Diagnostics ───────────────────────────────────────────
    print()
    for rb in rakat_boundaries:
        rakat_num = rb["rakat"]
        surah = rb.get("surah")

        # Collect ayahs for this rakat
        rakat_ayahs = [a for a in all_ayah_boundaries if a.get("rakat") == rakat_num]
        # Exclude Fatiha ayahs from the surah count
        surah_ayahs = [a for a in rakat_ayahs if a["surah"] != 1]

        if surah is not None:
            surah_name = _get_surah_name(surah)
            if surah_ayahs:
                confidences = [a["confidence"] for a in surah_ayahs]
                min_conf = min(confidences)
                max_conf = max(confidences)
                print(
                    f"  Rakat {rakat_num}: Surah {surah} ({surah_name}), "
                    f"{len(surah_ayahs)} ayahs matched (conf: {min_conf:.2f}-{max_conf:.2f})"
                )
            else:
                print(
                    f"  Rakat {rakat_num}: Surah {surah} ({surah_name}), "
                    f"0 ayahs matched"
                )
        else:
            fatiha_count = len(rakat_ayahs)
            if fatiha_count:
                print(f"  Rakat {rakat_num}: surah not identified, {fatiha_count} Fatiha ayahs only")
            else:
                print(f"  Rakat {rakat_num}: surah not identified, no ayahs matched")

    total_ayahs = len(all_ayah_boundaries)
    total_surah_ayahs = len([a for a in all_ayah_boundaries if a["surah"] != 1])
    total_fatiha_ayahs = len([a for a in all_ayah_boundaries if a["surah"] == 1])
    print(
        f"\n  -> Total: {total_ayahs} ayahs "
        f"({total_surah_ayahs} surah + {total_fatiha_ayahs} Fatiha)"
    )

    # ── Save outputs ──────────────────────────────────────────
    output_dir = config.get("output", {}).get("directory", "output/")
    os.makedirs(output_dir, exist_ok=True)

    ayah_path = os.path.join(output_dir, "ayah_boundaries.json")
    with open(ayah_path, "w", encoding="utf-8") as f:
        json.dump(all_ayah_boundaries, f, indent=2, ensure_ascii=False)
    print(f"  -> Saved: {ayah_path}")

    rakat_path = os.path.join(output_dir, "rakat_boundaries.json")
    with open(rakat_path, "w", encoding="utf-8") as f:
        json.dump(rakat_boundaries, f, indent=2, ensure_ascii=False)
    print(f"  -> Saved: {rakat_path}")

    return all_ayah_boundaries, rakat_boundaries
