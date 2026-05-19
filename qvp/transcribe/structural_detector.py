"""
Phase 2: Structural Detection

Takes the continuous word stream from Phase 1 (full_transcriber) and
detects the structural markers of a Taraweeh prayer recording:
takbeer clusters, Fatiha regions, movement zones (ruku, sujud,
tashahhud), and recitation windows.

The output is a StructuredRecording that maps every word to a zone
(recitation, fatiha, movement, silence) and provides per-rakat windows
with precise boundaries for downstream ayah detection.

Input:  flat word stream (list of dicts with text, start, end, probability)
Output: StructuredRecording saved to output/structure.json

Usage::

    from qvp.transcribe.structural_detector import detect_structure

    structured = detect_structure(word_stream, config)
    for rw in structured.rakat_windows:
        print(f"Rakat {rw.rakat}: {len(rw.recitation_words)} recitation words")
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

from qvp.quran.text_utils import normalize_arabic
from qvp.transcribe.rakat_detector import is_fatiha, AL_FATIHA_PHRASES


# ---- Phrase banks (normalized before matching) -------------------------

TAKBEER_PHRASES = ["الله أكبر", "الله اكبر"]
RUKU_PHRASES = ["سبحان ربي العظيم", "سمع الله لمن حمده", "ربنا ولك الحمد"]
SUJUD_PHRASES = ["سبحان ربي الأعلى"]
TASHAHHUD_PHRASES = ["التحيات لله", "اشهد ان لا اله الا الله"]

# Pre-normalize once at import time so hot loops only compare strings.
_NORM_TAKBEER = [normalize_arabic(p) for p in TAKBEER_PHRASES]
_NORM_RUKU = [normalize_arabic(p) for p in RUKU_PHRASES]
_NORM_SUJUD = [normalize_arabic(p) for p in SUJUD_PHRASES]
_NORM_TASHAHHUD = [normalize_arabic(p) for p in TASHAHHUD_PHRASES]

# Pre-normalize each Fatiha phrase for the trailing-window end detector.
_NORM_FATIHA_PHRASES = [normalize_arabic(p) for p in AL_FATIHA_PHRASES]

# Distinctive Fatiha phrases: these are unique to Al-Fatiha and do NOT
# appear in Basmala or common Quranic expressions.  Phrases 0 ("الحمد لله
# رب العالمين") and 1 ("الرحمن الرحيم") are too common — they appear in
# Basmala and dozens of other Quranic contexts.
_DISTINCTIVE_FATIHA_INDICES = [2, 3, 4, 5, 6, 7]
_NORM_DISTINCTIVE_FATIHA = [_NORM_FATIHA_PHRASES[i] for i in _DISTINCTIVE_FATIHA_INDICES]


# ---- Tuning constants --------------------------------------------------

# Two takbeers must be within this many seconds to form a cluster.
TAKBEER_CLUSTER_GAP_S = 15.0

# Minimum number of takbeers to consider a cluster (transition marker).
MIN_TAKBEERS_PER_CLUSTER = 2

# Silence gap threshold: consecutive words separated by more than this
# create a silence zone (used for annotation and minor boundaries).
SILENCE_GAP_S = 3.0

# Recitation boundary gap: only silence zones LONGER than this are used
# to terminate the recitation zone.  Normal breath pauses (3-8s) should
# NOT end recitation.  This filters out breath pauses while still
# detecting genuine structural breaks (ruku / sujud transitions).
RECITATION_BOUNDARY_GAP_S = 15.0

# Fatiha sliding window: how many words to accumulate before testing.
FATIHA_MIN_WORDS = 10

# Fixed sliding window size for Fatiha detection.  A real Fatiha is
# ~30 words; 35 covers it fully plus a few extra.  Must be small enough
# that partial overlaps (window half-in, half-out of Fatiha) don't
# accumulate enough phrase matches to trigger.
FATIHA_WINDOW_SIZE = 35

# Fatiha match threshold: minimum phrase hits in the window.
FATIHA_MIN_PHRASES = 3

# Minimum number of distinctive (Fatiha-unique) phrase matches required.
# Distinctive phrases are unique to Al-Fatiha (not in Basmala / common
# Quran expressions).  Requiring 2 prevents: (a) false positives from
# common phrases, and (b) over-wide regions from partial window overlaps.
FATIHA_MIN_DISTINCTIVE = 2

# Maximum allowed Fatiha duration in seconds.  Even a very slow reciter
# finishes Al-Fatiha in under 90 seconds.  Anything longer means the
# detector is picking up false positives from surah recitation text.
MAX_FATIHA_DURATION_S = 90.0

# Trailing window size for precise Fatiha end detection.
FATIHA_TRAILING_WINDOW = 10

# How many Fatiha phrases must the trailing window have to still count
# as "inside Fatiha".
FATIHA_TRAILING_MIN_PHRASES = 2

# When building rakat windows, a recitation zone must have at least
# this many words to be considered valid (filters noise).
MIN_RECITATION_WORDS = 5


# ---- Data structures ---------------------------------------------------


@dataclass
class WordEntry:
    """A single word with timing from the Whisper word stream."""

    text: str
    start: float        # seconds
    end: float          # seconds
    probability: float
    zone: str = "unknown"   # filled in: recitation, movement, silence, fatiha

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "start": self.start,
            "end": self.end,
            "probability": self.probability,
            "zone": self.zone,
        }


@dataclass
class RakatWindow:
    """Timing window for a single rakat."""

    rakat: int                  # 1-based rakat number
    start_s: float              # start time (first takbeer / Fatiha)
    end_s: float                # end time (before next rakat)
    fatiha_start_s: float       # start of Fatiha within this rakat
    fatiha_end_s: float         # end of Fatiha
    recitation_start_s: float   # start of post-Fatiha surah recitation
    recitation_end_s: float     # end of recitation (before ruku)
    recitation_words: list[dict] = field(default_factory=list)
    fatiha_words: list[dict] = field(default_factory=list)
    all_words: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "rakat": self.rakat,
            "start_s": round(self.start_s, 3),
            "end_s": round(self.end_s, 3),
            "fatiha_start_s": round(self.fatiha_start_s, 3),
            "fatiha_end_s": round(self.fatiha_end_s, 3),
            "recitation_start_s": round(self.recitation_start_s, 3),
            "recitation_end_s": round(self.recitation_end_s, 3),
            "recitation_words": self.recitation_words,
            "fatiha_words": self.fatiha_words,
            "all_words": self.all_words,
        }


@dataclass
class StructuredRecording:
    """Complete structural annotation of a Taraweeh recording."""

    word_stream: list[dict]                             # annotated word stream
    rakat_windows: list[RakatWindow]                    # per-rakat data
    movement_zones: list[tuple[float, float, str]]      # (start, end, type)
    total_duration_s: float
    n_rakats: int

    def to_dict(self) -> dict:
        return {
            "total_duration_s": round(self.total_duration_s, 3),
            "n_rakats": self.n_rakats,
            "rakat_windows": [rw.to_dict() for rw in self.rakat_windows],
            "movement_zones": [
                {"start_s": round(s, 3), "end_s": round(e, 3), "type": t}
                for s, e, t in self.movement_zones
            ],
            "word_count": len(self.word_stream),
        }


# ---- Helpers -----------------------------------------------------------


def _valid_time(word: dict) -> bool:
    """Return True if the word has usable start/end times."""
    s = word.get("start")
    e = word.get("end")
    return s is not None and e is not None


def _word_start(word: dict) -> float:
    return word["start"]


def _word_end(word: dict) -> float:
    return word["end"]


def _norm_text(word: dict) -> str:
    return normalize_arabic(word.get("text", ""))


def _contains_any(text_norm: str, phrases_norm: list[str]) -> bool:
    """Check if *text_norm* contains any of the pre-normalized phrases."""
    return any(p in text_norm for p in phrases_norm)


def _count_fatiha_phrases(text: str) -> int:
    """Count how many AL_FATIHA_PHRASES appear in normalized text."""
    norm = normalize_arabic(text)
    return sum(1 for p in _NORM_FATIHA_PHRASES if p in norm)


def _count_distinctive_fatiha_phrases(text: str) -> int:
    """Count Fatiha-unique phrase matches (excluding common phrases).

    Common phrases like "الرحمن الرحيم" appear in Basmala and many other
    Quranic contexts.  Distinctive phrases like "اياك نعبد واياك نستعين"
    and "غير المغضوب عليهم ولا الضالين" are unique to Fatiha.
    """
    norm = normalize_arabic(text)
    return sum(1 for p in _NORM_DISTINCTIVE_FATIHA if p in norm)


def _is_takbeer_word(word: dict) -> bool:
    """Check if a single word is part of a takbeer utterance."""
    nt = _norm_text(word)
    return nt in (normalize_arabic("الله"), normalize_arabic("أكبر"),
                  normalize_arabic("اكبر"))


# ---- Sub-detectors -----------------------------------------------------


def _detect_takbeer_clusters(
    words: list[dict],
) -> list[tuple[float, float]]:
    """Find clusters of takbeer utterances that mark structural transitions.

    A "cluster" is 2+ takbeers whose individual occurrences all start
    within ``TAKBEER_CLUSTER_GAP_S`` of each other.

    Returns:
        Sorted list of (cluster_start_s, cluster_end_s).
    """
    takbeer_times: list[tuple[float, float]] = []

    norm_allah = normalize_arabic("الله")
    norm_akbar_variants = {normalize_arabic("أكبر"), normalize_arabic("اكبر")}

    for i in range(len(words) - 1):
        w1 = words[i]
        w2 = words[i + 1]

        if not _valid_time(w1) or not _valid_time(w2):
            continue

        n1 = _norm_text(w1)
        n2 = _norm_text(w2)

        if n1 == norm_allah and n2 in norm_akbar_variants:
            takbeer_times.append((_word_start(w1), _word_end(w2)))

    if not takbeer_times:
        print("  [structural] No individual takbeers found in word stream")
        return []

    takbeer_times.sort(key=lambda t: t[0])
    clusters: list[tuple[float, float]] = []
    cluster_start = takbeer_times[0][0]
    cluster_end = takbeer_times[0][1]
    cluster_count = 1

    for start, end in takbeer_times[1:]:
        if start - cluster_end <= TAKBEER_CLUSTER_GAP_S:
            cluster_end = max(cluster_end, end)
            cluster_count += 1
        else:
            if cluster_count >= MIN_TAKBEERS_PER_CLUSTER:
                clusters.append((cluster_start, cluster_end))
            cluster_start = start
            cluster_end = end
            cluster_count = 1

    if cluster_count >= MIN_TAKBEERS_PER_CLUSTER:
        clusters.append((cluster_start, cluster_end))

    print(f"  [structural] Found {len(takbeer_times)} individual takbeers "
          f"-> {len(clusters)} clusters")
    return clusters


def _detect_fatiha_regions(
    words: list[dict],
) -> list[tuple[float, float]]:
    """Detect Al-Fatiha recitations using a fixed sliding-window approach.

    Algorithm:
    1. Build a list of timed words.
    2. Slide a fixed window of FATIHA_MAX_WORDS words, 1 word at a time.
    3. At each position, count total and distinctive Fatiha phrase matches.
    4. Positions with >= FATIHA_MIN_PHRASES total AND >= FATIHA_MIN_DISTINCTIVE
       distinctive matches are marked "Fatiha-active".
    5. Consecutive active positions (with small gap tolerance) form regions.
    6. Convert regions to time ranges, merge, and cap duration.

    This approach naturally gives precise boundaries because the window
    only triggers when it is actually within Fatiha text.  No growing
    window means no accumulation of false matches from distant text.

    Returns:
        Sorted list of (fatiha_start_s, fatiha_end_s).
    """
    # Build timed-word list: (original_index, word_dict).
    timed = [(i, w) for i, w in enumerate(words) if _valid_time(w)]
    if len(timed) < FATIHA_MIN_WORDS:
        print("  [structural] Not enough timed words for Fatiha detection")
        return []

    # Phase 1: Score every window position.
    # IMPORTANT: Reject windows that span a large silence gap, because
    # they combine words from different rakat contexts (across sujud,
    # inter-rakat transitions) and create false Fatiha matches.
    MAX_WINDOW_GAP = 20.0   # seconds — max internal gap allowed
    window_size = FATIHA_WINDOW_SIZE
    active: list[int] = []  # positions in timed[] that are Fatiha-active

    for pos in range(len(timed) - window_size + 1):
        win_words = timed[pos : pos + window_size]

        # Check for large internal gaps (cross-rakat windows).
        max_gap = 0.0
        for gi in range(len(win_words) - 1):
            gap = _word_start(win_words[gi + 1][1]) - _word_end(win_words[gi][1])
            if gap > max_gap:
                max_gap = gap
        if max_gap > MAX_WINDOW_GAP:
            continue

        combined = " ".join(w.get("text", "") for _, w in win_words)

        total = _count_fatiha_phrases(combined)
        if total < FATIHA_MIN_PHRASES:
            continue

        distinctive = _count_distinctive_fatiha_phrases(combined)
        if distinctive < FATIHA_MIN_DISTINCTIVE:
            continue

        active.append(pos)

    if not active:
        print("  [structural] No Fatiha regions detected")
        return []

    # Phase 2: Group consecutive active positions into clusters.
    # Allow a gap of up to GAP_TOLERANCE positions (handles words that
    # Whisper transcribed poorly in the middle of a Fatiha).
    GAP_TOLERANCE = 8
    groups: list[tuple[int, int]] = []
    g_start = active[0]
    g_end = active[0]

    for pos in active[1:]:
        if pos <= g_end + GAP_TOLERANCE:
            g_end = pos
        else:
            groups.append((g_start, g_end))
            g_start = pos
            g_end = pos
    groups.append((g_start, g_end))

    # Phase 3: Convert groups to coarse time ranges.
    coarse: list[tuple[float, float]] = []
    for g_start_pos, g_end_pos in groups:
        region_start = _word_start(timed[g_start_pos][1])
        last_word_idx = min(g_end_pos + window_size - 1, len(timed) - 1)
        region_end = _word_end(timed[last_word_idx][1])
        if region_end - region_start > MAX_FATIHA_DURATION_S:
            region_end = region_start + MAX_FATIHA_DURATION_S
        coarse.append((region_start, region_end))

    # Merge overlapping or very close coarse regions.
    coarse = _merge_regions(coarse, merge_gap=10.0)

    # Phase 4: Refine boundaries using actual phrase locations.
    #
    # Two cases:
    #  A) Region contains distinctive Fatiha phrases → narrow to where
    #     phrases actually appear (gap-aware start, phrase-based end).
    #  B) Region has NO distinctive phrases → the actual Fatiha was too
    #     quiet for Whisper.  These regions contain structural transition
    #     markers (takbeer, ruku response) with a long silence gap where
    #     the Fatiha was.  Set the boundary to end at the start of the
    #     next word after the gap (where surah recitation begins).
    PROBE = 8           # local window for phrase scanning
    END_MARGIN = 5      # words after last distinctive phrase
    START_MARGIN = 12   # words before first distinctive phrase (opening verses)
    MAX_GAP_CROSS = 10.0  # don't cross gaps > 10s when expanding margin

    refined: list[tuple[float, float]] = []
    for cs, ce in coarse:
        # Words within the coarse region (with small buffer).
        rw = [tw for tw in timed if cs - 5 <= _word_start(tw[1]) <= ce + 5]

        if len(rw) < 3:
            # Too few words — unreliable, keep coarse.
            refined.append((cs, ce))
            continue

        # Scan for distinctive phrase positions using small probe windows.
        first_dist = None
        last_dist = None

        if len(rw) >= PROBE:
            for p in range(len(rw) - PROBE + 1):
                chunk = " ".join(
                    rw[p + k][1].get("text", "") for k in range(PROBE)
                )
                if _count_distinctive_fatiha_phrases(chunk) >= 1:
                    if first_dist is None:
                        first_dist = p
                    last_dist = p + PROBE - 1

        if first_dist is not None:
            # ── Case A: Distinctive phrases found — precise boundaries.

            # End: after the last distinctive phrase + small margin.
            end_idx = min(len(rw) - 1, last_dist + END_MARGIN)
            refined_end = _word_end(rw[end_idx][1])

            # Start: walk backwards from first_dist, but DON'T cross
            # large silence gaps (they separate transition markers from
            # the actual Fatiha recitation).
            start_idx = first_dist
            for back in range(1, START_MARGIN + 1):
                idx = first_dist - back
                if idx < 0:
                    break
                gap = _word_start(rw[idx + 1][1]) - _word_end(rw[idx][1])
                if gap > MAX_GAP_CROSS:
                    break
                start_idx = idx
            refined_start = _word_start(rw[start_idx][1])

        else:
            # ── Case B: No distinctive phrases — structural boundary.
            # Fatiha was too quiet for Whisper.  Look for the largest
            # silence gap in the region (= the quiet Fatiha period).
            # Set fatiha_end to the start of the next word after the gap
            # (where surah recitation resumes).
            max_gap = 0.0
            max_gap_after_idx = 0
            for idx in range(len(rw) - 1):
                gap = _word_start(rw[idx + 1][1]) - _word_end(rw[idx][1])
                if gap > max_gap:
                    max_gap = gap
                    max_gap_after_idx = idx + 1

            refined_start = _word_start(rw[0][1])

            if max_gap > 10.0:
                # The gap represents the quiet Fatiha period.
                # Surah recitation starts at the word after the gap.
                refined_end = _word_start(rw[max_gap_after_idx][1])
            else:
                # No clear gap — set a short boundary covering the
                # transition markers (first few words).
                mid_idx = min(len(rw) - 1, len(rw) // 3)
                refined_end = _word_end(rw[mid_idx][1])

        # Safety cap.
        if refined_end - refined_start > MAX_FATIHA_DURATION_S:
            refined_end = refined_start + MAX_FATIHA_DURATION_S

        refined.append((refined_start, refined_end))

    # Final merge.
    final = _merge_regions(refined, merge_gap=10.0)

    print(f"  [structural] Found {len(final)} Fatiha regions -> {len(final)} rakats")
    for idx, (s, e) in enumerate(final, 1):
        print(f"    Fatiha {idx}: {s:.1f}s - {e:.1f}s ({e - s:.1f}s)")

    return final


def _merge_regions(
    regions: list[tuple[float, float]],
    merge_gap: float = 5.0,
) -> list[tuple[float, float]]:
    """Merge overlapping or adjacent time regions."""
    if not regions:
        return []

    sorted_regions = sorted(regions, key=lambda r: r[0])
    merged: list[tuple[float, float]] = [sorted_regions[0]]

    for start, end in sorted_regions[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end + merge_gap:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))

    return merged


def _detect_movement_zones(
    words: list[dict],
    takbeer_clusters: list[tuple[float, float]],
) -> list[tuple[float, float, str]]:
    """Combine takbeer clusters and silence gaps into movement zones.

    Zones are classified as:
    - "movement"  : takbeer cluster (standing/ruku/sujud transitions)
    - "silence"   : long gap between consecutive words (> SILENCE_GAP_S)
    - "prayer"    : tashahhud / dhikr detected near takbeer clusters

    Returns:
        Sorted list of (start_s, end_s, zone_type).
    """
    zones: list[tuple[float, float, str]] = []

    # 1. Takbeer clusters -> movement zones.
    for cs, ce in takbeer_clusters:
        zones.append((cs, ce, "movement"))

    # 2. Silence gaps between consecutive words.
    timed_words = [w for w in words if _valid_time(w)]
    timed_words.sort(key=_word_start)

    for i in range(len(timed_words) - 1):
        gap_start = _word_end(timed_words[i])
        gap_end = _word_start(timed_words[i + 1])
        gap = gap_end - gap_start

        if gap >= SILENCE_GAP_S:
            overlaps = any(
                _ranges_overlap(gap_start, gap_end, zs, ze)
                for zs, ze, _ in zones
            )
            if not overlaps:
                zones.append((gap_start, gap_end, "silence"))

    # 3. Detect tashahhud near takbeer clusters -> upgrade to "prayer".
    for cs, ce in takbeer_clusters:
        search_start = cs - 30.0
        search_end = ce + 30.0

        nearby_text_parts: list[str] = []
        for w in timed_words:
            ws = _word_start(w)
            if search_start <= ws <= search_end:
                nearby_text_parts.append(w.get("text", ""))

        if nearby_text_parts:
            combined_norm = normalize_arabic(" ".join(nearby_text_parts))
            if _contains_any(combined_norm, _NORM_TASHAHHUD):
                expanded = False
                for zi in range(len(zones)):
                    zs, ze, zt = zones[zi]
                    if _ranges_overlap(cs, ce, zs, ze) and zt == "movement":
                        zones[zi] = (zs, ze, "prayer")
                        expanded = True
                        break
                if not expanded:
                    zones.append((cs, ce, "prayer"))

    # Sort by start time and merge overlapping zones of the same type.
    zones.sort(key=lambda z: z[0])
    zones = _merge_typed_zones(zones)

    zone_counts: dict[str, int] = {}
    for _, _, zt in zones:
        zone_counts[zt] = zone_counts.get(zt, 0) + 1
    print(f"  [structural] Detected {len(zones)} movement/silence zones: "
          + ", ".join(f"{c} {t}" for t, c in sorted(zone_counts.items())))

    return zones


def _ranges_overlap(
    s1: float, e1: float, s2: float, e2: float,
) -> bool:
    """Return True if two time ranges overlap."""
    return s1 < e2 and s2 < e1


def _merge_typed_zones(
    zones: list[tuple[float, float, str]],
) -> list[tuple[float, float, str]]:
    """Merge consecutive zones of the same type that overlap or abut."""
    if not zones:
        return []

    merged: list[tuple[float, float, str]] = [zones[0]]

    for start, end, ztype in zones[1:]:
        ps, pe, pt = merged[-1]
        if ztype == pt and start <= pe + 1.0:
            merged[-1] = (ps, max(pe, end), pt)
        else:
            merged.append((start, end, ztype))

    return merged


def _is_significant_boundary(
    zone_start: float,
    zone_end: float,
    zone_type: str,
) -> bool:
    """Return True if a movement zone is significant enough to terminate
    a recitation zone.

    Only takbeer clusters ("movement", "prayer") and silence gaps longer
    than RECITATION_BOUNDARY_GAP_S qualify.  Normal breath pauses (3-8s)
    should NOT cut off surah recitation.
    """
    if zone_type in ("movement", "prayer"):
        return True
    if zone_type == "silence" and (zone_end - zone_start) >= RECITATION_BOUNDARY_GAP_S:
        return True
    return False


# ---- Rakat window construction -----------------------------------------


def _build_rakat_windows(
    words: list[dict],
    fatiha_regions: list[tuple[float, float]],
    movement_zones: list[tuple[float, float, str]],
    config: dict,
) -> list[RakatWindow]:
    """Build per-rakat windows from Fatiha regions and movement zones.

    Each Fatiha marks a rakat.  The surah recitation starts after the
    Fatiha ends and runs until the next SIGNIFICANT boundary — either
    a takbeer cluster, a long silence (>= RECITATION_BOUNDARY_GAP_S),
    or the start of the next Fatiha.

    Short silence gaps (breath pauses) do NOT end the recitation zone.
    """
    if not fatiha_regions:
        print("  [structural] No Fatiha regions found -- cannot build rakat windows")
        return []

    total_rakats_hint = config.get("total_rakats")
    timed_words = [w for w in words if _valid_time(w)]
    timed_words.sort(key=_word_start)

    # Determine the overall recording end time.
    recording_end = 0.0
    if timed_words:
        recording_end = _word_end(timed_words[-1])

    # Pre-filter to only significant boundaries for recitation termination.
    significant_zones = [
        (zs, ze, zt) for zs, ze, zt in movement_zones
        if _is_significant_boundary(zs, ze, zt)
    ]

    windows: list[RakatWindow] = []

    for rakat_idx, (f_start, f_end) in enumerate(fatiha_regions):
        rakat_num = rakat_idx + 1

        # Rakat starts at (or slightly before) the Fatiha.
        # Look for the nearest preceding movement zone as the actual
        # rakat start (the standing takbeer).
        rakat_start = f_start
        for zs, ze, zt in reversed(movement_zones):
            if ze <= f_start and f_start - ze < 30.0:
                rakat_start = zs
                break

        # Rakat ends just before the next Fatiha starts, or at the
        # recording end for the last rakat.
        if rakat_idx + 1 < len(fatiha_regions):
            next_f_start = fatiha_regions[rakat_idx + 1][0]
            rakat_end = next_f_start
        else:
            rakat_end = recording_end

        # Recitation starts after Fatiha ends.
        recitation_start = f_end

        # Recitation ends at the first SIGNIFICANT boundary after the
        # Fatiha, or at rakat_end (next Fatiha start / recording end).
        # This is the key change: we skip small silence gaps (breath
        # pauses) and only stop at real structural boundaries.
        recitation_end = rakat_end
        for zs, ze, zt in significant_zones:
            if zs > f_end + 1.0:
                # Only use this boundary if it's before the next Fatiha.
                if zs < rakat_end:
                    recitation_end = zs
                break

        # Clamp recitation_end to not exceed rakat_end.
        recitation_end = min(recitation_end, rakat_end)

        # If recitation_start >= recitation_end the Fatiha is at the
        # boundary and there is effectively no surah window.
        if recitation_start > recitation_end:
            recitation_end = recitation_start

        # Collect words in the recitation zone (excluding Fatiha zone
        # and movement zones — but including words in small silence
        # gaps since those are just breath pauses).
        recitation_words = []
        for w in timed_words:
            ws = _word_start(w)
            if ws < recitation_start or ws > recitation_end:
                continue
            # Exclude words that fall inside a Fatiha region
            # (handles Fatiha tail leaking past the region boundary).
            in_fatiha = any(fs <= ws <= fe for fs, fe in fatiha_regions)
            if in_fatiha:
                continue
            # Exclude words inside movement/prayer zones.
            in_movement = any(
                zs <= ws <= ze
                for zs, ze, zt in movement_zones
                if zt in ("movement", "prayer")
            )
            if in_movement:
                continue
            recitation_words.append(w)

        all_rakat_words = [
            w for w in timed_words
            if rakat_start <= _word_start(w) <= rakat_end
        ]

        fatiha_words = [
            w for w in timed_words
            if f_start <= _word_start(w) <= f_end
        ]

        window = RakatWindow(
            rakat=rakat_num,
            start_s=rakat_start,
            end_s=rakat_end,
            fatiha_start_s=f_start,
            fatiha_end_s=f_end,
            recitation_start_s=recitation_start,
            recitation_end_s=recitation_end,
            recitation_words=recitation_words,
            fatiha_words=fatiha_words,
            all_words=all_rakat_words,
        )
        windows.append(window)

        duration = recitation_end - recitation_start
        print(f"  Rakat {rakat_num}: recitation zone "
              f"{recitation_start:.1f}s-{recitation_end:.1f}s "
              f"({len(recitation_words)} words, {duration:.1f}s)")

    # Sanity check against the total_rakats hint.
    if total_rakats_hint is not None and len(windows) != total_rakats_hint:
        print(f"  [structural] WARNING: detected {len(windows)} rakats "
              f"but config hints at {total_rakats_hint}")

    return windows


# ---- Zone annotation ---------------------------------------------------


def _annotate_zones(
    words: list[dict],
    fatiha_regions: list[tuple[float, float]],
    movement_zones: list[tuple[float, float, str]],
) -> list[dict]:
    """Walk through words and set each word's ``zone`` field.

    Priority: movement > fatiha > recitation (default).

    Returns the word stream with ``zone`` populated (mutated in place
    and also returned for convenience).
    """
    for w in words:
        if not _valid_time(w):
            w["zone"] = "unknown"
            continue

        ws = _word_start(w)
        zone = "recitation"  # default

        # Check movement zones (highest priority).
        for zs, ze, zt in movement_zones:
            if zs <= ws <= ze:
                zone = zt
                break

        # Check Fatiha regions (second priority).
        if zone == "recitation":
            for fs, fe in fatiha_regions:
                if fs <= ws <= fe:
                    zone = "fatiha"
                    break

        w["zone"] = zone

    return words


# ---- Main entry point --------------------------------------------------


def detect_structure(
    word_stream: list[dict],
    config: dict,
) -> StructuredRecording:
    """Detect the structural markers of a Taraweeh recording.

    Takes the flat word stream from Phase 1 and identifies takbeer
    clusters, Fatiha regions, movement zones, and per-rakat recitation
    windows.

    Args:
        word_stream: List of word dicts from ``full_transcriber.transcribe_full``.
                     Each dict has keys: text, start, end, probability.
        config:      Full pipeline config dict.  Used keys:
                     - config["output"]["directory"] (for saving structure.json)
                     - config.get("total_rakats") (optional hint)

    Returns:
        A fully populated ``StructuredRecording``.
    """
    print("\n  Phase 2: Structural Detection")
    print("  " + "-" * 40)

    # Filter to words with valid timing (Whisper occasionally fails).
    total = len(word_stream)
    valid = [w for w in word_stream if _valid_time(w)]
    skipped = total - len(valid)
    if skipped:
        print(f"  Skipped {skipped}/{total} words with missing timestamps")

    # Compute total duration.
    if valid:
        total_duration = _word_end(max(valid, key=_word_end))
    else:
        total_duration = 0.0

    print(f"  Word stream: {total} words, {total_duration:.1f}s")

    # Step 1: Find takbeer clusters.
    takbeer_clusters = _detect_takbeer_clusters(word_stream)

    # Step 2: Find Fatiha regions (with duration cap + trailing window).
    fatiha_regions = _detect_fatiha_regions(word_stream)

    # Step 3: Build movement zones.
    movement_zones = _detect_movement_zones(word_stream, takbeer_clusters)

    # Step 4: Annotate every word with its zone.
    annotated = _annotate_zones(word_stream, fatiha_regions, movement_zones)

    # Step 5: Build per-rakat windows (uses significant-boundary logic).
    rakat_windows = _build_rakat_windows(
        word_stream, fatiha_regions, movement_zones, config,
    )

    n_rakats = len(rakat_windows)
    print(f"\n  Found {len(fatiha_regions)} Fatiha regions -> {n_rakats} rakats")
    print(f"  Detected {len(takbeer_clusters)} takbeer clusters")

    # Build result.
    result = StructuredRecording(
        word_stream=annotated,
        rakat_windows=rakat_windows,
        movement_zones=movement_zones,
        total_duration_s=total_duration,
        n_rakats=n_rakats,
    )

    # Save structure.json for debugging.
    output_dir = config.get("output", {}).get("directory", "output/")
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "structure.json")

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result.to_dict(), f, indent=2, ensure_ascii=False)

    print(f"  Saved: {output_path}")

    return result
