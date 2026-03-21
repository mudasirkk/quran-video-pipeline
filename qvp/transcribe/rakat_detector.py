"""
Stage 2b: Rakat Boundary Detection

Detects rakat boundaries by finding Al-Fatiha recitations in the
classified segments. Every rakat begins with Al-Fatiha, so each
occurrence marks a new rakat.

Output: list of rakat boundary dicts with {rakat, start_ms, end_ms, fatiha_segment_id}
"""

from dataclasses import dataclass


# ─── Al-Fatiha reference text (key phrases) ──────────────────────────

# These are distinctive phrases from Al-Fatiha used for detection.
# We check normalized text, so diacritics are stripped before matching.
AL_FATIHA_PHRASES = [
    "الحمد لله رب العالمين",
    "الرحمن الرحيم",
    "مالك يوم الدين",
    "ملك يوم الدين",
    "اياك نعبد واياك نستعين",
    "اهدنا الصراط المستقيم",
    "صراط الذين انعمت عليهم",
    "غير المغضوب عليهم ولا الضالين",
]

# Minimum number of matching phrases to consider a segment as Al-Fatiha
MIN_FATIHA_PHRASE_MATCHES = 3


# ─── Data model ──────────────────────────────────────────────────────


@dataclass
class RakatBoundary:
    """A detected rakat boundary."""

    rakat: int  # 1-based rakat number
    start_ms: int  # start of the rakat (start of the Al-Fatiha segment)
    end_ms: int  # end of the last segment in this rakat
    fatiha_segment_id: int  # ID of the segment containing Al-Fatiha

    def to_dict(self) -> dict:
        return {
            "rakat": self.rakat,
            "start_ms": self.start_ms,
            "end_ms": self.end_ms,
            "fatiha_segment_id": self.fatiha_segment_id,
        }


# ─── Detection logic ─────────────────────────────────────────────────


def _normalize_arabic(text: str) -> str:
    """Strip diacritics and normalize common Arabic character variations."""
    import re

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


def is_fatiha(text: str, min_matches: int = MIN_FATIHA_PHRASE_MATCHES) -> bool:
    """
    Check if text contains enough Al-Fatiha phrases to be considered
    a Fatiha recitation.

    Args:
        text: Transcribed text (may include diacritics).
        min_matches: Minimum number of Fatiha phrases that must match.

    Returns:
        True if the text likely contains Al-Fatiha.
    """
    if not text or not text.strip():
        return False

    norm_text = _normalize_arabic(text)
    matches = sum(
        1 for phrase in AL_FATIHA_PHRASES if _normalize_arabic(phrase) in norm_text
    )
    return matches >= min_matches


def find_fatiha_segments(classified: list[dict]) -> list[int]:
    """
    Find indices of segments that contain Al-Fatiha recitation.

    Args:
        classified: List of classified segment dicts from Stage 2a.

    Returns:
        List of indices into the classified list where Al-Fatiha was detected.
    """
    fatiha_indices = []
    for i, seg in enumerate(classified):
        if seg.get("type") == "recitation" and is_fatiha(seg.get("text", "")):
            fatiha_indices.append(i)
    return fatiha_indices


def build_rakat_boundaries(
    classified: list[dict],
    fatiha_indices: list[int],
) -> list[RakatBoundary]:
    """
    Build rakat boundaries from classified segments and Fatiha locations.

    Each Fatiha marks the start of a new rakat. The rakat extends from
    the Fatiha segment to just before the next Fatiha (or end of audio).

    Args:
        classified: List of classified segment dicts.
        fatiha_indices: Indices of Fatiha segments in the classified list.

    Returns:
        List of RakatBoundary objects.
    """
    if not fatiha_indices or not classified:
        return []

    boundaries = []

    for rakat_num, fatiha_idx in enumerate(fatiha_indices, start=1):
        fatiha_seg = classified[fatiha_idx]
        start_ms = fatiha_seg["start_ms"]
        fatiha_segment_id = fatiha_seg["id"]

        # Rakat ends just before the next Fatiha, or at the end of all segments
        if rakat_num < len(fatiha_indices):
            next_fatiha_idx = fatiha_indices[rakat_num]
            # End at the last segment before the next Fatiha
            end_idx = next_fatiha_idx - 1
            if end_idx < fatiha_idx:
                end_idx = fatiha_idx
            end_ms = classified[end_idx]["end_ms"]
        else:
            # Last rakat extends to end of all segments
            end_ms = classified[-1]["end_ms"]

        boundaries.append(
            RakatBoundary(
                rakat=rakat_num,
                start_ms=start_ms,
                end_ms=end_ms,
                fatiha_segment_id=fatiha_segment_id,
            )
        )

    return boundaries


# ─── Entry point ──────────────────────────────────────────────────────


def detect_rakat_boundaries(classified: list[dict]) -> list[dict]:
    """
    Main entry point for Stage 2b. Called by pipeline.py.

    Scans classified segments for Al-Fatiha occurrences to determine
    rakat boundaries.

    Args:
        classified: List of classified segment dicts from transcribe_segments().

    Returns:
        List of rakat boundary dicts.
    """
    print("  Scanning for Al-Fatiha to detect rakat boundaries...")

    fatiha_indices = find_fatiha_segments(classified)
    print(f"  Found {len(fatiha_indices)} Al-Fatiha recitations")

    boundaries = build_rakat_boundaries(classified, fatiha_indices)
    boundary_dicts = [b.to_dict() for b in boundaries]

    for b in boundaries:
        duration_s = (b.end_ms - b.start_ms) / 1000
        print(f"    Rakat {b.rakat}: {b.start_ms}ms-{b.end_ms}ms ({duration_s:.1f}s)")

    return boundary_dicts
