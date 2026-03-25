"""
Stage 3c: Mistake-Resilient Visual Tracking

Implements the forward-only visual cursor that tracks word-by-word
recitation through canonical Quran text. Detects reciter mistakes
(repeats, skips, stumbles) without letting them break the visual display.

Algorithm:
  The visual cursor only moves FORWARD through the canonical word list.
  When Whisper detects the reciter going backward (repeating a word),
  the visual stays frozen at its current position. When the reciter
  catches up or moves forward again, the visual resumes advancing.

Input:  - aligned_words: list of AlignedWord dicts from word_aligner
        - whisper_words: raw Whisper word dicts with timestamps
Output: - word_timeline: list of {text, start_ms, end_ms, status} dicts
        - mistakes: list of {type, word, at_ms, duration_ms} dicts
"""

import re
from dataclasses import dataclass, field

from qvp.quran.text_utils import normalize_arabic


# ─── Constants ──────────────────────────────────────────────────────

# Minimum similarity to consider a Whisper word matching a canonical word
MIN_MATCH_SIMILARITY = 0.50

# How many canonical words ahead to search for a match
FORWARD_SEARCH_WINDOW = 5

# Long silence threshold (ms) — visual freezes during long pauses
LONG_SILENCE_MS = 2000


# ─── Data model ─────────────────────────────────────────────────────


@dataclass
class WordEvent:
    """A single event in the word timeline."""

    text: str  # canonical Arabic word
    start_ms: int
    end_ms: int
    status: str  # "clean", "repeat_detected", "skip_detected", "resumed"
    visual_held: bool = False  # True if visual did NOT advance for this event

    def to_dict(self) -> dict:
        d = {
            "text": self.text,
            "start_ms": self.start_ms,
            "end_ms": self.end_ms,
            "status": self.status,
        }
        if self.visual_held:
            d["visual_held"] = True
        return d


@dataclass
class Mistake:
    """A detected reciter mistake."""

    type: str  # "repeat", "skip", "stumble"
    word: str  # the canonical word involved
    at_ms: int  # when the mistake was detected (ms)
    duration_ms: int  # how long the mistake lasted

    def to_dict(self) -> dict:
        return {
            "type": self.type,
            "word": self.word,
            "at_ms": self.at_ms,
            "duration_ms": self.duration_ms,
        }


@dataclass
class TrackingResult:
    """Complete result of mistake-resilient tracking for one ayah."""

    surah: int
    ayah: int
    word_timeline: list[WordEvent] = field(default_factory=list)
    mistakes: list[Mistake] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "ayah": f"{self.surah}:{self.ayah}",
            "words_timeline": [w.to_dict() for w in self.word_timeline],
            "mistakes": [m.to_dict() for m in self.mistakes],
        }


# ─── Arabic normalization ──────────────────────────────────────────


def _normalize_arabic(text: str) -> str:
    """Strip diacritics and normalize common Arabic character variations.

    Delegates to the shared ``normalize_arabic`` in ``qvp.quran.text_utils``.
    """
    return normalize_arabic(text)


def _word_similarity(word_a: str, word_b: str) -> float:
    """Compute normalized Levenshtein similarity between two Arabic words.

    Uses rapidfuzz (C++ backed) for faster computation.
    """
    from rapidfuzz.fuzz import ratio as fuzz_ratio

    norm_a = _normalize_arabic(word_a)
    norm_b = _normalize_arabic(word_b)

    if not norm_a or not norm_b:
        return 0.0

    # rapidfuzz returns 0-100, convert to 0.0-1.0
    return fuzz_ratio(norm_a, norm_b) / 100.0


# ─── Forward-only cursor ────────────────────────────────────────────


class MistakeResilientTracker:
    """
    Forward-only visual cursor through canonical Quran text.

    Processes Whisper words sequentially and matches them against
    the canonical word list. The visual position only advances
    forward — backward matches are logged as mistakes.
    """

    def __init__(self, canonical_words: list[str]):
        """
        Args:
            canonical_words: List of canonical Arabic words for the ayah
                             (with diacritics, in order).
        """
        self.canonical = canonical_words
        self.visual_position = 0  # current visual word index
        self.timeline: list[WordEvent] = []
        self.mistakes: list[Mistake] = []

    def process_whisper_word(self, whisper_word: dict) -> None:
        """
        Process a single Whisper word and update the visual cursor.

        Args:
            whisper_word: Dict with {word, start, end, probability}.
                          Times are in seconds.
        """
        w_text = whisper_word.get("word", "")
        w_start_ms = int(whisper_word.get("start", 0) * 1000)
        w_end_ms = int(whisper_word.get("end", 0) * 1000)

        if not w_text.strip():
            return

        # Try to match against canonical words starting from visual_position
        match_pos, match_score = self._find_best_match(w_text)

        if match_pos is None:
            # No match found — reciter said something unrecognizable
            # Visual stays frozen
            return

        if match_pos >= self.visual_position:
            # Forward movement (normal or skip ahead)
            if match_pos > self.visual_position:
                # Words between visual_position and match_pos were skipped
                for skip_idx in range(self.visual_position, match_pos):
                    if skip_idx < len(self.canonical):
                        self.mistakes.append(
                            Mistake(
                                type="skip",
                                word=self.canonical[skip_idx],
                                at_ms=w_start_ms,
                                duration_ms=0,
                            )
                        )

            # Normal forward advance
            self.timeline.append(
                WordEvent(
                    text=self.canonical[match_pos],
                    start_ms=w_start_ms,
                    end_ms=w_end_ms,
                    status="clean" if match_pos == self.visual_position else "resumed",
                )
            )
            self.visual_position = match_pos + 1

        else:
            # Backward match — MISTAKE DETECTED
            # Reciter went back (repeat/stumble)
            # Visual stays at current position (freeze)
            self.timeline.append(
                WordEvent(
                    text=self.canonical[match_pos],
                    start_ms=w_start_ms,
                    end_ms=w_end_ms,
                    status="repeat_detected",
                    visual_held=True,
                )
            )
            self.mistakes.append(
                Mistake(
                    type="repeat",
                    word=self.canonical[match_pos],
                    at_ms=w_start_ms,
                    duration_ms=w_end_ms - w_start_ms,
                )
            )

    def _find_best_match(
        self, whisper_text: str
    ) -> tuple[int | None, float]:
        """
        Find the best matching canonical word for a Whisper word.

        Searches forward from visual_position (primary) and also
        backward (to detect repeats).

        Returns:
            (canonical_index, similarity) or (None, 0.0) if no match.
        """
        best_pos = None
        best_score = 0.0

        # Search forward from visual_position
        search_end = min(
            self.visual_position + FORWARD_SEARCH_WINDOW,
            len(self.canonical),
        )
        for i in range(self.visual_position, search_end):
            score = _word_similarity(whisper_text, self.canonical[i])
            if score > best_score and score >= MIN_MATCH_SIMILARITY:
                best_score = score
                best_pos = i

        # Also search backward (to detect repeats)
        search_back_start = max(0, self.visual_position - FORWARD_SEARCH_WINDOW)
        for i in range(search_back_start, self.visual_position):
            score = _word_similarity(whisper_text, self.canonical[i])
            if score > best_score and score >= MIN_MATCH_SIMILARITY:
                best_score = score
                best_pos = i

        return best_pos, best_score

    def get_result(self, surah: int, ayah: int) -> TrackingResult:
        """Build the final tracking result."""
        return TrackingResult(
            surah=surah,
            ayah=ayah,
            word_timeline=self.timeline,
            mistakes=self.mistakes,
        )


# ─── Convenience functions ──────────────────────────────────────────


def track_ayah(
    surah: int,
    ayah: int,
    canonical_words: list[str],
    whisper_words: list[dict],
) -> TrackingResult:
    """
    Run mistake-resilient tracking for a single ayah.

    Args:
        surah: 1-based surah number.
        ayah: 1-based ayah number.
        canonical_words: List of canonical Arabic words for this ayah.
        whisper_words: List of Whisper word dicts {word, start, end, probability}.

    Returns:
        TrackingResult with word timeline and detected mistakes.
    """
    tracker = MistakeResilientTracker(canonical_words)

    for w in whisper_words:
        tracker.process_whisper_word(w)

    return tracker.get_result(surah, ayah)


def build_visual_timeline(
    aligned_words: list[dict],
    whisper_words: list[dict],
    surah: int,
    ayah: int,
) -> dict:
    """
    Build a complete visual timeline for an ayah.

    Combines aligned word timestamps with mistake-resilient tracking
    to produce the final timeline that drives frame rendering.

    This is the main integration point between word_aligner and
    mistake_tracker — it takes aligned words (which have canonical
    text + timestamps) and overlays mistake detection.

    Args:
        aligned_words: List of dicts from word_aligner.align_ayah_words().
        whisper_words: Raw Whisper word dicts.
        surah: 1-based surah number.
        ayah: 1-based ayah number.

    Returns:
        Dict with:
          - "ayah": "surah:ayah" string
          - "words": list of {text, start_ms, end_ms, status} for rendering
          - "mistakes": list of detected mistakes
          - "has_mistakes": bool
    """
    canonical_words = [w.get("text", "") for w in aligned_words]

    # Run mistake tracking
    result = track_ayah(surah, ayah, canonical_words, whisper_words)

    # Build the final word list for rendering:
    # Start with aligned timestamps, then overlay statuses from tracking
    render_words = []
    tracked_statuses = {}

    for event in result.word_timeline:
        # Map timeline events back to canonical word positions
        for i, canon in enumerate(canonical_words):
            if canon == event.text and i not in tracked_statuses:
                if not event.visual_held:
                    tracked_statuses[i] = event.status
                break

    for i, aw in enumerate(aligned_words):
        status = tracked_statuses.get(i, "clean")
        render_words.append({
            "text": aw.get("text", ""),
            "start_ms": aw.get("start_ms", 0),
            "end_ms": aw.get("end_ms", 0),
            "status": status,
        })

    return {
        "ayah": f"{surah}:{ayah}",
        "words": render_words,
        "mistakes": [m.to_dict() for m in result.mistakes],
        "has_mistakes": len(result.mistakes) > 0,
    }
