"""
Stage 4: Word Highlight Animation Logic

Manages word states (upcoming / active / passed) and computes the glow
sweep animation progress for each word at any given time.

The highlight system drives the visual cursor across the ayah text:
- UPCOMING: word hasn't been reached yet (dim)
- ACTIVE: word is currently being recited (gold + sweep underline)
- PASSED: word has been recited (medium color + faded underline)

The underline "sweep" is a progress value from 0.0 to 1.0 that animates
right-to-left across the active word, synced to recitation timing.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


# ─── Word states ────────────────────────────────────────────────────


class WordState(Enum):
    UPCOMING = "upcoming"
    ACTIVE = "active"
    PASSED = "passed"


@dataclass
class WordHighlight:
    """Highlight state for a single word at a point in time."""

    state: WordState
    sweep_progress: float = 0.0  # 0.0–1.0, only meaningful when ACTIVE
    text: str = ""
    index: int = 0

    @property
    def is_active(self) -> bool:
        return self.state == WordState.ACTIVE

    @property
    def is_passed(self) -> bool:
        return self.state == WordState.PASSED


# ─── Easing functions ───────────────────────────────────────────────


def ease_out(t: float) -> float:
    """Ease-out curve: fast start, slow finish."""
    return 1.0 - (1.0 - t) ** 2


def ease_in_out(t: float) -> float:
    """Ease-in-out curve: smooth start and finish."""
    if t < 0.5:
        return 2.0 * t * t
    return 1.0 - (-2.0 * t + 2.0) ** 2 / 2.0


def linear(t: float) -> float:
    """Linear: no easing."""
    return t


EASING_FUNCTIONS = {
    "linear": linear,
    "ease-out": ease_out,
    "ease-in-out": ease_in_out,
}


# ─── Highlight computation ──────────────────────────────────────────


def compute_word_states(
    words: list[dict],
    current_time_ms: int,
    easing: str = "ease-out",
) -> list[WordHighlight]:
    """
    Compute the highlight state of each word at a given time.

    Args:
        words: List of word dicts with {text, start_ms, end_ms}.
        current_time_ms: Current playback time in milliseconds.
        easing: Easing function name for the sweep animation.

    Returns:
        List of WordHighlight objects, one per word.
    """
    ease_fn = EASING_FUNCTIONS.get(easing, ease_out)
    highlights = []

    for i, word in enumerate(words):
        text = word.get("text", "")
        start_ms = word.get("start_ms", 0)
        end_ms = word.get("end_ms", 0)

        if current_time_ms < start_ms:
            # Word hasn't started yet
            highlights.append(
                WordHighlight(state=WordState.UPCOMING, text=text, index=i)
            )
        elif current_time_ms <= end_ms:
            # Word is currently active
            duration = end_ms - start_ms
            if duration > 0:
                raw_progress = (current_time_ms - start_ms) / duration
                progress = ease_fn(min(1.0, max(0.0, raw_progress)))
            else:
                progress = 1.0

            highlights.append(
                WordHighlight(
                    state=WordState.ACTIVE,
                    sweep_progress=progress,
                    text=text,
                    index=i,
                )
            )
        else:
            # Word has been passed
            highlights.append(
                WordHighlight(
                    state=WordState.PASSED,
                    sweep_progress=1.0,
                    text=text,
                    index=i,
                )
            )

    return highlights


def get_active_word_index(highlights: list[WordHighlight]) -> int | None:
    """Return the index of the currently active word, or None."""
    for h in highlights:
        if h.state == WordState.ACTIVE:
            return h.index
    return None


def compute_ayah_progress(
    words: list[dict],
    current_time_ms: int,
) -> float:
    """
    Compute overall progress through the ayah (0.0 to 1.0).

    Used for the progress bar.
    """
    if not words:
        return 0.0

    first_start = words[0].get("start_ms", 0)
    last_end = words[-1].get("end_ms", 0)
    total_duration = last_end - first_start

    if total_duration <= 0:
        return 0.0

    elapsed = current_time_ms - first_start
    return min(1.0, max(0.0, elapsed / total_duration))
