"""
Stage 4: Frame Transitions

Renders transition frames between ayahs, surahs, and rakats.
Supports dissolve (cross-fade) and fade-to-black transitions.

Transitions are computed as blending operations on PIL Image objects.
At 30fps, a 400ms dissolve = 12 blended frames.
"""

from __future__ import annotations

from PIL import Image


# ─── Constants ──────────────────────────────────────────────────────

FPS = 30
DEFAULT_BLACK = (5, 13, 26)  # dark navy, not pure black


# ─── Transition types ───────────────────────────────────────────────


def dissolve(
    frame_a: Image.Image,
    frame_b: Image.Image,
    progress: float,
) -> Image.Image:
    """
    Cross-dissolve between two frames.

    Args:
        frame_a: The outgoing frame.
        frame_b: The incoming frame.
        progress: 0.0 = fully A, 1.0 = fully B.

    Returns:
        Blended frame.
    """
    progress = max(0.0, min(1.0, progress))
    return Image.blend(frame_a, frame_b, alpha=progress)


def fade_to_black(
    frame_a: Image.Image,
    frame_b: Image.Image,
    progress: float,
    black_color: tuple[int, int, int] = DEFAULT_BLACK,
    black_hold_ratio: float = 0.0,
) -> Image.Image:
    """
    Fade A to black, optionally hold, then fade black to B.

    Args:
        frame_a: The outgoing frame.
        frame_b: The incoming frame.
        progress: 0.0 = fully A, 1.0 = fully B.
        black_color: The "black" color (dark navy by default).
        black_hold_ratio: Fraction of the transition spent on black hold
                          (0.0 = no hold, centered in the transition).

    Returns:
        Blended frame.
    """
    progress = max(0.0, min(1.0, progress))
    black = Image.new("RGB", frame_a.size, black_color)

    if black_hold_ratio > 0:
        # Three phases: fade out, hold black, fade in
        fade_out_end = (1.0 - black_hold_ratio) / 2
        hold_end = fade_out_end + black_hold_ratio
        # fade_in runs from hold_end to 1.0

        if progress <= fade_out_end:
            # Phase 1: fade A to black
            alpha = progress / fade_out_end if fade_out_end > 0 else 1.0
            return Image.blend(frame_a, black, alpha=alpha)
        elif progress <= hold_end:
            # Phase 2: hold on black
            return black.copy()
        else:
            # Phase 3: fade black to B
            remaining = 1.0 - hold_end
            alpha = (progress - hold_end) / remaining if remaining > 0 else 1.0
            return Image.blend(black, frame_b, alpha=alpha)
    else:
        # Two phases: fade A to black, then black to B
        if progress < 0.5:
            alpha = progress * 2
            return Image.blend(frame_a, black, alpha=alpha)
        else:
            alpha = (progress - 0.5) * 2
            return Image.blend(black, frame_b, alpha=alpha)


# ─── Transition rendering ───────────────────────────────────────────


def compute_transition_frames(
    frame_a: Image.Image,
    frame_b: Image.Image,
    transition_config: dict,
    fps: int = FPS,
) -> list[Image.Image]:
    """
    Generate all transition frames between two content frames.

    Args:
        frame_a: Last frame of the outgoing content.
        frame_b: First frame of the incoming content.
        transition_config: Dict with {type, duration_ms, black_hold_ms?}.
        fps: Frames per second.

    Returns:
        List of transition frames (not including frame_a or frame_b themselves).
    """
    t_type = transition_config.get("type", "dissolve")
    duration_ms = transition_config.get("duration_ms", 400)
    num_frames = max(1, int(duration_ms * fps / 1000))

    frames = []

    if t_type == "dissolve":
        for i in range(1, num_frames + 1):
            progress = i / num_frames
            frames.append(dissolve(frame_a, frame_b, progress))

    elif t_type == "fade_to_black":
        black_hold_ms = transition_config.get("black_hold_ms", 0)
        hold_ratio = black_hold_ms / duration_ms if duration_ms > 0 else 0.0

        for i in range(1, num_frames + 1):
            progress = i / num_frames
            frames.append(
                fade_to_black(frame_a, frame_b, progress, black_hold_ratio=hold_ratio)
            )

    else:
        # Unknown transition type — hard cut (single frame)
        frames.append(frame_b.copy())

    return frames


def render_black_frame(
    width: int = 1920,
    height: int = 1080,
    color: tuple[int, int, int] = DEFAULT_BLACK,
) -> Image.Image:
    """Create a solid dark frame (for rakat labels, etc.)."""
    return Image.new("RGB", (width, height), color)


# ─── Transition config helpers ──────────────────────────────────────


def get_transition_config(
    theme: dict,
    transition_type: str,
) -> dict:
    """
    Get transition config from theme for a given transition type.

    Args:
        theme: Full theme dict (loaded from YAML).
        transition_type: "between_ayahs", "between_surahs", or "between_rakats".

    Returns:
        Transition config dict with {type, duration_ms, ...}.
    """
    transitions = theme.get("transitions", {})
    default = {"type": "dissolve", "duration_ms": 400}
    return transitions.get(transition_type, default)
