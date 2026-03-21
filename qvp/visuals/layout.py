"""
Stage 4: Arabic Text Layout Engine

Handles text positioning, RTL line breaking, and word position calculations
for rendering Quran text on 1920x1080 video frames.

Arabic text is reshaped with arabic-reshaper and reordered with python-bidi
for correct visual rendering. Words are laid out right-to-left with proper
line wrapping based on available width.

All coordinates are in pixels for a 1920x1080 canvas.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache

import arabic_reshaper
from bidi import get_display
from PIL import ImageFont


# ─── Constants ──────────────────────────────────────────────────────

FRAME_WIDTH = 1920
FRAME_HEIGHT = 1080
DEFAULT_ARABIC_SIZE = 46
DEFAULT_WORD_GAP = 16  # px gap between words
DEFAULT_LINE_HEIGHT_MULTIPLIER = 2.0
PADDING_X = 80  # horizontal padding from edges


# ─── Data model ─────────────────────────────────────────────────────


@dataclass
class WordPosition:
    """Position and size of a single word on the frame."""

    text: str  # original canonical Arabic text
    display_text: str  # reshaped + bidi-reordered text for rendering
    x: int  # left edge of the word bounding box
    y: int  # top edge of the word bounding box
    width: int  # pixel width of the word
    height: int  # pixel height of the word
    line: int  # which line this word is on (0-based)

    def center_x(self) -> int:
        return self.x + self.width // 2

    def baseline_y(self) -> int:
        return self.y + self.height

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "x": self.x,
            "y": self.y,
            "width": self.width,
            "height": self.height,
            "line": self.line,
        }


@dataclass
class LayoutResult:
    """Complete layout for one ayah's text on a frame."""

    words: list[WordPosition] = field(default_factory=list)
    total_height: int = 0  # total height of all lines
    num_lines: int = 0
    top_y: int = 0  # y of the first line


# ─── Font loading ───────────────────────────────────────────────────


def _find_font_path(font_name: str) -> str | None:
    """
    Search for a font file in common locations.

    Checks: fonts/ dir, system fonts, current directory.
    """
    search_dirs = []
    if os.environ.get("QVP_FONTS_DIR"):
        search_dirs.append(os.environ["QVP_FONTS_DIR"])
    search_dirs.extend([
        os.path.join(os.getcwd(), "fonts"),
        os.path.join(os.path.dirname(__file__), "..", "..", "fonts"),
    ])

    # Add system font directories
    if os.name == "nt":
        search_dirs.append(os.path.join(os.environ.get("WINDIR", "C:\\Windows"), "Fonts"))
    else:
        search_dirs.extend([
            "/usr/share/fonts",
            "/usr/local/share/fonts",
            os.path.expanduser("~/.fonts"),
            os.path.expanduser("~/.local/share/fonts"),
        ])

    for d in search_dirs:
        path = os.path.join(d, font_name)
        if os.path.isfile(path):
            return path

    return None


@lru_cache(maxsize=16)
def load_font(font_name: str, size: int) -> ImageFont.FreeTypeFont:
    """
    Load a TrueType font by name and size.

    Searches common font directories. Falls back to Pillow's default
    font if the specified font is not found.

    Args:
        font_name: Font filename (e.g., "Amiri-Regular.ttf").
        size: Font size in pixels.

    Returns:
        PIL ImageFont object.
    """
    path = _find_font_path(font_name)
    if path:
        return ImageFont.truetype(path, size)

    # Try loading by name directly (may work on some systems)
    try:
        return ImageFont.truetype(font_name, size)
    except OSError:
        pass

    # Fallback: default font at closest available size
    return ImageFont.load_default(size=size)


# ─── Arabic text shaping ────────────────────────────────────────────


def reshape_arabic(text: str) -> str:
    """
    Reshape and reorder Arabic text for correct visual rendering.

    Arabic text needs two transformations for rendering with Pillow:
    1. Reshaping: joining letters into their correct contextual forms
    2. Bidi reordering: converting logical RTL order to visual LTR order

    Args:
        text: Raw Arabic text (logical order).

    Returns:
        Reshaped and reordered text ready for Pillow rendering.
    """
    if not text or not text.strip():
        return text

    reshaped = arabic_reshaper.reshape(text)
    display = get_display(reshaped)
    return display


def measure_text(
    text: str,
    font: ImageFont.FreeTypeFont,
) -> tuple[int, int]:
    """
    Measure the pixel dimensions of rendered text.

    Args:
        text: Display text (already reshaped if Arabic).
        font: PIL font to measure with.

    Returns:
        (width, height) in pixels.
    """
    bbox = font.getbbox(text)
    width = bbox[2] - bbox[0]
    height = bbox[3] - bbox[1]
    return width, height


# ─── Line breaking ──────────────────────────────────────────────────


def _break_into_lines(
    words: list[str],
    display_words: list[str],
    font: ImageFont.FreeTypeFont,
    max_width: int,
    word_gap: int = DEFAULT_WORD_GAP,
) -> list[list[int]]:
    """
    Break words into lines that fit within max_width.

    Words are laid out right-to-left (Arabic), but we process them in
    logical order (first word = first in the ayah) and let the layout
    handle RTL positioning.

    Args:
        words: Original word texts.
        display_words: Reshaped display texts.
        font: Font for measuring.
        max_width: Maximum line width in pixels.
        word_gap: Pixel gap between words.

    Returns:
        List of lines, each containing word indices.
    """
    lines: list[list[int]] = []
    current_line: list[int] = []
    current_width = 0

    for i, display_text in enumerate(display_words):
        w, _ = measure_text(display_text, font)

        # Add gap if not the first word on the line
        needed = w + (word_gap if current_line else 0)

        if current_width + needed > max_width and current_line:
            # Start a new line
            lines.append(current_line)
            current_line = [i]
            current_width = w
        else:
            current_line.append(i)
            current_width += needed

    if current_line:
        lines.append(current_line)

    return lines


# ─── Main layout function ───────────────────────────────────────────


def _make_ayah_marker(ayah_num: int) -> str:
    """
    Build the inline ayah ending marker string.

    Uses the Arabic end-of-ayah sign U+06DD followed by the ayah number
    rendered in Eastern Arabic (Unicode) numerals.
    """
    eastern_digits = "٠١٢٣٤٥٦٧٨٩"
    num_str = "".join(eastern_digits[int(d)] for d in str(ayah_num))
    return f"\u06DD{num_str}"


def layout_ayah_words(
    words: list[str],
    font: ImageFont.FreeTypeFont | None = None,
    font_name: str = "Amiri-Regular.ttf",
    font_size: int = DEFAULT_ARABIC_SIZE,
    vertical_position: float = 0.38,
    word_gap: int = DEFAULT_WORD_GAP,
    line_height_multiplier: float = DEFAULT_LINE_HEIGHT_MULTIPLIER,
    frame_width: int = FRAME_WIDTH,
    frame_height: int = FRAME_HEIGHT,
    padding_x: int = PADDING_X,
    ayah_num: int | None = None,
) -> LayoutResult:
    """
    Compute positions for all words of an ayah on a video frame.

    Words are centered on each line and laid out right-to-left (RTL).
    Lines are vertically centered around the specified vertical_position.

    When *ayah_num* is provided, an ayah ending marker (e.g. ۝٣) is
    appended as an extra "word" at the end of the word list before layout
    computation so that it participates in line-breaking naturally.

    Args:
        words: List of canonical Arabic word strings.
        font: Pre-loaded font (if None, loads from font_name + font_size).
        font_name: Font filename to load.
        font_size: Font size in pixels.
        vertical_position: Vertical center as fraction of frame height (0.0=top, 1.0=bottom).
        word_gap: Pixel gap between words.
        line_height_multiplier: Line height as multiplier of font size.
        frame_width: Frame width in pixels.
        frame_height: Frame height in pixels.
        padding_x: Horizontal padding from frame edges.
        ayah_num: If provided, append an ayah ending marker word.

    Returns:
        LayoutResult with word positions.
    """
    if not words:
        return LayoutResult()

    if font is None:
        font = load_font(font_name, font_size)

    # Optionally append the ayah ending marker as an extra word
    all_words = list(words)
    if ayah_num is not None:
        all_words.append(_make_ayah_marker(ayah_num))

    max_width = frame_width - 2 * padding_x

    # Reshape each word for display
    display_words = [reshape_arabic(w) for w in all_words]

    # Measure each word
    word_sizes = [measure_text(dw, font) for dw in display_words]
    line_height = int(font_size * line_height_multiplier)

    # Break into lines
    lines = _break_into_lines(all_words, display_words, font, max_width, word_gap)
    num_lines = len(lines)
    total_height = num_lines * line_height

    # Vertical centering
    center_y = int(frame_height * vertical_position)
    top_y = center_y - total_height // 2

    # Position each word
    positions = [None] * len(all_words)

    for line_idx, line_word_indices in enumerate(lines):
        # Calculate total width of this line
        line_width = sum(word_sizes[wi][0] for wi in line_word_indices)
        line_width += word_gap * (len(line_word_indices) - 1)

        # Center the line horizontally
        line_start_x = (frame_width - line_width) // 2

        # Layout words RIGHT-to-LEFT within the line
        # In Arabic, the first word of the ayah appears on the right.
        # We reverse the order for RTL positioning.
        cursor_x = line_start_x + line_width  # start from right edge
        y = top_y + line_idx * line_height

        for wi in line_word_indices:
            w_width, w_height = word_sizes[wi]
            cursor_x -= w_width  # move left by word width

            positions[wi] = WordPosition(
                text=all_words[wi],
                display_text=display_words[wi],
                x=cursor_x,
                y=y,
                width=w_width,
                height=w_height,
                line=line_idx,
            )

            cursor_x -= word_gap  # gap between words

    result = LayoutResult(
        words=[p for p in positions if p is not None],
        total_height=total_height,
        num_lines=num_lines,
        top_y=top_y,
    )

    return result


# ─── Special card layouts ────────────────────────────────────────────


def layout_centered_text(
    text: str,
    font: ImageFont.FreeTypeFont,
    frame_width: int = FRAME_WIDTH,
    frame_height: int = FRAME_HEIGHT,
    vertical_position: float = 0.45,
) -> tuple[str, int, int]:
    """
    Layout a single centered text (for Bismillah cards, Ameen cards, etc.).

    Returns:
        (display_text, x, y) — reshaped text and its top-left position.
    """
    display_text = reshape_arabic(text)
    w, h = measure_text(display_text, font)
    x = (frame_width - w) // 2
    y = int(frame_height * vertical_position) - h // 2
    return display_text, x, y


def layout_surah_badge(
    surah_name: str,
    font: ImageFont.FreeTypeFont,
    frame_width: int = FRAME_WIDTH,
    y_position: int = 20,
) -> tuple[str, int, int]:
    """
    Layout the surah name badge at the top of the frame.

    Returns:
        (display_text, x, y)
    """
    display_text = reshape_arabic(surah_name)
    w, h = measure_text(display_text, font)
    x = (frame_width - w) // 2
    return display_text, x, y_position


def layout_ayah_number(
    ayah_num: int,
    total_ayahs: int,
    font: ImageFont.FreeTypeFont,
    frame_width: int = FRAME_WIDTH,
    y_position: int = 44,
) -> tuple[str, int, int]:
    """
    Layout the ayah number indicator.

    Returns:
        (text, x, y)
    """
    text = f"{ayah_num} / {total_ayahs}"
    w, h = measure_text(text, font)
    x = (frame_width - w) // 2
    return text, x, y_position
