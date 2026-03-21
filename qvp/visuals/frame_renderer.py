"""
Stage 4: Core Frame Renderer

Renders 1920x1080 video frames with word-by-word highlighted Quran text
using Pillow. Each frame shows the current ayah with the active word
illuminated by a golden glow sweep underline.

Ties together:
- layout.py: word positioning and Arabic text shaping
- word_highlight.py: word state computation and sweep progress
- transitions.py: inter-ayah/surah/rakat transitions
- Theme YAML: colors, fonts, layout settings

Frame types:
- Ayah frame: word-by-word highlighted Quran text
- Bismillah card: decorative "Now entering Surah X" transition
- Ameen card: brief "Ameen" overlay
- Rakat label: "End of Rakat N" on black
"""

from __future__ import annotations

import logging
import math
import os
from functools import lru_cache

import yaml
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from qvp.visuals.layout import (
    FRAME_HEIGHT,
    FRAME_WIDTH,
    LayoutResult,
    layout_ayah_words,
    layout_centered_text,
    layout_surah_badge,
    layout_ayah_number,
    load_font,
    measure_text,
    reshape_arabic,
)
from qvp.visuals.transitions import compute_transition_frames
from qvp.visuals.word_highlight import (
    WordHighlight,
    WordState,
    compute_ayah_progress,
    compute_word_states,
)

logger = logging.getLogger(__name__)


# ─── Theme loading ──────────────────────────────────────────────────


def _hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    """Convert hex color string to RGB tuple."""
    hex_color = hex_color.lstrip("#")
    if len(hex_color) == 3:
        hex_color = "".join(c * 2 for c in hex_color)
    return (
        int(hex_color[0:2], 16),
        int(hex_color[2:4], 16),
        int(hex_color[4:6], 16),
    )


def _hex_to_rgba(hex_color: str, alpha: int = 255) -> tuple[int, int, int, int]:
    """Convert hex color string to RGBA tuple."""
    r, g, b = _hex_to_rgb(hex_color)
    return (r, g, b, alpha)


def load_theme(theme_path: str) -> dict:
    """Load a theme YAML file."""
    with open(theme_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def find_theme(theme_name: str) -> str:
    """
    Find a theme file by name.

    Searches the built-in themes directory.
    """
    themes_dir = os.path.join(os.path.dirname(__file__), "themes")
    # Try exact filename
    path = os.path.join(themes_dir, theme_name)
    if os.path.isfile(path):
        return path
    # Try with .yaml extension
    path = os.path.join(themes_dir, theme_name + ".yaml")
    if os.path.isfile(path):
        return path
    # Try slug match
    for f in os.listdir(themes_dir):
        if f.endswith(".yaml") and f.replace(".yaml", "").replace("-", " ").lower() == theme_name.lower():
            return os.path.join(themes_dir, f)
    raise FileNotFoundError(f"Theme not found: {theme_name}")


DEFAULT_THEME_NAME = "midnight-navy"


def get_default_theme() -> dict:
    """Load the default theme."""
    return load_theme(find_theme(DEFAULT_THEME_NAME))


# ─── Theme color accessors ──────────────────────────────────────────


def _color(theme: dict, key: str, default: str = "#ffffff") -> tuple[int, int, int]:
    """Get an RGB color from the theme."""
    colors = theme.get("colors", {})
    hex_val = colors.get(key, default)
    if isinstance(hex_val, list):
        hex_val = hex_val[0]
    return _hex_to_rgb(hex_val)


def _font(theme: dict, key: str, size_key: str) -> ImageFont.FreeTypeFont:
    """Load a font from the theme."""
    typo = theme.get("typography", {})
    font_name = typo.get(key, "Amiri-Regular.ttf")
    font_size = typo.get(size_key, 46)
    return load_font(font_name, font_size)


# ─── Background rendering ───────────────────────────────────────────


def render_background(theme: dict) -> Image.Image:
    """
    Render the frame background from theme settings.

    Supports solid color and radial gradient backgrounds.
    """
    colors = theme.get("colors", {})
    bg_color = _hex_to_rgb(colors.get("background", "#050d1a"))
    img = Image.new("RGB", (FRAME_WIDTH, FRAME_HEIGHT), bg_color)

    # Radial gradient
    gradient = colors.get("background_gradient", {})
    if gradient and gradient.get("type") == "radial":
        center_color = _hex_to_rgb(gradient.get("center", colors.get("background", "#0a1628")))
        edge_color = _hex_to_rgb(gradient.get("edge", colors.get("background", "#050d1a")))

        # Simple radial gradient approximation
        cx, cy = FRAME_WIDTH // 2, FRAME_HEIGHT // 2
        max_dist = (cx**2 + cy**2) ** 0.5

        gradient_img = Image.new("RGB", (FRAME_WIDTH, FRAME_HEIGHT), edge_color)
        draw = ImageDraw.Draw(gradient_img)

        # Draw concentric ellipses for gradient (coarse but fast)
        steps = 20
        for i in range(steps, 0, -1):
            ratio = i / steps
            r = int(ratio * 255)
            color = tuple(
                int(center_color[c] * ratio + edge_color[c] * (1 - ratio))
                for c in range(3)
            )
            rx = int(cx * ratio * 1.5)
            ry = int(cy * ratio * 1.2)
            draw.ellipse(
                [cx - rx, cy - ry, cx + rx, cy + ry],
                fill=color,
            )

        img = gradient_img

    return img


# ─── Underline / glow rendering ─────────────────────────────────────


def _draw_underline(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    width: int,
    height: int,
    color: tuple[int, int, int],
    progress: float = 1.0,
    underline_height: int = 3,
) -> None:
    """
    Draw an underline beneath a word with sweep progress.

    The underline sweeps from right to left (RTL for Arabic).
    progress=0.0 means no underline, 1.0 means full underline.
    """
    if progress <= 0:
        return

    underline_y = y + height + 2
    full_width = width

    # RTL sweep: starts from right edge, grows leftward
    sweep_width = int(full_width * progress)
    right_edge = x + full_width
    left_edge = right_edge - sweep_width

    draw.rectangle(
        [left_edge, underline_y, right_edge, underline_y + underline_height],
        fill=color,
    )


def _draw_glow_underline(
    img: Image.Image,
    x: int,
    y: int,
    width: int,
    height: int,
    color: tuple[int, int, int],
    progress: float = 1.0,
    underline_height: int = 3,
    blur_radius: int = 8,
    intensity: float = 0.4,
) -> Image.Image:
    """
    Draw a glowing underline with blur effect.

    Creates the glow on a separate layer and composites it.
    """
    if progress <= 0 or intensity <= 0:
        return img

    # Create glow layer
    glow = Image.new("RGBA", img.size, (0, 0, 0, 0))
    glow_draw = ImageDraw.Draw(glow)

    underline_y = y + height + 2
    sweep_width = int(width * progress)
    right_edge = x + width
    left_edge = right_edge - sweep_width

    glow_alpha = int(255 * intensity)
    glow_color = (*color, glow_alpha)

    glow_draw.rectangle(
        [left_edge, underline_y - 2, right_edge, underline_y + underline_height + 2],
        fill=glow_color,
    )

    # Blur the glow
    glow = glow.filter(ImageFilter.GaussianBlur(radius=blur_radius))

    # Composite onto main image
    img_rgba = img.convert("RGBA")
    img_rgba = Image.alpha_composite(img_rgba, glow)
    return img_rgba.convert("RGB")


# ─── Word rendering ─────────────────────────────────────────────────


def _draw_word(
    draw: ImageDraw.ImageDraw,
    display_text: str,
    x: int,
    y: int,
    color: tuple[int, int, int],
    font: ImageFont.FreeTypeFont,
) -> None:
    """Draw a single word at the given position."""
    draw.text((x, y), display_text, fill=color, font=font)


# ─── Ornament rendering ─────────────────────────────────────────────


def _draw_ornament(
    draw: ImageDraw.ImageDraw,
    y: int,
    color: tuple[int, int, int],
    width: int = 300,
    frame_width: int = FRAME_WIDTH,
) -> None:
    """Draw a centered horizontal ornamental line."""
    cx = frame_width // 2
    left = cx - width // 2
    right = cx + width // 2

    # Main line
    draw.line([(left, y), (right, y)], fill=color, width=1)

    # Small diamond in center
    diamond_size = 3
    draw.polygon(
        [
            (cx, y - diamond_size),
            (cx + diamond_size, y),
            (cx, y + diamond_size),
            (cx - diamond_size, y),
        ],
        fill=color,
    )


# ─── Progress bar rendering ─────────────────────────────────────────


def _draw_progress_bar(
    draw: ImageDraw.ImageDraw,
    progress: float,
    theme: dict,
    frame_width: int = FRAME_WIDTH,
    frame_height: int = FRAME_HEIGHT,
) -> None:
    """Draw the progress bar at the bottom of the frame."""
    bar_height = 3
    bar_y = frame_height - 25
    margin = 20

    # Track
    bg_color = _color(theme, "progress_bar_bg", "#1a2a3a")
    draw.rectangle(
        [margin, bar_y, frame_width - margin, bar_y + bar_height],
        fill=bg_color,
    )

    # Fill
    fill_colors = theme.get("colors", {}).get("progress_bar_fill", ["#2a5080", "#4a90d9"])
    if isinstance(fill_colors, list):
        fill_color = _hex_to_rgb(fill_colors[0])
    else:
        fill_color = _hex_to_rgb(fill_colors)

    fill_width = int((frame_width - 2 * margin) * progress)
    if fill_width > 0:
        draw.rectangle(
            [margin, bar_y, margin + fill_width, bar_y + bar_height],
            fill=fill_color,
        )


# ─── Main frame rendering ───────────────────────────────────────────


def render_ayah_frame(
    words: list[dict],
    current_time_ms: int,
    theme: dict,
    surah_name: str = "",
    ayah_num: int = 0,
    total_ayahs: int = 0,
    english_text: str = "",
    overall_progress: float = 0.0,
    layout_cache: LayoutResult | None = None,
) -> Image.Image:
    """
    Render a single video frame showing the current state of ayah recitation.

    Args:
        words: List of word dicts with {text, start_ms, end_ms}.
        current_time_ms: Current playback time in ms.
        theme: Loaded theme dict.
        surah_name: Arabic surah name for the badge.
        ayah_num: Current ayah number.
        total_ayahs: Total ayahs in the surah.
        english_text: English translation text.
        overall_progress: Overall progress (0.0–1.0) for progress bar.
        layout_cache: Pre-computed layout (avoids re-computing every frame).

    Returns:
        PIL Image (1920x1080 RGB).
    """
    # Background
    img = render_background(theme)
    draw = ImageDraw.Draw(img)

    layout_cfg = theme.get("layout", {})
    typo = theme.get("typography", {})
    colors = theme.get("colors", {})
    animation = theme.get("animation", {})

    arabic_font = _font(theme, "arabic_font", "arabic_size")
    arabic_size = typo.get("arabic_size", 46)

    # Compute word layout
    if layout_cache is None:
        word_texts = [w.get("text", "") for w in words]
        layout_cache = layout_ayah_words(
            word_texts,
            font=arabic_font,
            vertical_position=layout_cfg.get("arabic_vertical_position", 0.38),
            line_height_multiplier=typo.get("arabic_line_height", 2.0),
        )

    # Compute word highlight states
    easing = animation.get("underline_easing", "ease-out")
    highlights = compute_word_states(words, current_time_ms, easing=easing)

    # Color config
    upcoming_color = _color(theme, "arabic_upcoming", "#5a6a80")
    active_color = _color(theme, "arabic_active", "#e8d5a3")
    passed_color = _color(theme, "arabic_passed", "#8a9ab0")
    underline_color = _color(theme, "underline_color", "#e8d5a3")
    underline_passed_color = _color(theme, "underline_passed_color", "#4a6a8a")
    glow_color_rgb = _color(theme, "glow_color", "#e8d5a3")
    glow_intensity = colors.get("glow_intensity", 0.4)
    underline_height = animation.get("underline_height_px", 3)
    glow_blur = animation.get("glow_blur_radius", 8)

    # Draw ornaments
    if layout_cfg.get("show_ornaments", True):
        ornament_color = _color(theme, "ornament", "#2a5080")
        ornament_width = layout_cfg.get("ornament_width", 300)
        # Top ornament: just above the text
        top_orn_y = layout_cache.top_y - 20 if layout_cache.top_y > 30 else 62
        _draw_ornament(draw, top_orn_y, ornament_color, ornament_width)
        # Bottom ornament: below the text
        bottom_orn_y = layout_cache.top_y + layout_cache.total_height + 20
        if bottom_orn_y < FRAME_HEIGHT - 150:
            _draw_ornament(draw, bottom_orn_y, ornament_color, ornament_width)

    # Draw surah badge
    if layout_cfg.get("show_surah_badge", True) and surah_name:
        badge_font = load_font(
            typo.get("english_font", "Inter-Light.ttf"),
            max(11, typo.get("english_size", 17) - 4),
        )
        badge_color = _color(theme, "surah_badge", "#4a7db5")
        badge_text, bx, by = layout_surah_badge(surah_name, badge_font)
        draw.text((bx, by), badge_text, fill=badge_color, font=badge_font)

    # Draw ayah number
    if layout_cfg.get("show_ayah_number", True) and ayah_num > 0:
        num_font = load_font(
            typo.get("english_font", "Inter-Light.ttf"),
            max(10, typo.get("english_size", 17) - 5),
        )
        num_color = _color(theme, "ayah_number", "#3a5a7a")
        num_text, nx, ny = layout_ayah_number(ayah_num, total_ayahs, num_font)
        draw.text((nx, ny), num_text, fill=num_color, font=num_font)

    # Draw each word
    for i, wp in enumerate(layout_cache.words):
        if i >= len(highlights):
            break

        h = highlights[i]

        # Determine color and underline based on state
        if h.state == WordState.UPCOMING:
            word_color = upcoming_color
        elif h.state == WordState.ACTIVE:
            word_color = active_color
        elif h.state == WordState.PASSED:
            word_color = passed_color
        else:
            word_color = upcoming_color

        # Draw the word text
        _draw_word(draw, wp.display_text, wp.x, wp.y, word_color, arabic_font)

        # Draw underline for active/passed words
        if h.state == WordState.ACTIVE:
            # Active glow underline with sweep
            img = _draw_glow_underline(
                img, wp.x, wp.y, wp.width, wp.height,
                glow_color_rgb, h.sweep_progress,
                underline_height, glow_blur, glow_intensity,
            )
            # Re-create draw since image may have been replaced
            draw = ImageDraw.Draw(img)
            # Solid underline on top of glow
            _draw_underline(
                draw, wp.x, wp.y, wp.width, wp.height,
                underline_color, h.sweep_progress, underline_height,
            )
        elif h.state == WordState.PASSED:
            # Faded underline for passed words
            _draw_underline(
                draw, wp.x, wp.y, wp.width, wp.height,
                underline_passed_color, 1.0, underline_height,
            )

    # Draw English translation
    if layout_cfg.get("show_translation", True) and english_text:
        eng_font = _font(theme, "english_font", "english_size")
        eng_color = _color(theme, "english_text", "#5a7090")
        eng_y_pos = layout_cfg.get("english_vertical_position", 0.72)
        eng_display = english_text
        eng_w, eng_h = measure_text(eng_display, eng_font)
        eng_x = (FRAME_WIDTH - eng_w) // 2
        eng_y = int(FRAME_HEIGHT * eng_y_pos) - eng_h // 2
        draw.text((eng_x, eng_y), eng_display, fill=eng_color, font=eng_font)

    # Draw progress bar
    if layout_cfg.get("show_progress_bar", True):
        ayah_progress = compute_ayah_progress(words, current_time_ms)
        combined_progress = overall_progress + ayah_progress * 0.01
        _draw_progress_bar(draw, min(1.0, combined_progress), theme)

    return img


# ─── Special card frames ────────────────────────────────────────────


def render_bismillah_card(
    surah_name: str,
    surah_num: int,
    theme: dict,
) -> Image.Image:
    """
    Render a decorative "Now entering Surah X" bismillah card.

    Shows bismillah text and the surah name centered on the frame.
    """
    colors = theme.get("colors", {})
    bg_color = _hex_to_rgb(colors.get("bismillah_card_bg", colors.get("background", "#0a1628")))
    text_color = _hex_to_rgb(colors.get("bismillah_card_text", "#e8d5a3"))

    img = Image.new("RGB", (FRAME_WIDTH, FRAME_HEIGHT), bg_color)
    draw = ImageDraw.Draw(img)

    typo = theme.get("typography", {})
    arabic_font = load_font(typo.get("arabic_font", "Amiri-Regular.ttf"), 52)
    label_font = load_font(typo.get("english_font", "Inter-Light.ttf"), 16)

    # Bismillah text
    bismillah = "بِسْمِ ٱللَّهِ ٱلرَّحْمَـٰنِ ٱلرَّحِيمِ"
    display, bx, by = layout_centered_text(bismillah, arabic_font, vertical_position=0.40)
    draw.text((bx, by), display, fill=text_color, font=arabic_font)

    # Surah name below
    surah_display, sx, sy = layout_centered_text(surah_name, arabic_font, vertical_position=0.55)
    draw.text((sx, sy), surah_display, fill=text_color, font=arabic_font)

    # Ornament
    ornament_color = _color(theme, "ornament", "#2a5080")
    _draw_ornament(draw, by - 20, ornament_color, 300)
    _draw_ornament(draw, sy + 60, ornament_color, 300)

    return img


def render_ameen_card(theme: dict) -> Image.Image:
    """
    Render a brief "Ameen" card.

    Shown after Al-Fatiha while the congregation says Ameen.
    """
    colors = theme.get("colors", {})
    bg_color = _hex_to_rgb(colors.get("ameen_card_bg", colors.get("background", "#0a1628")))
    text_color = _hex_to_rgb(colors.get("ameen_card_text", "#c0a878"))

    img = Image.new("RGB", (FRAME_WIDTH, FRAME_HEIGHT), bg_color)
    draw = ImageDraw.Draw(img)

    typo = theme.get("typography", {})
    arabic_font = load_font(typo.get("arabic_bold_font", typo.get("arabic_font", "Amiri-Regular.ttf")), 64)

    ameen_text = "آمِين"
    display, ax, ay = layout_centered_text(ameen_text, arabic_font, vertical_position=0.45)
    draw.text((ax, ay), display, fill=text_color, font=arabic_font)

    return img


def render_rakat_label(
    rakat_num: int,
    theme: dict,
) -> Image.Image:
    """
    Render a rakat end label shown during fade-to-black transitions.

    Shows "End of Rakat N" centered on a dark background.
    """
    colors = theme.get("colors", {})
    bg_color = _hex_to_rgb(colors.get("rakat_label_bg", colors.get("background", "#050d1a")))
    text_color = _hex_to_rgb(colors.get("rakat_label_text", "#4a7db5"))

    img = Image.new("RGB", (FRAME_WIDTH, FRAME_HEIGHT), bg_color)
    draw = ImageDraw.Draw(img)

    typo = theme.get("typography", {})
    font = load_font(typo.get("english_font", "Inter-Light.ttf"), 24)

    label = f"End of Rakat {rakat_num}"
    w, h = measure_text(label, font)
    x = (FRAME_WIDTH - w) // 2
    y = (FRAME_HEIGHT - h) // 2
    draw.text((x, y), label, fill=text_color, font=font)

    return img


# ─── Layout precomputation ────────────────────────────────────────────


def _precompute_layout(words: list[dict], theme: dict) -> LayoutResult:
    """Pre-compute word layout for an ayah (reused across all its frames)."""
    word_texts = [w.get("text", "") for w in words]
    arabic_font = _font(theme, "arabic_font", "arabic_size")
    layout_cfg = theme.get("layout", {})
    typo = theme.get("typography", {})
    return layout_ayah_words(
        word_texts,
        font=arabic_font,
        vertical_position=layout_cfg.get("arabic_vertical_position", 0.38),
        line_height_multiplier=typo.get("arabic_line_height", 2.0),
    )


# ─── Frame saving ─────────────────────────────────────────────────────


def _save_frame(img: Image.Image, frame_dir: str, frame_idx: int) -> None:
    """Save a single frame as a PNG file."""
    path = os.path.join(frame_dir, f"frame_{frame_idx:06d}.png")
    img.save(path, "PNG")


# ─── Rakat-set grouping ───────────────────────────────────────────────


def _group_ayahs_into_rakat_sets(
    ayahs: list[dict],
    rakat_per_video: int,
) -> list[tuple[str, list[dict]]]:
    """
    Group ayahs into rakat sets for frame directory organisation.

    If ayahs have a ``rakat`` field, they are grouped by rakat number
    into sets of *rakat_per_video*.  Otherwise all ayahs go into a
    single group called ``all_frames``.

    Returns:
        List of ``(directory_name, ayahs)`` tuples.
    """
    if not ayahs:
        return []

    has_rakat = any(a.get("rakat") is not None for a in ayahs)

    if not has_rakat:
        return [("all_frames", ayahs)]

    # Group ayahs by rakat number
    by_rakat: dict[int, list[dict]] = {}
    for a in ayahs:
        r = a.get("rakat", 1)
        by_rakat.setdefault(r, []).append(a)

    sorted_rakats = sorted(by_rakat.keys())

    groups: list[tuple[str, list[dict]]] = []
    for i in range(0, len(sorted_rakats), rakat_per_video):
        set_rakats = sorted_rakats[i : i + rakat_per_video]
        set_ayahs: list[dict] = []
        for r in set_rakats:
            set_ayahs.extend(by_rakat[r])
        label = f"rakat_{set_rakats[0]:02d}-{set_rakats[-1]:02d}"
        groups.append((label, set_ayahs))

    return groups


# ─── Per-rakat-set frame renderer ─────────────────────────────────────


def _render_rakat_set_frames(
    ayahs: list[dict],
    frame_dir: str,
    fps: int,
    ms_per_frame: float,
    theme: dict,
    trans_cfg: dict,
    ameen_style: str,
    global_ayah_offset: int,
    total_ayah_count: int,
) -> int:
    """
    Render all frames for one rakat set into *frame_dir*.

    Handles ayah frames, transitions (dissolve / fade-to-black),
    bismillah cards, ameen cards, and rakat labels.

    Returns:
        Total number of frames written.
    """
    frame_idx = 0
    prev_frame: Image.Image | None = None
    prev_surah: int | None = None
    prev_rakat: int | None = None

    for i, ayah in enumerate(ayahs):
        surah = ayah.get("surah", 0)
        ayah_num = ayah.get("ayah", 0)
        rakat = ayah.get("rakat")
        words = ayah.get("words", [])
        surah_name = ayah.get("surah_name", "")
        english = ayah.get("english", "")
        total_in_surah = ayah.get("total_ayahs", 0)
        ayah_start = ayah.get("start_ms", 0)
        ayah_end = ayah.get("end_ms", 0)

        if total_ayah_count > 0:
            overall_progress = (global_ayah_offset + i) / total_ayah_count
        else:
            overall_progress = 0.0

        inserted_special = False

        # ── Rakat change → rakat label ────────────────────────────
        if (
            prev_rakat is not None
            and rakat is not None
            and rakat != prev_rakat
        ):
            rakat_label_img = render_rakat_label(prev_rakat, theme)
            rakat_tcfg = trans_cfg.get("between_rakats", {
                "type": "fade_to_black",
                "duration_ms": 1200,
                "black_hold_ms": 500,
            })

            if prev_frame is not None:
                for tf in compute_transition_frames(
                    prev_frame, rakat_label_img, rakat_tcfg, fps
                ):
                    _save_frame(tf, frame_dir, frame_idx)
                    frame_idx += 1

            # Hold rakat label
            hold_ms = rakat_tcfg.get("black_hold_ms", 500)
            for _ in range(max(1, int(hold_ms * fps / 1000))):
                _save_frame(rakat_label_img, frame_dir, frame_idx)
                frame_idx += 1

            prev_frame = rakat_label_img
            inserted_special = True

        # ── Surah change to non-Fatiha → bismillah card ──────────
        if (
            prev_surah is not None
            and surah != prev_surah
            and surah != 1
        ):
            bismillah_img = render_bismillah_card(surah_name, surah, theme)
            surah_tcfg = trans_cfg.get("between_surahs", {
                "type": "fade_to_black",
                "duration_ms": 800,
                "black_hold_ms": 300,
            })

            if prev_frame is not None:
                for tf in compute_transition_frames(
                    prev_frame, bismillah_img, surah_tcfg, fps
                ):
                    _save_frame(tf, frame_dir, frame_idx)
                    frame_idx += 1

            # Hold bismillah card for 2 seconds
            for _ in range(fps * 2):
                _save_frame(bismillah_img, frame_dir, frame_idx)
                frame_idx += 1

            prev_frame = bismillah_img
            inserted_special = True

        # ── Transition from special card / previous ayah ──────────
        if prev_frame is not None and i > 0:
            first_frame = render_ayah_frame(
                words, ayah_start, theme,
                surah_name=surah_name,
                ayah_num=ayah_num,
                total_ayahs=total_in_surah,
                english_text=english,
                overall_progress=overall_progress,
            )
            if inserted_special:
                tcfg = {"type": "dissolve", "duration_ms": 300}
            else:
                tcfg = trans_cfg.get("between_ayahs", {
                    "type": "dissolve",
                    "duration_ms": 400,
                })
            for tf in compute_transition_frames(
                prev_frame, first_frame, tcfg, fps
            ):
                _save_frame(tf, frame_dir, frame_idx)
                frame_idx += 1

        # ── Render ayah frames ────────────────────────────────────
        if not words:
            prev_surah = surah
            prev_rakat = rakat
            continue

        layout_cache = _precompute_layout(words, theme)

        t = float(ayah_start)
        while t <= ayah_end:
            frame_img = render_ayah_frame(
                words, int(t), theme,
                surah_name=surah_name,
                ayah_num=ayah_num,
                total_ayahs=total_in_surah,
                english_text=english,
                overall_progress=overall_progress,
                layout_cache=layout_cache,
            )
            _save_frame(frame_img, frame_dir, frame_idx)
            frame_idx += 1
            prev_frame = frame_img
            t += ms_per_frame

        # ── Ameen card after Al-Fatiha (surah 1, ayah 7) ─────────
        if surah == 1 and ayah_num == 7 and ameen_style == "card":
            ameen_img = render_ameen_card(theme)

            if prev_frame is not None:
                for tf in compute_transition_frames(
                    prev_frame, ameen_img,
                    {"type": "dissolve", "duration_ms": 300}, fps,
                ):
                    _save_frame(tf, frame_dir, frame_idx)
                    frame_idx += 1

            # Determine hold duration from gap to next ayah, default 2s
            ameen_hold_ms = 2000
            if i + 1 < len(ayahs):
                gap = ayahs[i + 1].get("start_ms", 0) - ayah_end
                if 500 < gap < 10000:
                    ameen_hold_ms = gap

            for _ in range(max(1, int(ameen_hold_ms * fps / 1000))):
                _save_frame(ameen_img, frame_dir, frame_idx)
                frame_idx += 1

            prev_frame = ameen_img

        prev_surah = surah
        prev_rakat = rakat

    return frame_idx


# ─── Main orchestrator ────────────────────────────────────────────────


def render_all_frames(
    config: dict,
    clean_timeline: dict,
    theme: dict,
) -> list[str]:
    """
    Generate all video frames at 30fps for the full recording.

    Produces one frame directory per rakat set (e.g. ``rakat_01-02/``)
    containing sequential ``frame_XXXXXX.png`` files at 1920x1080.

    Handles:

    - Word-by-word highlighted ayah frames
    - Dissolve transitions between ayahs
    - Fade-to-black transitions between surahs (with bismillah card)
    - Fade-to-black transitions between rakats (with rakat label)
    - Ameen card after each Al-Fatiha recitation

    Args:
        config: Full pipeline config dict.
        clean_timeline: Dict with ``"ayahs"`` key — a list of ayah dicts,
            each containing at minimum:

            - ``surah`` (int): 1-based surah number
            - ``ayah`` (int): 1-based ayah number
            - ``start_ms`` (int): start timestamp
            - ``end_ms`` (int): end timestamp
            - ``words`` (list[dict]): word dicts with
              ``{text, start_ms, end_ms}``

            Optional per-ayah fields:

            - ``rakat`` (int): rakat number (enables per-set directories)
            - ``surah_name`` (str): Arabic surah name for badge
            - ``english`` (str): English translation
            - ``total_ayahs`` (int): total ayahs in the surah
        theme: Loaded theme dict.

    Returns:
        List of frame directory paths (one per rakat set).
    """
    fps = config.get("visuals", {}).get("fps", 30)
    ms_per_frame = 1000.0 / fps
    output_dir = config.get("output", {}).get("directory", "output/")
    frames_base = os.path.join(output_dir, "frames")
    rakat_per_video = config.get("rakat_per_video", 2)

    trans_cfg = config.get("visuals", {}).get("transitions", {})
    ameen_style = config.get("ameen", {}).get("style", "card")

    ayahs = clean_timeline.get("ayahs", [])
    if not ayahs:
        print("  No ayahs in timeline -- nothing to render")
        return []

    groups = _group_ayahs_into_rakat_sets(ayahs, rakat_per_video)
    total_ayah_count = len(ayahs)
    global_ayah_idx = 0

    print(f"  Rendering {total_ayah_count} ayahs into {len(groups)} frame sets at {fps}fps")

    frame_dirs: list[str] = []

    for group_idx, (set_label, group_ayahs) in enumerate(groups):
        frame_dir = os.path.join(frames_base, set_label)
        os.makedirs(frame_dir, exist_ok=True)

        frame_count = _render_rakat_set_frames(
            group_ayahs,
            frame_dir,
            fps,
            ms_per_frame,
            theme,
            trans_cfg,
            ameen_style,
            global_ayah_idx,
            total_ayah_count,
        )

        global_ayah_idx += len(group_ayahs)
        frame_dirs.append(frame_dir)
        duration_s = frame_count / fps
        print(f"    {set_label}: {frame_count} frames ({duration_s:.1f}s)")

    return frame_dirs
