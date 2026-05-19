"""
Stage 4: Core Frame Renderer

Renders 1920x1080 video frames with word-by-word highlighted Quran text
using Pillow. Each frame shows the current ayah with the active word
highlighted in a distinct color.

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

Performance optimisations:
- Background images are cached per theme (rendered once per unique theme)
- A base frame is built once per ayah with all static elements
- Per-frame loop only overdraws the active word + progress bar
- Frames are saved as JPEG (faster I/O, smaller files)
"""

from __future__ import annotations

import logging
import math
import os
import shutil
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
    get_active_word_index,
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


# ─── Background rendering + caching ─────────────────────────────────

_bg_cache: dict[tuple, Image.Image] = {}


def _bg_cache_key(theme: dict, config: dict | None = None) -> tuple:
    """Build a hashable cache key from the theme's background-relevant colors."""
    # Include background type/path in the cache key when applicable
    if config:
        bg_cfg = config.get("visuals", {}).get("background", {})
        bg_type = bg_cfg.get("type", "theme")
        if bg_type == "image":
            return ("image", bg_cfg.get("path", ""))
        if bg_type == "video":
            return ("video",)

    colors = theme.get("colors", {})
    bg = colors.get("background", "#050d1a")
    gradient = colors.get("background_gradient", {})
    if gradient:
        return (
            bg,
            gradient.get("type", ""),
            gradient.get("center", ""),
            gradient.get("edge", ""),
        )
    return (bg,)


def render_background(theme: dict, config: dict | None = None) -> Image.Image:
    """
    Render the frame background from theme settings.

    Supports solid color, radial gradient, user image, and transparent
    video backgrounds.
    """
    # Check config for background type overrides
    if config:
        bg_cfg = config.get("visuals", {}).get("background", {})
        bg_type = bg_cfg.get("type", "theme")

        if bg_type == "image":
            # Load user image and resize to cover 1920x1080
            img_path = bg_cfg.get("path", "")
            if img_path and os.path.isfile(img_path):
                user_img = Image.open(img_path).convert("RGB")
                # Cover mode: scale up so the image fully covers the frame,
                # then center-crop to 1920x1080
                src_w, src_h = user_img.size
                scale = max(FRAME_WIDTH / src_w, FRAME_HEIGHT / src_h)
                new_w = int(src_w * scale)
                new_h = int(src_h * scale)
                user_img = user_img.resize((new_w, new_h), Image.LANCZOS)
                # Center-crop
                left = (new_w - FRAME_WIDTH) // 2
                top = (new_h - FRAME_HEIGHT) // 2
                user_img = user_img.crop((left, top, left + FRAME_WIDTH, top + FRAME_HEIGHT))
                return user_img
            else:
                logger.warning("Background image not found: %s -- falling back to theme", img_path)

        elif bg_type == "video":
            # Return a transparent RGBA image; video compositing happens in Stage 5
            return Image.new("RGBA", (FRAME_WIDTH, FRAME_HEIGHT), (0, 0, 0, 0))

    # Default theme-based background (solid or gradient)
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


def _get_cached_background(theme: dict, config: dict | None = None) -> Image.Image:
    """Return cached background image, rendering only on first call per theme."""
    key = _bg_cache_key(theme, config)
    if key not in _bg_cache:
        _bg_cache[key] = render_background(theme, config)
    return _bg_cache[key].copy()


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


# ─── Glow underline rendering + caching ─────────────────────────────

_glow_cache: dict[tuple, Image.Image] = {}


def _get_glow(
    width: int,
    height: int,
    color: tuple[int, int, int],
    blur_radius: int,
    intensity: float,
) -> Image.Image:
    """Return a cached glow blur template for the given parameters."""
    glow_alpha = int(255 * intensity)
    key = (width, height, color, blur_radius, glow_alpha)
    if key not in _glow_cache:
        glow_img = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        glow_draw = ImageDraw.Draw(glow_img)
        glow_color = (*color, glow_alpha)
        glow_draw.rectangle([0, 0, width, height], fill=glow_color)
        _glow_cache[key] = glow_img.filter(ImageFilter.GaussianBlur(radius=blur_radius))
    return _glow_cache[key].copy()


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
    Draw a glowing underline with blur effect using cached glow templates.

    Only the visible (swept) portion is composited onto the image.
    """
    if progress <= 0 or intensity <= 0:
        return img

    underline_y = y + height + 2
    sweep_width = int(width * progress)
    right_edge = x + width
    left_edge = right_edge - sweep_width

    # Glow region dimensions (slightly taller than the underline)
    glow_h = underline_height + 4
    glow_top = underline_y - 2

    # Get cached full-width glow template and crop to sweep region
    glow_template = _get_glow(sweep_width, glow_h, color, blur_radius, intensity)

    # Create a full-frame glow layer and paste the template at the right position
    glow_layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    glow_layer.paste(glow_template, (left_edge, glow_top))

    # Composite onto main image
    img_rgba = img.convert("RGBA")
    img_rgba = Image.alpha_composite(img_rgba, glow_layer)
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


# ─── Base frame builder (once per ayah) ─────────────────────────────


def _build_base_frame(
    words: list[dict],
    theme: dict,
    surah_name: str,
    ayah_num: int,
    total_ayahs: int,
    english_text: str,
    layout_cache: LayoutResult,
    config: dict | None = None,
) -> Image.Image:
    """
    Build the static base frame for an ayah, containing all elements that
    do not change from frame to frame:

    - Cached background
    - Ornaments
    - Surah badge
    - Ayah number indicator
    - ALL words rendered in upcoming_color (no passed/active distinction)
    - Ayah ending marker in marker color (never highlighted)
    - English translation

    The per-frame loop copies this base and overdraws only the active word,
    its glow/underline, and the progress bar.
    """
    # Visuals config for display_text, text_position, opacity, etc.
    visuals_cfg = config.get("visuals", {}) if config else {}
    display_text = visuals_cfg.get("display_text", "both")
    text_position = visuals_cfg.get("text_position", "center")
    text_opacity = visuals_cfg.get("text_opacity", 1.0)
    text_bg_opacity = visuals_cfg.get("text_bg_opacity", 0.0)
    text_bg_color = visuals_cfg.get("text_bg_color", "#000000")

    img = _get_cached_background(theme, config)

    # Keep RGBA mode when background is RGBA (video backgrounds)
    frame_is_rgba = img.mode == "RGBA"

    draw = ImageDraw.Draw(img)

    layout_cfg = theme.get("layout", {})
    typo = theme.get("typography", {})
    colors = theme.get("colors", {})

    arabic_font = _font(theme, "arabic_font", "arabic_size")
    upcoming_color = _color(theme, "arabic_upcoming", "#5a6a80")

    # Marker color: use theme's marker_color if available, else muted gold/amber
    marker_color = _color(theme, "ayah_marker", "#b8963e")

    # Apply text opacity to colors
    if text_opacity < 1.0:
        alpha = int(text_opacity * 255)
        upcoming_color = (*upcoming_color, alpha)
        marker_color = (*marker_color, alpha)

    # Calculate Y offset based on text_position
    y_offset = 0
    if text_position == "top":
        y_offset = -200
    elif text_position == "bottom":
        y_offset = 200

    # Draw ornaments
    if layout_cfg.get("show_ornaments", True):
        ornament_color = _color(theme, "ornament", "#2a5080")
        ornament_width = layout_cfg.get("ornament_width", 300)
        # Top ornament: just above the text
        top_orn_y = layout_cache.top_y - 20 if layout_cache.top_y > 30 else 62
        _draw_ornament(draw, top_orn_y + y_offset, ornament_color, ornament_width)
        # Bottom ornament: below the text
        bottom_orn_y = layout_cache.top_y + layout_cache.total_height + 20
        if bottom_orn_y + y_offset < FRAME_HEIGHT - 150:
            _draw_ornament(draw, bottom_orn_y + y_offset, ornament_color, ornament_width)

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

    # ── Text background panel ──────────────────────────────────────
    # Compute bounding box of all text elements and draw a semi-transparent
    # panel behind them before rendering text.
    if text_bg_opacity > 0:
        text_left, text_top = FRAME_WIDTH, FRAME_HEIGHT
        text_right, text_bottom = 0, 0

        # Bounding box from Arabic words
        real_word_count = len(words)
        if display_text in ("both", "arabic"):
            for i, wp in enumerate(layout_cache.words):
                w, h = measure_text(wp.display_text, arabic_font)
                text_left = min(text_left, wp.x)
                text_top = min(text_top, wp.y + y_offset)
                text_right = max(text_right, wp.x + w)
                text_bottom = max(text_bottom, wp.y + y_offset + h)

        # Bounding box from English text
        if display_text in ("both", "translation") and english_text:
            eng_font = _font(theme, "english_font", "english_size")
            eng_y_pos = layout_cfg.get("english_vertical_position", 0.72)
            eng_w, eng_h = measure_text(english_text, eng_font)
            eng_x = (FRAME_WIDTH - eng_w) // 2
            eng_y = int(FRAME_HEIGHT * eng_y_pos) - eng_h // 2 + y_offset
            text_left = min(text_left, eng_x)
            text_top = min(text_top, eng_y)
            text_right = max(text_right, eng_x + eng_w)
            text_bottom = max(text_bottom, eng_y + eng_h)

        # Only draw panel if we have a valid bounding box
        if text_right > text_left and text_bottom > text_top:
            overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
            draw_overlay = ImageDraw.Draw(overlay)
            r, g, b = int(text_bg_color[1:3], 16), int(text_bg_color[3:5], 16), int(text_bg_color[5:7], 16)
            alpha = int(text_bg_opacity * 255)
            panel_rect = [text_left - 40, text_top - 30, text_right + 40, text_bottom + 30]
            draw_overlay.rounded_rectangle(panel_rect, radius=20, fill=(r, g, b, alpha))
            img = Image.alpha_composite(img.convert("RGBA"), overlay)
            if not frame_is_rgba:
                img = img.convert("RGB")
            draw = ImageDraw.Draw(img)

    # Draw all words in upcoming color + marker in marker color
    # The layout_cache includes the ayah marker as the last word position
    # (if ayah_num was passed to layout_ayah_words). Real word count is
    # len(words); anything beyond that is the marker.
    real_word_count = len(words)
    if display_text in ("both", "arabic"):
        for i, wp in enumerate(layout_cache.words):
            if i >= real_word_count:
                # This is the ayah ending marker — draw in marker color
                _draw_word(draw, wp.display_text, wp.x, wp.y + y_offset, marker_color, arabic_font)
            else:
                _draw_word(draw, wp.display_text, wp.x, wp.y + y_offset, upcoming_color, arabic_font)

    # Draw English translation
    if display_text in ("both", "translation") and english_text:
        eng_font = _font(theme, "english_font", "english_size")
        eng_color = _color(theme, "english_text", "#5a7090")
        if text_opacity < 1.0:
            eng_color = (*eng_color, int(text_opacity * 255))
        eng_y_pos = layout_cfg.get("english_vertical_position", 0.72)
        eng_display = english_text
        eng_w, eng_h = measure_text(eng_display, eng_font)
        eng_x = (FRAME_WIDTH - eng_w) // 2
        eng_y = int(FRAME_HEIGHT * eng_y_pos) - eng_h // 2 + y_offset
        draw.text((eng_x, eng_y), eng_display, fill=eng_color, font=eng_font)

    return img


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
    base_frame: Image.Image | None = None,
    config: dict | None = None,
) -> Image.Image:
    """
    Render a single video frame showing the current state of ayah recitation.

    When *base_frame* is provided the function copies it and only overdraws
    the active word highlight, glow underline, and progress bar — a large
    performance improvement over re-rendering every element each frame.

    Args:
        words: List of word dicts with {text, start_ms, end_ms}.
        current_time_ms: Current playback time in ms.
        theme: Loaded theme dict.
        surah_name: Arabic surah name for the badge.
        ayah_num: Current ayah number.
        total_ayahs: Total ayahs in the surah.
        english_text: English translation text.
        overall_progress: Overall progress (0.0-1.0) for progress bar.
        layout_cache: Pre-computed layout (avoids re-computing every frame).
        base_frame: Pre-built base frame from ``_build_base_frame()``.
        config: Full pipeline config dict (for display_text, text_position, etc.).

    Returns:
        PIL Image (1920x1080 RGB or RGBA for video backgrounds).
    """
    # Visuals config for display_text, text_position, opacity
    visuals_cfg = config.get("visuals", {}) if config else {}
    display_text = visuals_cfg.get("display_text", "both")
    text_position = visuals_cfg.get("text_position", "center")
    text_opacity = visuals_cfg.get("text_opacity", 1.0)

    # Calculate Y offset based on text_position
    y_offset = 0
    if text_position == "top":
        y_offset = -200
    elif text_position == "bottom":
        y_offset = 200

    layout_cfg = theme.get("layout", {})
    typo = theme.get("typography", {})
    colors = theme.get("colors", {})
    animation = theme.get("animation", {})

    arabic_font = _font(theme, "arabic_font", "arabic_size")

    # Compute word layout if needed
    if layout_cache is None:
        word_texts = [w.get("text", "") for w in words]
        layout_cache = layout_ayah_words(
            word_texts,
            font=arabic_font,
            vertical_position=layout_cfg.get("arabic_vertical_position", 0.38),
            line_height_multiplier=typo.get("arabic_line_height", 2.0),
            ayah_num=ayah_num if ayah_num > 0 else None,
        )

    # Compute word highlight states
    easing = animation.get("underline_easing", "ease-out")
    highlights = compute_word_states(words, current_time_ms, easing=easing)

    # Color config
    active_color = _color(theme, "arabic_active", "#e8d5a3")
    if text_opacity < 1.0:
        active_color = (*active_color, int(text_opacity * 255))

    # ── Fast path: use pre-built base frame ──────────────────────
    if base_frame is not None:
        img = base_frame.copy()
        draw = ImageDraw.Draw(img)

        # Find and overdraw only the active word
        if display_text in ("both", "arabic"):
            active_idx = get_active_word_index(highlights)
            if active_idx is not None and active_idx < len(layout_cache.words):
                wp = layout_cache.words[active_idx]

                # Overdraw the active word in active color (no underline)
                _draw_word(draw, wp.display_text, wp.x, wp.y + y_offset, active_color, arabic_font)

        # Draw progress bar
        if layout_cfg.get("show_progress_bar", True):
            ayah_progress = compute_ayah_progress(words, current_time_ms)
            combined_progress = overall_progress + ayah_progress * 0.01
            _draw_progress_bar(draw, min(1.0, combined_progress), theme)

        return img

    # ── Slow path: full render (used for transition snapshots etc.) ──
    img = _get_cached_background(theme, config)
    frame_is_rgba = img.mode == "RGBA"
    draw = ImageDraw.Draw(img)

    upcoming_color = _color(theme, "arabic_upcoming", "#5a6a80")
    marker_color = _color(theme, "ayah_marker", "#b8963e")

    if text_opacity < 1.0:
        alpha = int(text_opacity * 255)
        upcoming_color = (*upcoming_color, alpha)
        marker_color = (*marker_color, alpha)

    # Draw ornaments
    if layout_cfg.get("show_ornaments", True):
        ornament_color = _color(theme, "ornament", "#2a5080")
        ornament_width = layout_cfg.get("ornament_width", 300)
        top_orn_y = layout_cache.top_y - 20 if layout_cache.top_y > 30 else 62
        _draw_ornament(draw, top_orn_y + y_offset, ornament_color, ornament_width)
        bottom_orn_y = layout_cache.top_y + layout_cache.total_height + 20
        if bottom_orn_y + y_offset < FRAME_HEIGHT - 150:
            _draw_ornament(draw, bottom_orn_y + y_offset, ornament_color, ornament_width)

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
    if display_text in ("both", "arabic"):
        real_word_count = len(words)
        for i, wp in enumerate(layout_cache.words):
            if i >= real_word_count:
                # Ayah ending marker — always in marker color
                _draw_word(draw, wp.display_text, wp.x, wp.y + y_offset, marker_color, arabic_font)
                continue

            if i >= len(highlights):
                break

            h = highlights[i]

            # Only ACTIVE gets distinct color; PASSED uses upcoming_color
            if h.state == WordState.ACTIVE:
                word_color = active_color
            else:
                word_color = upcoming_color

            # Draw the word text (active word in active color, others in upcoming)
            _draw_word(draw, wp.display_text, wp.x, wp.y + y_offset, word_color, arabic_font)

    # Draw English translation
    if display_text in ("both", "translation") and english_text:
        eng_font = _font(theme, "english_font", "english_size")
        eng_color = _color(theme, "english_text", "#5a7090")
        if text_opacity < 1.0:
            eng_color = (*eng_color, int(text_opacity * 255))
        eng_y_pos = layout_cfg.get("english_vertical_position", 0.72)
        eng_display = english_text
        eng_w, eng_h = measure_text(eng_display, eng_font)
        eng_x = (FRAME_WIDTH - eng_w) // 2
        eng_y = int(FRAME_HEIGHT * eng_y_pos) - eng_h // 2 + y_offset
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
    bismillah = "\u0628\u0650\u0633\u0652\u0645\u0650 \u0671\u0644\u0644\u0651\u064e\u0647\u0650 \u0671\u0644\u0631\u0651\u064e\u062d\u0652\u0645\u064e\u0640\u0670\u0646\u0650 \u0671\u0644\u0631\u0651\u064e\u062d\u0650\u064a\u0645\u0650"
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

    ameen_text = "\u0622\u0645\u0650\u064a\u0646"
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


def _precompute_layout(words: list[dict], theme: dict, ayah_num: int = 0) -> LayoutResult:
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
        ayah_num=ayah_num if ayah_num > 0 else None,
    )


# ─── Frame saving ─────────────────────────────────────────────────────


def _save_frame(
    img: Image.Image, frame_dir: str, frame_idx: int, quality: int = 95,
    config: dict | None = None,
) -> None:
    """Save a single frame as JPEG or PNG (for video backgrounds with alpha)."""
    bg_type = config.get("visuals", {}).get("background", {}).get("type", "theme") if config else "theme"
    if bg_type == "video":
        path = os.path.join(frame_dir, f"frame_{frame_idx:06d}.png")
        img.save(path)
    else:
        path = os.path.join(frame_dir, f"frame_{frame_idx:06d}.jpg")
        # JPEG does not support alpha; convert RGBA to RGB if needed
        if img.mode == "RGBA":
            img = img.convert("RGB")
        img.save(path, "JPEG", quality=quality)


# ─── Rakat-set grouping ───────────────────────────────────────────────


def _group_ayahs_into_rakat_sets(
    ayahs: list[dict],
    rakat_per_video: int,
    rakat_boundaries: list[dict] | None = None,
) -> list[tuple[str, list[dict]]]:
    """
    Group ayahs into rakat sets for frame directory organisation.

    If ``rakat_boundaries`` is supplied, groups follow the canonical rakat
    numbering from the boundaries — this keeps the frame-dir grouping in
    lock-step with :func:`qvp.compose.assembler.group_rakats`, even when
    some rakats have no transcribed ayahs.  Empty groups are still emitted
    (with an empty ayah list) so positional indexing between the renderer
    and the composer stays aligned.

    Falls back to grouping by rakat numbers found on the ayahs themselves,
    or to a single ``all_frames`` group if no ayah has a ``rakat`` field.

    Returns:
        List of ``(directory_name, ayahs)`` tuples.
    """
    if not ayahs and not rakat_boundaries:
        return []

    # Canonical rakat list: from boundaries if given, else inferred from ayahs.
    if rakat_boundaries:
        canonical = sorted({b["rakat"] for b in rakat_boundaries})
    else:
        has_rakat = any(a.get("rakat") is not None for a in ayahs)
        if not has_rakat:
            return [("all_frames", ayahs)]
        canonical = sorted({a.get("rakat", 1) for a in ayahs})

    by_rakat: dict[int, list[dict]] = {}
    for a in ayahs:
        r = a.get("rakat")
        if r is None:
            continue
        by_rakat.setdefault(r, []).append(a)

    groups: list[tuple[str, list[dict]]] = []
    for i in range(0, len(canonical), rakat_per_video):
        set_rakats = canonical[i : i + rakat_per_video]
        set_ayahs: list[dict] = []
        for r in set_rakats:
            set_ayahs.extend(by_rakat.get(r, []))
        label = f"rakat_{set_rakats[0]:02d}-{set_rakats[-1]:02d}"
        groups.append((label, set_ayahs))

    return groups


# ─── Per-rakat-set frame renderer ─────────────────────────────────────


def generate_rakat_set_frames(
    ayahs: list[dict],
    fps: int,
    ms_per_frame: float,
    theme: dict,
    trans_cfg: dict,
    ameen_style: str,
    global_ayah_offset: int,
    total_ayah_count: int,
    config: dict | None = None,
):
    """Yield PIL Images for one rakat set (time-driven, synced to audio).

    This is the core frame generation loop used by both disk and pipe
    render modes.  Generates exactly one frame per ``ms_per_frame``
    interval from the first ayah's start to the last ayah's end.

    Yields:
        :class:`~PIL.Image.Image` objects in render order.
    """
    if not ayahs:
        return

    first_ms = ayahs[0]["start_ms"]
    last_ms = ayahs[-1]["end_ms"]
    total_frames = max(1, int((last_ms - first_ms) / ms_per_frame))

    # ── Pre-compute per-ayah rendering data (layout + base frame) ──
    ayah_cache: list[dict] = []
    for ayah in ayahs:
        words = ayah.get("words", [])
        a_num = ayah.get("ayah", 0)
        s_name = ayah.get("surah_name", "")
        t_in_s = ayah.get("total_ayahs", 0)
        eng = ayah.get("english", "")

        layout = _precompute_layout(words, theme, a_num) if words else None
        base = None
        if words and layout:
            base = _build_base_frame(
                words, theme, s_name, a_num, t_in_s, eng, layout,
                config=config,
            )
        ayah_cache.append({
            "words": words, "layout": layout, "base_frame": base,
            "surah_name": s_name, "ayah_num": a_num,
            "total_in_surah": t_in_s, "english": eng,
        })

    # ── Pre-compute special card images for gaps between ayahs ─────
    gap_cards: dict[int, list[Image.Image]] = {}
    for i in range(1, len(ayahs)):
        prev_a = ayahs[i - 1]
        curr_a = ayahs[i]
        cards: list[Image.Image] = []

        if (prev_a.get("surah") == 1 and prev_a.get("ayah") == 7
                and ameen_style == "card"):
            cards.append(render_ameen_card(theme))

        pr = prev_a.get("rakat")
        cr = curr_a.get("rakat")
        if pr is not None and cr is not None and cr != pr:
            cards.append(render_rakat_label(pr, theme))

        if (prev_a.get("surah") != curr_a.get("surah")
                and curr_a.get("surah", 0) != 1):
            cards.append(render_bismillah_card(
                curr_a.get("surah_name", ""),
                curr_a.get("surah", 0),
                theme,
            ))

        if cards:
            gap_cards[i] = cards

    # ── Main frame loop (time-driven) ──────────────────────────────
    prev_frame: Image.Image | None = None
    hint_idx = 0
    last_printed = -1

    duration_s = (last_ms - first_ms) / 1000
    print(f"  Rendering {total_frames} frames ({duration_s:.1f}s) for {len(ayahs)} ayahs")

    for frame_num in range(total_frames):
        t = first_ms + frame_num * ms_per_frame

        while (hint_idx < len(ayahs) - 1
               and ayahs[hint_idx]["end_ms"] < t):
            hint_idx += 1

        ayah = ayahs[hint_idx]

        if ayah["start_ms"] <= t <= ayah["end_ms"]:
            ac = ayah_cache[hint_idx]

            if hint_idx != last_printed:
                s = ayah.get("surah", 0)
                a = ayah.get("ayah", 0)
                dur = (ayah["end_ms"] - ayah["start_ms"]) / 1000
                n_frames = max(1, int((ayah["end_ms"] - ayah["start_ms"]) / ms_per_frame))
                print(f"    {s}:{a} -- {n_frames} frames ({dur:.1f}s)", flush=True)
                last_printed = hint_idx

            if total_ayah_count > 0:
                progress = (global_ayah_offset + hint_idx) / total_ayah_count
            else:
                progress = 0.0

            frame = render_ayah_frame(
                ac["words"], int(t), theme,
                surah_name=ac["surah_name"],
                ayah_num=ac["ayah_num"],
                total_ayahs=ac["total_in_surah"],
                english_text=ac["english"],
                overall_progress=progress,
                layout_cache=ac["layout"],
                base_frame=ac["base_frame"],
                config=config,
            )
        else:
            next_idx = hint_idx if t < ayah["start_ms"] else min(hint_idx + 1, len(ayahs) - 1)

            if next_idx in gap_cards:
                cards = gap_cards[next_idx]
                prev_end = ayahs[next_idx - 1]["end_ms"]
                next_start = ayahs[next_idx]["start_ms"]
                gap_dur = max(1, next_start - prev_end)
                time_in_gap = t - prev_end
                card_idx = min(
                    int(time_in_gap / gap_dur * len(cards)),
                    len(cards) - 1,
                )
                frame = cards[max(0, card_idx)]
            elif prev_frame is not None:
                frame = prev_frame
            else:
                ac = ayah_cache[0]
                frame = render_ayah_frame(
                    ac["words"], ayahs[0]["start_ms"], theme,
                    surah_name=ac["surah_name"],
                    ayah_num=ac["ayah_num"],
                    total_ayahs=ac["total_in_surah"],
                    english_text=ac["english"],
                    overall_progress=0.0,
                    config=config,
                )

        yield frame
        prev_frame = frame

    print(f"    Total: {total_frames} frames ({total_frames / fps:.1f}s)", flush=True)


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
    frame_quality: int = 95,
    config: dict | None = None,
) -> int:
    """Render frames for one rakat set to disk (wraps the generator)."""
    frame_idx = 0
    for frame in generate_rakat_set_frames(
        ayahs, fps, ms_per_frame, theme, trans_cfg, ameen_style,
        global_ayah_offset, total_ayah_count, config=config,
    ):
        _save_frame(frame, frame_dir, frame_idx, quality=frame_quality, config=config)
        frame_idx += 1
    return frame_idx


# ─── Main orchestrator ────────────────────────────────────────────────


def render_all_frames(
    config: dict,
    clean_timeline: dict,
    theme: dict,
    rakat_boundaries: list[dict] | None = None,
) -> list[str]:
    """
    Generate all video frames at 30fps for the full recording.

    Produces one frame directory per rakat set (e.g. ``rakat_01-02/``)
    containing sequential ``frame_XXXXXX.jpg`` files at 1920x1080.

    Handles:

    - Word-by-word highlighted ayah frames (time-driven, synced to audio)
    - Special cards during gaps (ameen, bismillah, rakat labels)
    - Perfect audio-video sync (frame count matches audio duration exactly)

    Args:
        config: Full pipeline config dict.
        clean_timeline: Dict with ``"ayahs"`` key -- a list of ayah dicts,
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
    visuals_cfg = config.get("visuals", {})
    fps = visuals_cfg.get("fps", 30)
    frame_quality = visuals_cfg.get("frame_quality", 95)
    ms_per_frame = 1000.0 / fps
    output_dir = config.get("output", {}).get("directory", "output/")
    frames_base = os.path.join(output_dir, "frames")
    rakat_per_video = config.get("rakat_per_video", 2)

    trans_cfg = visuals_cfg.get("transitions", {})
    ameen_style = config.get("ameen", {}).get("style", "card")

    ayahs = clean_timeline.get("ayahs", [])
    if not ayahs:
        print("  No ayahs in timeline -- nothing to render")
        return []

    # Build rakat-boundary map so we know how long each group's audio spans
    # — used to render placeholder frames when a boundary group has no
    # transcribed ayahs.
    rb_by_rakat: dict[int, dict] = {}
    if rakat_boundaries:
        for b in rakat_boundaries:
            rb_by_rakat[b["rakat"]] = b

    groups = _group_ayahs_into_rakat_sets(ayahs, rakat_per_video, rakat_boundaries)
    total_ayah_count = len(ayahs)
    global_ayah_idx = 0

    print(f"  Rendering {total_ayah_count} ayahs into {len(groups)} frame sets at {fps}fps")

    frame_dirs: list[str] = []

    for group_idx, (set_label, group_ayahs) in enumerate(groups):
        frame_dir = os.path.join(frames_base, set_label)
        # Clean up any stale frames from previous runs
        if os.path.exists(frame_dir):
            shutil.rmtree(frame_dir)
        os.makedirs(frame_dir, exist_ok=True)

        if group_ayahs:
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
                frame_quality=frame_quality,
                config=config,
            )
        else:
            # Empty ayah group: render a theme-background placeholder for
            # the rakat's duration so the composer still gets a frame set.
            first_r, last_r = _parse_rakat_label_range(set_label)
            start_ms = rb_by_rakat.get(first_r, {}).get("start_ms", 0)
            end_ms = rb_by_rakat.get(last_r, {}).get("end_ms", start_ms + 1000)
            frame_count = _render_placeholder_frames(
                frame_dir, fps, ms_per_frame, theme, end_ms - start_ms,
                frame_quality=frame_quality, config=config,
            )
            print(f"    {set_label}: no ayahs detected — placeholder only")

        global_ayah_idx += len(group_ayahs)
        frame_dirs.append(frame_dir)
        duration_s = frame_count / fps
        print(f"    {set_label}: {frame_count} frames ({duration_s:.1f}s)")

    return frame_dirs


def _parse_rakat_label_range(label: str) -> tuple[int, int]:
    """Parse 'rakat_01-02' → (1, 2)."""
    try:
        _, rng = label.split("_", 1)
        a, b = rng.split("-")
        return int(a), int(b)
    except (ValueError, IndexError):
        return 1, 1


def _render_placeholder_frames(
    frame_dir: str,
    fps: int,
    ms_per_frame: float,
    theme: dict,
    duration_ms: int,
    *,
    frame_quality: int = 95,
    config: dict | None = None,
) -> int:
    """Write the theme-background image as the first frame and link every
    other frame to it — gives the composer a valid frame sequence without
    re-encoding identical frames N thousand times.
    """
    total_frames = max(1, int(duration_ms / ms_per_frame))
    visuals_cfg = (config or {}).get("visuals", {})
    resolution = visuals_cfg.get("resolution", [1920, 1080])
    width, height = resolution[0], resolution[1]

    # Render a blank theme-background frame (no ayah content).
    from PIL import Image
    bg_color = theme.get("background_color", "#000000")
    img = Image.new("RGB", (width, height), bg_color)
    first_path = os.path.join(frame_dir, "frame_000000.jpg")
    img.save(first_path, "JPEG", quality=frame_quality)

    # Link/copy the first frame to fill the rest of the sequence.
    for i in range(1, total_frames):
        dst = os.path.join(frame_dir, f"frame_{i:06d}.jpg")
        try:
            os.symlink(os.path.abspath(first_path), dst)
        except OSError:
            try:
                os.link(first_path, dst)
            except OSError:
                shutil.copy2(first_path, dst)
    return total_frames
