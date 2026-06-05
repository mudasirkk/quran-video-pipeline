"""True-alpha frame rendering for the overlay.

Renders an ayah onto a fully transparent RGBA canvas — no background, no
theme — so the output keys cleanly over real footage with no chroma work.

Design notes:
* Arabic shaping (``arabic-reshaper`` + ``python-bidi``) is used when
  available but optional, so the module imports in minimal environments.
* A real install ships the Amiri/Uthmani font via ``fonts/download_fonts.sh``;
  if no Arabic-capable font is found we fall back to Pillow's default so the
  alpha pipeline still works end-to-end (text just won't shape).
* Default highlight is **ayah-level**: the active ayah is shown at full
  strength with a soft fade at its head/tail.  Word-level glow is a future
  opt-in and slots in via :func:`_word_alpha`.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache

from PIL import Image, ImageDraw, ImageFont

from qvp.overlay.spans import AyahSpan

# ---- Render options ----------------------------------------------------


@dataclass
class RenderOptions:
    width: int = 1920
    height: int = 1080
    arabic_size: int = 72
    translation_size: int = 30
    arabic_color: tuple[int, int, int] = (232, 213, 163)  # warm gold
    translation_color: tuple[int, int, int] = (210, 220, 235)
    shadow: bool = True
    show_translation: bool = True
    show_ayah_number: bool = True
    font_path: str | None = None  # Arabic font; auto-discovered if None
    translation_font_path: str | None = None
    fade_ms: int = 350  # head/tail fade for ayah-level highlight
    y_anchor: float = 0.5  # vertical center as fraction of height


# ---- Font discovery (graceful) ----------------------------------------

_ARABIC_FONT_CANDIDATES = [
    "Amiri-Regular.ttf",
    "Amiri.ttf",
    "AmiriQuran-Regular.ttf",
    "ScheherazadeNew-Regular.ttf",
    "NotoNaskhArabic-Regular.ttf",
    "KFGQPC-Uthmanic-Script-HAFS.ttf",
]


def _search_dirs() -> list[str]:
    dirs = []
    if os.environ.get("QVP_FONTS_DIR"):
        dirs.append(os.environ["QVP_FONTS_DIR"])
    dirs += [
        os.path.join(os.getcwd(), "fonts"),
        os.path.join(os.path.dirname(__file__), "..", "..", "fonts"),
        "/usr/share/fonts",
        "/usr/local/share/fonts",
        os.path.expanduser("~/.fonts"),
    ]
    return dirs


def _find_arabic_font() -> str | None:
    for d in _search_dirs():
        for name in _ARABIC_FONT_CANDIDATES:
            p = os.path.join(d, name)
            if os.path.isfile(p):
                return p
    # Last resort: walk for any *.ttf in the fonts dir.
    fonts_dir = os.path.join(os.getcwd(), "fonts")
    if os.path.isdir(fonts_dir):
        for f in sorted(os.listdir(fonts_dir)):
            if f.lower().endswith((".ttf", ".otf")):
                return os.path.join(fonts_dir, f)
    return None


@lru_cache(maxsize=16)
def _load_font(path: str | None, size: int) -> ImageFont.FreeTypeFont:
    if path and os.path.isfile(path):
        return ImageFont.truetype(path, size)
    found = _find_arabic_font()
    if found:
        return ImageFont.truetype(found, size)
    # No Arabic font available — keep the pipeline working with the default.
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10 default has no size
        return ImageFont.load_default()


# ---- Arabic shaping (optional) ----------------------------------------


def _shape(text: str) -> str:
    """Reshape + bidi-reorder Arabic when libs are present; else return as-is."""
    try:
        import arabic_reshaper
        from bidi import get_display

        return get_display(arabic_reshaper.reshape(text))
    except Exception:
        return text


# ---- Public API --------------------------------------------------------


def render_ayah_frame(
    span: AyahSpan,
    t_ms: int,
    opts: RenderOptions | None = None,
    *,
    translation: str = "",
) -> Image.Image:
    """Render one transparent RGBA frame for ``span`` at absolute time ``t_ms``.

    Args:
        span: the ayah currently being recited.
        t_ms: absolute time (same clock as ``span.start_ms``/``end_ms``).
        opts: render options.
        translation: optional translation line.

    Returns:
        An ``RGBA`` :class:`PIL.Image.Image`, transparent except for text.
    """
    opts = opts or RenderOptions()
    img = Image.new("RGBA", (opts.width, opts.height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    alpha = _ayah_alpha(span, t_ms, opts.fade_ms)
    if alpha <= 0:
        return img  # fully transparent between/around ayahs

    cx = opts.width // 2
    cy = int(opts.height * opts.y_anchor)

    # --- Arabic line ---
    ar_font = _load_font(opts.font_path, opts.arabic_size)
    ar_text = _shape(span.text or span.ref)
    _draw_centered(
        draw, ar_text, cx, cy, ar_font, opts.arabic_color, alpha, opts.shadow
    )

    # --- Translation ---
    if opts.show_translation and translation:
        tr_font = _load_font(opts.translation_font_path, opts.translation_size)
        _draw_centered(
            draw,
            translation,
            cx,
            cy + opts.arabic_size + 40,
            tr_font,
            opts.translation_color,
            alpha * 0.85,
            opts.shadow,
        )

    # --- Ayah number medallion ---
    if opts.show_ayah_number:
        num_font = _load_font(opts.translation_font_path, opts.translation_size)
        _draw_centered(
            draw,
            f"{span.surah}:{span.ayah}",
            cx,
            cy - opts.arabic_size - 30,
            num_font,
            opts.arabic_color,
            alpha * 0.7,
            opts.shadow,
        )

    return img


def _ayah_alpha(span: AyahSpan, t_ms: int, fade_ms: int) -> float:
    """0..1 opacity for ayah-level highlight, with soft head/tail fades."""
    if t_ms < span.start_ms or t_ms > span.end_ms:
        return 0.0
    if fade_ms <= 0:
        return 1.0
    head = min(1.0, (t_ms - span.start_ms) / fade_ms)
    tail = min(1.0, (span.end_ms - t_ms) / fade_ms)
    return max(0.0, min(1.0, head, tail))


def _word_alpha(*args, **kwargs) -> float:  # pragma: no cover - future hook
    """Placeholder for opt-in word-by-word glow (Phase 5)."""
    raise NotImplementedError("word-level glow is a future opt-in")


def _draw_centered(draw, text, cx, cy, font, color, alpha, shadow):
    """Draw horizontally-centered text at vertical center ``cy``."""
    alpha = max(0, min(255, int(alpha if alpha > 1 else alpha * 255)))
    if alpha <= 0:
        return
    try:
        bbox = draw.textbbox((0, 0), text, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        ox, oy = bbox[0], bbox[1]
    except Exception:
        tw, th, ox, oy = font.getlength(text), font.size, 0, 0
    x = cx - tw // 2 - ox
    y = cy - th // 2 - oy
    if shadow:
        draw.text((x + 2, y + 3), text, font=font, fill=(0, 0, 0, int(alpha * 0.6)))
    draw.text((x, y), text, font=font, fill=(*color, alpha))


def frame_bytes(img: Image.Image) -> bytes:
    """Raw RGBA bytes for piping into ffmpeg (``-pix_fmt rgba``)."""
    if img.mode != "RGBA":
        img = img.convert("RGBA")
    return img.tobytes()
