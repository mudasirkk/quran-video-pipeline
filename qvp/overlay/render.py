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
import warnings
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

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
    margin: int = 80  # horizontal safe margin on each side
    max_arabic_lines: int = 4  # wrap up to this; then shrink the font
    min_arabic_size: int = 24  # auto-fit never goes below this


# ---- Font discovery (graceful) ----------------------------------------

_ARABIC_FONT_CANDIDATES = [
    "Amiri-Regular.ttf",
    "Amiri.ttf",
    "AmiriQuran-Regular.ttf",
    "ScheherazadeNew-Regular.ttf",
    "NotoNaskhArabic-Regular.ttf",
    "KFGQPC-Uthmanic-Script-HAFS.ttf",
]


# Repo root (this file lives at qvp/overlay/render.py) — font discovery must
# not depend on os.getcwd(), which varies with how the CLI is invoked.
_REPO_ROOT = Path(__file__).resolve().parents[2]


def _search_dirs() -> list[str]:
    dirs = []
    if os.environ.get("QVP_FONTS_DIR"):
        dirs.append(os.environ["QVP_FONTS_DIR"])
    dirs += [
        str(_REPO_ROOT / "fonts"),
        os.path.join(os.getcwd(), "fonts"),  # secondary fallback only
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
    # Last resort: walk for any *.ttf in the fonts dirs (repo first, then cwd).
    for fonts_dir in (str(_REPO_ROOT / "fonts"), os.path.join(os.getcwd(), "fonts")):
        if os.path.isdir(fonts_dir):
            for f in sorted(os.listdir(fonts_dir)):
                if f.lower().endswith((".ttf", ".otf")):
                    return os.path.join(fonts_dir, f)
    return None


@lru_cache(maxsize=32)
def _load_font(path: str | None, size: int) -> ImageFont.FreeTypeFont:
    if path and os.path.isfile(path):
        return ImageFont.truetype(path, size)
    found = _find_arabic_font()
    if found:
        return ImageFont.truetype(found, size)
    # No Arabic font available — keep the pipeline working with the default.
    _warn_once(
        "no Arabic-capable font found (run fonts/download_fonts.sh or set "
        "QVP_FONTS_DIR); falling back to Pillow's default font"
    )
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10 default has no size
        return ImageFont.load_default()


@lru_cache(maxsize=8)
def _warn_once(message: str) -> None:
    """Emit each distinct renderer warning only once per process."""
    warnings.warn(message, RuntimeWarning, stacklevel=3)


# ---- Arabic shaping (optional) ----------------------------------------


def _shape(text: str) -> str:
    """Reshape + bidi-reorder Arabic when libs are present; else return as-is.

    Must be applied **per rendered line**: bidi reordering across a wrapped
    block would scramble word order between lines.
    """
    try:
        import arabic_reshaper
        from bidi import get_display

        return get_display(arabic_reshaper.reshape(text))
    except Exception:
        _warn_once(
            "arabic-reshaper/python-bidi unavailable; rendering unshaped "
            "Arabic text (install both for correct glyph shaping)"
        )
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
    max_w = max(1, opts.width - 2 * opts.margin)

    # --- Arabic block (wrapped + auto-fit, centered on cy) ---
    ar_size, ar_lines = _fit_arabic(
        span.text or span.ref,
        opts.font_path,
        opts.arabic_size,
        max_w,
        opts.max_arabic_lines,
        opts.min_arabic_size,
    )
    ar_font = _load_font(opts.font_path, ar_size)
    line_h = int(ar_size * 1.55)  # headroom for tashkeel above/below glyphs
    block_top = cy - (line_h * len(ar_lines)) // 2
    for i, line in enumerate(ar_lines):
        # Shape per line so word order across wrapped RTL lines stays correct
        # (first words of the ayah on the top line).
        _draw_centered(
            draw,
            _shape(line),
            cx,
            block_top + line_h * i + line_h // 2,
            ar_font,
            opts.arabic_color,
            alpha,
            opts.shadow,
        )
    block_bottom = block_top + line_h * len(ar_lines)

    # --- Translation (below the Arabic block; wraps, capped at 2 lines) ---
    if opts.show_translation and translation:
        tr_font = _load_font(opts.translation_font_path, opts.translation_size)
        tr_lines = _wrap_words(translation, tr_font, max_w)
        if len(tr_lines) > 2:
            tr_lines = [tr_lines[0], tr_lines[1] + " …"]
        tr_h = int(opts.translation_size * 1.4)
        for i, line in enumerate(tr_lines):
            _draw_centered(
                draw,
                line,
                cx,
                block_bottom + 25 + tr_h * i + tr_h // 2,
                tr_font,
                opts.translation_color,
                alpha * 0.85,
                opts.shadow,
            )

    # --- Ayah number medallion (above the Arabic block) ---
    if opts.show_ayah_number:
        num_font = _load_font(opts.translation_font_path, opts.translation_size)
        _draw_centered(
            draw,
            f"{span.surah}:{span.ayah}",
            cx,
            block_top - 30,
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


# ---- Wrapping + auto-fit -----------------------------------------------

# Throwaway 1x1 canvas used purely for text measurement (textbbox needs a draw).
_MEASURE_DRAW = ImageDraw.Draw(Image.new("RGBA", (1, 1)))


def _line_width(text: str, font) -> int:
    """Pixel width of ``text`` as it will actually render (shaped first)."""
    shaped = _shape(text)
    try:
        bbox = _MEASURE_DRAW.textbbox((0, 0), shaped, font=font)
        return bbox[2] - bbox[0]
    except Exception:
        return int(font.getlength(shaped))


def _wrap_words(text: str, font, max_width: int) -> list[str]:
    """Greedy word-wrap to ``max_width``, in *logical* (unshaped) order.

    Wrapping happens before bidi/shaping, so for RTL text the first words of
    the ayah land on the first (top) line; each line is then shaped
    individually at draw time.  A single word wider than ``max_width`` gets
    its own line (the auto-fit shrink in :func:`_fit_arabic` handles it).
    """
    lines: list[str] = []
    cur: list[str] = []
    for w in text.split():
        if cur and _line_width(" ".join(cur + [w]), font) > max_width:
            lines.append(" ".join(cur))
            cur = [w]
        else:
            cur.append(w)
    if cur:
        lines.append(" ".join(cur))
    return lines or [""]


@lru_cache(maxsize=128)
def _fit_arabic(
    text: str,
    font_path: str | None,
    base_size: int,
    max_width: int,
    max_lines: int,
    min_size: int,
) -> tuple[int, tuple[str, ...]]:
    """Wrap ``text`` and shrink the font until it fits.

    Steps the size down from ``base_size`` until the text wraps into at most
    ``max_lines`` lines with every line (even a single long word) no wider
    than ``max_width``, bottoming out at ``min_size``.  Cached because the
    same ayah is laid out identically on every frame it appears in.

    Returns:
        ``(font_size, lines)`` with lines in logical (reading) order.
    """
    size = base_size
    while True:
        font = _load_font(font_path, size)
        lines = _wrap_words(text, font, max_width)
        widest = max(_line_width(ln, font) for ln in lines)
        if (len(lines) <= max_lines and widest <= max_width) or size <= min_size:
            return size, tuple(lines)
        size = max(min_size, size - 6)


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
