"""True-alpha frame rendering for the overlay.

Renders an ayah onto a fully transparent RGBA canvas — no background, no
theme — so the output keys cleanly over real footage with no chroma work.

Design notes:
* Quran text is shown in Uthmani script with full diacritics (from the
  local alquran.cloud cache, falling back to the plain corpus text) and
  shaped by :mod:`qvp.overlay.arabic_text`, which places each haraka on its
  own letter even without libraqm.  Long ayahs wrap onto several lines and
  shrink to fit; the translation wraps too.
* An ayah's text layer is drawn once and cached; frames copy it (or fade
  its alpha), which keeps rendering cheap for hour-long montages.
* A real install ships the Amiri/Uthmani font via ``fonts/download_fonts.sh``;
  if no Arabic-capable font is found we fall back to Pillow's default so the
  alpha pipeline still works end-to-end (text just won't shape).
* Default highlight is **ayah-level**: the active ayah is shown at full
  strength with a soft fade at its head/tail.  Word-level glow is a future
  opt-in and slots in via :func:`_word_alpha`.
"""

from __future__ import annotations

import os
from dataclasses import astuple, dataclass
from functools import lru_cache

from PIL import Image, ImageDraw, ImageFont

from qvp.overlay.arabic_text import draw_arabic, text_size, uthmani_words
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
    margin_x: float = 0.07  # side margin as fraction of width
    arabic_line_height: float = 1.75  # x font size
    max_arabic_lines: int = 4  # shrink the font for longer ayahs ...
    min_arabic_size: int = 34  # ... but never below this
    max_block_height: float = 0.9  # text block may use this much of the height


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
    alpha = _ayah_alpha(span, t_ms, opts.fade_ms)
    if alpha <= 0:
        return Image.new("RGBA", (opts.width, opts.height), (0, 0, 0, 0))
    layer = render_ayah_layer(span, opts, translation)
    if alpha >= 1:
        return layer.copy()
    return fade(layer, alpha)


def fade(layer: Image.Image, alpha: float) -> Image.Image:
    """Copy of ``layer`` with its alpha channel scaled by ``alpha`` (0..1)."""
    out = layer.copy()
    out.putalpha(out.getchannel("A").point(lambda v: int(v * alpha)))
    return out


_LAYER_CACHE: dict = {}
_LAYER_CACHE_MAX = 8


def render_ayah_layer(
    span: AyahSpan, opts: RenderOptions, translation: str = ""
) -> Image.Image:
    """The ayah's fully opaque text layer (cached -- treat as read-only).

    Every frame of an ayah shows the same text, so it is laid out and drawn
    once; frames only copy it (or fade its alpha at the head/tail).
    """
    key = (span.surah, span.ayah, span.text, translation, astuple(opts))
    layer = _LAYER_CACHE.get(key)
    if layer is None:
        layer = _draw_layer(span, opts, translation)
        if len(_LAYER_CACHE) >= _LAYER_CACHE_MAX:
            _LAYER_CACHE.pop(next(iter(_LAYER_CACHE)))
        _LAYER_CACHE[key] = layer
    return layer


def display_words(span: AyahSpan) -> list[str]:
    """Words to show: Uthmani with diacritics when available, else plain."""
    words = uthmani_words(span.surah, span.ayah)
    if words:
        return words
    return (span.text or span.ref).split()


@dataclass
class _Block:
    """A laid-out ayah: fonts, wrapped lines and line heights."""

    ar_font: ImageFont.FreeTypeFont
    lines: list[list[str]]
    tr_font: ImageFont.FreeTypeFont
    tr_lines: list[str]
    ar_line_h: int
    tr_line_h: int
    num_h: int
    gap: int

    @property
    def height(self) -> int:
        h = self.num_h + len(self.lines) * self.ar_line_h
        if self.tr_lines:
            h += self.gap + len(self.tr_lines) * self.tr_line_h
        return h


def _layout_block(words, translation, opts: RenderOptions, scale: float) -> _Block:
    max_w = int(opts.width * (1 - 2 * opts.margin_x))
    ar_size = max(opts.min_arabic_size, int(opts.arabic_size * scale))
    tr_size = max(14, int(opts.translation_size * scale))
    ar_font = _load_font(opts.font_path, ar_size)
    tr_font = _load_font(opts.translation_font_path, tr_size)
    show_tr = opts.show_translation and translation
    return _Block(
        ar_font=ar_font,
        lines=_wrap_arabic(words, ar_font, max_w),
        tr_font=tr_font,
        tr_lines=_wrap_latin(translation, tr_font, max_w) if show_tr else [],
        ar_line_h=int(ar_size * opts.arabic_line_height),
        tr_line_h=int(tr_size * 1.4),
        num_h=int(tr_size * 1.6) if opts.show_ayah_number else 0,
        gap=int(ar_size * 0.45),
    )


def _fit_block(words, translation, opts: RenderOptions) -> _Block:
    """Largest scale whose layout fits the line budget and the frame height.

    Long ayahs (2:282 has 128 words) shrink Arabic and translation together
    until the whole block fits; the Arabic never goes below
    ``min_arabic_size``.
    """
    budget = int(opts.height * opts.max_block_height)
    scale = 1.0
    while True:
        block = _layout_block(words, translation, opts, scale)
        fits = len(block.lines) <= opts.max_arabic_lines and block.height <= budget
        at_min = block.ar_font.size <= opts.min_arabic_size
        if fits or at_min:
            return block
        scale *= 0.9


def _draw_layer(span: AyahSpan, opts: RenderOptions, translation: str):
    img = Image.new("RGBA", (opts.width, opts.height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    b = _fit_block(display_words(span), translation, opts)
    y = int(opts.height * opts.y_anchor) - b.height // 2
    cx = opts.width // 2

    if opts.show_ayah_number:
        num = f"{span.surah}:{span.ayah}"
        _draw_line(draw, num, cx, y, b.tr_font, opts.arabic_color, 0.7, opts.shadow)
        y += b.num_h
    for line in b.lines:
        _draw_arabic_line(draw, line, cx, y, b.ar_font, opts)
        y += b.ar_line_h
    if b.tr_lines:
        y += b.gap
        for line in b.tr_lines:
            color = opts.translation_color
            _draw_line(draw, line, cx, y, b.tr_font, color, 0.85, opts.shadow)
            y += b.tr_line_h
    return img


def _draw_arabic_line(draw, words: list[str], cx: int, top: int, font, opts):
    """Lay one line of words out right-to-left, centred on ``cx``."""
    gap = _word_gap(font)
    widths = [text_size(w, font)[0] for w in words]
    line_w = sum(widths) + gap * (len(words) - 1)
    x = cx + line_w // 2  # start at the right edge
    for word, width in zip(words, widths, strict=True):
        x -= width
        if opts.shadow:
            draw_arabic(draw, (x + 2, top + 3), word, font, (0, 0, 0, 153))
        draw_arabic(draw, (x, top), word, font, (*opts.arabic_color, 255))
        x -= gap


def _word_gap(font) -> int:
    return max(8, font.size // 4)


def _wrap_arabic(words: list[str], font, max_w: int) -> list[list[str]]:
    gap = _word_gap(font)
    lines: list[list[str]] = []
    cur: list[str] = []
    width = 0
    for w in words:
        ww = text_size(w, font)[0]
        need = ww + (gap if cur else 0)
        if cur and width + need > max_w:
            lines.append(cur)
            cur, width = [w], ww
        else:
            cur.append(w)
            width += need
    if cur:
        lines.append(cur)
    return lines


def _wrap_latin(text: str, font, max_w: int) -> list[str]:
    lines: list[str] = []
    cur = ""
    for word in text.split():
        trial = f"{cur} {word}".strip()
        if cur and font.getlength(trial) > max_w:
            lines.append(cur)
            cur = word
        else:
            cur = trial
    if cur:
        lines.append(cur)
    return lines


def _draw_line(draw, text, cx, top, font, color, alpha, shadow):
    """Draw a centred (non-Arabic) line with its top at ``top``."""
    a = max(0, min(255, int(alpha * 255)))
    x = cx - int(font.getlength(text)) // 2
    if shadow:
        draw.text((x + 2, top + 3), text, font=font, fill=(0, 0, 0, int(a * 0.6)))
    draw.text((x, top), text, font=font, fill=(*color, a))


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


def frame_bytes(img: Image.Image) -> bytes:
    """Raw RGBA bytes for piping into ffmpeg (``-pix_fmt rgba``)."""
    if img.mode != "RGBA":
        img = img.convert("RGBA")
    return img.tobytes()
