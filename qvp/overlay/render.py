"""Frame rendering for the ayah video (text layer, RGBA).

Renders an ayah onto a transparent RGBA canvas.  For the default overlay
that canvas *is* the frame; with a background (see
:mod:`qvp.overlay.backgrounds`) ffmpeg composites this layer over it.

Design notes:
* Quran text is shown in Uthmani script with full diacritics (from the
  local alquran.cloud cache, falling back to the plain corpus text).  It is
  shaped by HarfBuzz and drawn by FreeType (:mod:`qvp.overlay.textshape`),
  so any OpenType font works -- each haraka sits on its own letter -- and
  translations in Urdu, Bengali, Chinese ... get a matching Noto font.
* Text is drawn into coverage masks, then coloured; shadow, outline, glow
  and the optional panel are mask operations, identical for every font.
* Long ayahs wrap onto several lines and shrink to fit; translations wrap
  too.  Layout: optional surah header, optional ``2:255`` label, the
  Arabic (optionally ending in an inline ﴿٢٥٥﴾ marker), then one or more
  translation blocks.
* An ayah's layer is drawn once and cached; frames copy it (or fade its
  alpha), which keeps rendering cheap for hour-long montages.
* Default highlight is **ayah-level**: the active ayah is shown at full
  strength with a soft fade at its head/tail.  Word-level glow is a future
  opt-in and slots in via :func:`_word_alpha`.
"""

from __future__ import annotations

import os
import unicodedata
from collections.abc import Sequence
from dataclasses import astuple, dataclass, field
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from qvp.overlay.arabic_text import uthmani_words
from qvp.overlay.spans import AyahSpan
from qvp.overlay.textshape import Shaped, has_glyphs, ink_box, metrics, shape
from qvp.overlay.textshape import blit as _blit

# ---- Render options ----------------------------------------------------

RGB = tuple[int, int, int]


@dataclass
class RenderOptions:
    width: int = 1920
    height: int = 1080
    arabic_size: int = 72
    translation_size: int = 30
    arabic_color: RGB = (232, 213, 163)  # warm gold
    translation_color: RGB = (210, 220, 235)
    shadow: bool = True
    show_translation: bool = True
    show_ayah_number: bool = True  # "2:255" label above the Arabic
    font_path: str | None = None  # Arabic font; auto-discovered if None
    translation_font_path: str | None = None  # Latin lines; Arabic font if None
    fade_ms: int = 350  # head/tail fade for ayah-level highlight
    y_anchor: float = 0.5  # vertical centre for position="center"
    margin_x: float = 0.07  # side margin as fraction of width
    arabic_line_height: float = 1.75  # x font size
    max_arabic_lines: int = 4  # shrink the font for longer ayahs ...
    min_arabic_size: int = 34  # ... but never below this
    max_block_height: float = 0.9  # text block may use this much of the height
    # Layout & effects (see qvp.overlay.style for the user-facing names)
    position: str = "center"  # center | lower | top
    outline_width: int = 0
    outline_color: RGB = (0, 0, 0)
    glow: int = 0  # glow blur radius in px (0 = off)
    glow_color: RGB = (245, 212, 138)
    panel: bool = False
    panel_color: RGB = (0, 0, 0)
    panel_opacity: float = 0.45
    panel_radius: int = 24
    surah_header: bool = False
    inline_ayah_marker: bool = False  # ﴿٢٥٥﴾ after the last word


# ---- Fonts --------------------------------------------------------------

_ARABIC_FONT_CANDIDATES = [
    "Amiri-Regular.ttf",
    "Amiri.ttf",
    "AmiriQuran-Regular.ttf",
    "ScheherazadeNew-Regular.ttf",
    "NotoNaskhArabic-Regular.ttf",
    "NotoNaskhArabic.ttf",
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
                return os.path.abspath(p)
    return None


@lru_cache(maxsize=1)
def _default_arabic_font() -> str:
    found = _find_arabic_font()
    if found:
        return found
    from qvp.overlay.fonts import ensure_font

    return ensure_font("Amiri")  # first run without fonts/: fetch it


def _arabic_font(opts: RenderOptions) -> str:
    if opts.font_path and os.path.isfile(opts.font_path):
        return opts.font_path
    return _default_arabic_font()


def _latin_font(opts: RenderOptions) -> str:
    if opts.translation_font_path and os.path.isfile(opts.translation_font_path):
        return opts.translation_font_path
    return _arabic_font(opts)


# ---- Public API --------------------------------------------------------


def render_ayah_frame(
    span: AyahSpan,
    t_ms: int,
    opts: RenderOptions | None = None,
    *,
    translation: str | Sequence[str] = "",
) -> Image.Image:
    """Render one RGBA frame for ``span`` at absolute time ``t_ms``.

    Args:
        span: the ayah currently being recited.
        t_ms: absolute time (same clock as ``span.start_ms``/``end_ms``).
        opts: render options.
        translation: one translation, or several (shown in order).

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
    span: AyahSpan, opts: RenderOptions, translation: str | Sequence[str] = ""
) -> Image.Image:
    """The ayah's fully opaque text layer (cached -- treat as read-only).

    Every frame of an ayah shows the same text, so it is laid out and drawn
    once; frames only copy it (or fade its alpha at the head/tail).
    """
    lines = _translation_lines(translation) if opts.show_translation else ()
    key = (span.surah, span.ayah, span.text, lines, astuple(opts))
    layer = _LAYER_CACHE.get(key)
    if layer is None:
        layer = _draw_layer(span, opts, lines)
        if len(_LAYER_CACHE) >= _LAYER_CACHE_MAX:
            _LAYER_CACHE.pop(next(iter(_LAYER_CACHE)))
        _LAYER_CACHE[key] = layer
    return layer


def _translation_lines(translation) -> tuple[str, ...]:
    if not translation:
        return ()
    if isinstance(translation, str):
        translation = (translation,)
    return tuple(t.strip() for t in translation if t and t.strip())


def display_words(span: AyahSpan) -> list[str]:
    """Words to show: Uthmani with diacritics when available, else plain."""
    words = uthmani_words(span.surah, span.ayah)
    if words:
        return words
    return (span.text or span.ref).split()


# ---- Layout ------------------------------------------------------------

_AR_DIGITS = str.maketrans("0123456789", "٠١٢٣٤٥٦٧٨٩")

# Colour roles: (colour attribute on RenderOptions, opacity)
_ROLES = {
    "arabic": ("arabic_color", 1.0),
    "header": ("arabic_color", 0.9),
    "label": ("arabic_color", 0.7),
    "translation": ("translation_color", 0.85),
}


@dataclass
class _Line:
    runs: list[Shaped]  # visual (left-to-right) order
    gap: float
    height: int
    role: str
    asc: float = 0.0
    desc: float = 0.0
    ink_top: float = 0.0  # ink extents relative to the baseline (y down)
    ink_bottom: float = 0.0

    @property
    def baseline(self) -> float:
        """Baseline offset from the top of the line box."""
        return (self.height - (self.asc + self.desc)) / 2 + self.asc

    @property
    def width(self) -> float:
        if not self.runs:
            return 0.0
        return sum(r.width for r in self.runs) + self.gap * (len(self.runs) - 1)


@dataclass
class _Block:
    lines: list[_Line] = field(default_factory=list)
    spacing: list[int] = field(default_factory=list)  # space *before* each line
    arabic_lines: int = 0
    arabic_size: int = 0

    def add(self, line: _Line, space_before: int = 0) -> None:
        self.lines.append(line)
        self.spacing.append(space_before if self.lines[:-1] else 0)

    @property
    def height(self) -> int:
        return sum(ln.height for ln in self.lines) + sum(self.spacing)


def _is_numeric(word: str) -> bool:
    return any(c.isdigit() for c in word) and all(
        unicodedata.category(c)[0] in "NPSZ" for c in word
    )


@lru_cache(maxsize=65536)
def _drawable(word: str, font: str) -> str:
    """*word* minus marks the font has no glyph for.

    Display fonts (Reem Kufi, Aref Ruqaa ...) lack some Uthmani signs
    (small high meem, waqf marks); dropping them beats drawing boxes.
    """
    from qvp.overlay.textshape import sized_font

    ft = sized_font(font, 16).ft
    return "".join(
        c
        for c in word
        if ft.get_char_index(ord(c))
        or not (unicodedata.category(c) == "Mn" or 0x06D6 <= ord(c) <= 0x06ED)
    )


def _shape_word(word: str, font: str, size: int) -> Shaped:
    # HarfBuzz does no bidi: keep digit runs left-to-right inside RTL text.
    return shape(word, font, size, "ltr" if _is_numeric(word) else None)


def _concat(parts: list[Shaped]) -> Shaped:
    """Join same-font runs side by side (left to right) into one run."""
    glyphs, x = [], 0.0
    for p in parts:
        glyphs += [(g, gx + x, gy) for g, gx, gy in p.glyphs]
        x += p.width
    return Shaped(tuple(glyphs), x, parts[0].font_path, parts[0].size)


def _ayah_marker(ayah: int, font: str, size: int) -> Shaped:
    """The inline end-of-ayah marker ﴿٢٥٥﴾ (visual order: ﴾ digits ﴿)."""
    digits = shape(str(ayah).translate(_AR_DIGITS), font, size, "ltr")
    if has_glyphs("﴾﴿", font):
        left = shape("﴿", font, size, "ltr")
        right = shape("﴾", font, size, "ltr")
    else:
        left, right = shape("(", font, size, "ltr"), shape(")", font, size, "ltr")
    return _concat([left, digits, right])


def _space(font: str, size: int) -> float:
    w = shape(" ", font, size).width
    return w if w > 0 else size * 0.28


def _wrap(tokens: list[Shaped], gap: float, max_w: float) -> list[list[Shaped]]:
    """Greedy line fill in logical order."""
    lines: list[list[Shaped]] = []
    cur: list[Shaped] = []
    width = 0.0
    for t in tokens:
        need = t.width + (gap if cur else 0)
        if cur and width + need > max_w:
            lines.append(cur)
            cur, width = [t], t.width
        else:
            cur.append(t)
            width += need
    if cur:
        lines.append(cur)
    return lines


def _make_line(runs, gap, height, role, rtl) -> _Line:
    runs = list(reversed(runs)) if rtl else list(runs)
    asc = max((metrics(r.font_path, r.size).ascent for r in runs), default=0)
    desc = max((metrics(r.font_path, r.size).descent for r in runs), default=0)
    boxes = [ink_box(r) for r in runs]
    top = min((b[1] for b in boxes if b[3] > b[1]), default=0)
    bottom = max((b[3] for b in boxes if b[3] > b[1]), default=0)
    return _Line(runs, gap, height, role, asc, desc, top, bottom)


def _clear_ink_overlaps(block: _Block, pad: int) -> None:
    """Add space wherever one line's ink would reach into the next line's.

    Stacked Uthmani marks (shadda + vowel + waqf sign) can rise above a
    line's box; without this they collide with the surah header or label.
    """
    for i in range(1, len(block.lines)):
        prev, cur = block.lines[i - 1], block.lines[i]
        between = (prev.height - prev.baseline) + block.spacing[i] + cur.baseline
        needed = prev.ink_bottom - cur.ink_top + pad
        if between < needed:
            block.spacing[i] += int(needed - between + 0.5)


def _translation_block(text, opts, size, max_w) -> list[_Line]:
    from qvp.overlay.fonts import font_for_text, text_script

    script = text_script(text)
    font = font_for_text(text, _latin_font(opts), _arabic_font(opts)) or _latin_font(
        opts
    )
    if script in ("cjk", "japanese"):
        tokens, gap = [c for c in text if not c.isspace()], 0.0
    else:
        tokens, gap = text.split(), _space(font, size)
    shaped = [_shape_word(t, font, size) for t in tokens]
    rtl = script == "arabic"
    line_h = int(size * 1.4)
    return [
        _make_line(ln, gap, line_h, "translation", rtl)
        for ln in _wrap(shaped, gap, max_w)
    ]


def _header_line(span: AyahSpan, opts, tr_size) -> _Line | None:
    from qvp.quran.translations import surah_names

    ar_name, en_name = surah_names(span.surah)
    runs = []
    if en_name:
        runs.append(shape(en_name, _latin_font(opts), tr_size, "ltr"))
    if ar_name:
        runs.append(shape(ar_name, _arabic_font(opts), int(tr_size * 1.35)))
    if not runs:
        return None
    gap = tr_size * 1.2
    return _make_line(runs, gap, int(tr_size * 2.3), "header", rtl=False)


def _layout_block(span, translations, opts: RenderOptions, scale: float) -> _Block:
    max_w = opts.width * (1 - 2 * opts.margin_x)
    ar_size = max(opts.min_arabic_size, int(opts.arabic_size * scale))
    tr_size = max(14, int(opts.translation_size * scale))
    ar_font = _arabic_font(opts)
    block = _Block(arabic_size=ar_size)

    if opts.surah_header:
        header = _header_line(span, opts, tr_size)
        if header:
            block.add(header)
    if opts.show_ayah_number:
        label = shape(f"{span.surah}:{span.ayah}", _latin_font(opts), tr_size, "ltr")
        block.add(_make_line([label], 0, int(tr_size * 1.6), "label", rtl=False))

    words = [
        _shape_word(_drawable(w, ar_font), ar_font, ar_size)
        for w in display_words(span)
    ]
    if opts.inline_ayah_marker:
        words.append(_ayah_marker(span.ayah, ar_font, ar_size))
    gap = max(8.0, ar_size / 4)
    ar_h = int(ar_size * opts.arabic_line_height)
    ar_lines = _wrap(words, gap, max_w)
    for ln in ar_lines:
        block.add(_make_line(ln, gap, ar_h, "arabic", rtl=True))
    block.arabic_lines = len(ar_lines)

    for i, text in enumerate(translations):
        lines = _translation_block(text, opts, tr_size, max_w)
        for j, ln in enumerate(lines):
            space = 0
            if j == 0:
                space = int(ar_size * 0.45) if i == 0 else int(tr_size * 0.7)
            block.add(ln, space)
    _clear_ink_overlaps(block, pad=max(4, tr_size // 4))
    return block


def _fit_block(span, translations, opts: RenderOptions) -> _Block:
    """Largest scale whose layout fits the line budget and the frame height.

    Long ayahs (2:282 has 128 words) shrink Arabic and translation together
    until the whole block fits; the Arabic never goes below
    ``min_arabic_size``.
    """
    budget = int(opts.height * opts.max_block_height)
    scale = 1.0
    while True:
        block = _layout_block(span, translations, opts, scale)
        fits = block.arabic_lines <= opts.max_arabic_lines and block.height <= budget
        if fits or block.arabic_size <= opts.min_arabic_size:
            return block
        scale *= 0.9


def _block_top(block: _Block, opts: RenderOptions) -> int:
    if opts.position == "lower":
        return int(opts.height * 0.93) - block.height
    if opts.position == "top":
        return int(opts.height * 0.07)
    return int(opts.height * opts.y_anchor) - block.height // 2


# ---- Drawing -----------------------------------------------------------


def _draw_layer(span: AyahSpan, opts: RenderOptions, translations: tuple[str, ...]):
    w, h = opts.width, opts.height
    block = _fit_block(span, translations, opts)
    masks: dict[str, np.ndarray] = {}
    y = _block_top(block, opts)
    x_min, x_max = w, 0
    for line, space in zip(block.lines, block.spacing, strict=True):
        y += space
        x = (w - line.width) / 2
        x_min, x_max = min(x_min, x), max(x_max, x + line.width)
        baseline = y + line.baseline
        mask = masks.setdefault(line.role, np.zeros((h, w), dtype=np.uint8))
        for run in line.runs:
            _blit(mask, run, x, baseline)
            x += run.width + line.gap
        y += line.height

    top = _block_top(block, opts)
    pad = int(block.arabic_size * 0.4)
    panel_box = (
        int(x_min) - pad,
        top - pad,
        int(x_max) + pad,
        top + block.height + pad,
    )
    return _compose(masks, opts, panel_box)


def _layer(color: RGB, alpha: np.ndarray, opacity: float = 1.0) -> Image.Image:
    a = alpha if opacity >= 1 else (alpha.astype(np.float32) * opacity).astype(np.uint8)
    img = Image.new("RGBA", (alpha.shape[1], alpha.shape[0]), (*color, 0))
    img.putalpha(Image.fromarray(a, "L"))
    return img


def _compose(
    masks: dict[str, np.ndarray], opts: RenderOptions, panel_box
) -> Image.Image:
    """Colour the masks and stack panel, glow, shadow, outline and fills."""
    out = Image.new("RGBA", (opts.width, opts.height), (0, 0, 0, 0))
    if opts.panel and masks:
        panel = Image.new("RGBA", out.size, (0, 0, 0, 0))
        fill = (*opts.panel_color, int(255 * opts.panel_opacity))
        ImageDraw.Draw(panel).rounded_rectangle(
            panel_box, radius=opts.panel_radius, fill=fill
        )
        out.alpha_composite(panel)
    if not masks:
        return out
    union = np.maximum.reduce(list(masks.values()))
    union_img = Image.fromarray(union, "L")
    if opts.glow > 0:
        glow = np.asarray(union_img.filter(ImageFilter.GaussianBlur(opts.glow)))
        glow = np.clip(glow.astype(np.float32) * 1.8, 0, 255).astype(np.uint8)
        out.alpha_composite(_layer(opts.glow_color, glow, 0.85))
    if opts.shadow:
        shadow = np.zeros_like(union)
        shadow[3:, 2:] = union[:-3, :-2]
        out.alpha_composite(_layer((0, 0, 0), shadow, 0.6))
    if opts.outline_width > 0:
        size = 2 * int(opts.outline_width) + 1
        ring = np.asarray(union_img.filter(ImageFilter.MaxFilter(size)))
        out.alpha_composite(_layer(opts.outline_color, ring))
    for role, mask in masks.items():
        attr, opacity = _ROLES[role]
        out.alpha_composite(_layer(getattr(opts, attr), mask, opacity))
    return out


# ---- Timing ------------------------------------------------------------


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
