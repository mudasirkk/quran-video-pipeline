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
* The layer is made of *elements*: the surah header, the ``2:255`` label,
  the Arabic (optionally ending in a ﴿٢٥٥﴾ or ۝ marker) and the
  translations (one element each, or one group).  In the **auto** layout
  they stack at ``position``; long ayahs shrink to fit, the translation never
  below a legible minimum.  In the **custom** layout every element has its
  own box (dragged in the style editor) and its text shrinks to fit that
  box, so no ayah can push one element into another.
* Text is drawn into coverage masks, then coloured; shadow, outline, glow
  and the optional panel are mask operations, identical for every font.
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
from dataclasses import astuple, dataclass, field, replace
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from qvp.overlay.arabic_text import uthmani_words
from qvp.overlay.spans import AyahSpan
from qvp.overlay.textshape import Shaped, has_glyphs, ink_box, metrics, shape
from qvp.overlay.textshape import blit as _blit

# ---- Render options ----------------------------------------------------

RGB = tuple[int, int, int]


@dataclass(frozen=True)
class ElementSpec:
    """One text element as the renderer sees it (see ``style.Element``).

    ``box`` is ``(x, y, w, h)`` in canvas fractions for the custom layout,
    ``None`` to stack it in the auto layout.  ``size`` 0 and ``color`` None
    inherit the option-wide values.
    """

    key: str  # header | number | arabic | translations | tr:<edition>
    box: tuple[float, float, float, float] | None = None
    size: int = 0
    color: RGB | None = None
    align: str = "center"
    valign: str = "middle"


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
    max_arabic_lines: int = 99  # legacy knob; the fit is height-based now
    min_arabic_size: int = 34  # long ayahs shrink, but never below this
    min_translation_size: int = 22  # legible floor (px at a 1080 short side)
    max_block_height: float = 0.9  # auto layout may use this much of the height
    # Layout & effects (see qvp.overlay.style for the user-facing names)
    position: str = "center"  # center | lower | top
    outline_width: int = 0
    outline_color: RGB = (0, 0, 0)
    glow: int = 0  # glow blur radius in px (0 = off)
    glow_color: RGB = (245, 212, 138)
    word_highlight: bool = False  # light up the word being recited
    highlight_color: RGB = (255, 209, 102)
    panel: bool = False
    panel_color: RGB = (0, 0, 0)
    panel_opacity: float = 0.45
    panel_radius: int = 24
    surah_header: bool = False
    inline_ayah_marker: bool = False  # ﴿٢٥٥﴾ after the last word
    medallion_marker: bool = False  # ۝ end-of-ayah medallion after it
    # Per-element layout/overrides; () = derive from the flags above
    elements: tuple[ElementSpec, ...] = ()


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


@dataclass
class ElementLayer:
    """One rendered element, for the style editor's live canvas."""

    key: str
    image: Image.Image  # RGBA crop (text + effects [+ its own panel])
    x: int  # where the crop sits on the canvas
    y: int
    rect: tuple[int, int, int, int]  # the text's layout box (x0, y0, x1, y1)
    box: tuple[int, int, int, int] | None  # custom-layout box (x, y, w, h) px
    overflow: bool  # text did not fit its box even at the minimum size
    size: int  # the font size actually used (after shrink-to-fit)


def render_element_layers(
    span: AyahSpan, opts: RenderOptions, translation: str | Sequence[str] = ""
) -> tuple[list[ElementLayer], ElementLayer | None]:
    """Each element drawn on its own, plus the shared panel (auto layout).

    Compositing these in order reproduces :func:`render_ayah_layer`.
    """
    lines = _translation_lines(translation) if opts.show_translation else ()
    placed = _place_elements(span, opts, lines)
    panel = None
    if opts.panel and not _is_custom(opts) and placed:
        box = _panel_box([p.rect for p in placed], _panel_pad(placed, opts))
        img, x0, y0 = _panel_image(box, opts)
        panel = ElementLayer("panel", img, x0, y0, box, None, False, 0)
    layers = []
    for p in placed:
        img, x0, y0 = _draw_element(p, opts, own_panel=opts.panel and p.box is not None)
        layers.append(
            ElementLayer(p.key, img, x0, y0, p.rect, p.box, p.overflow, p.size)
        )
    return layers, panel


def _translation_lines(translation) -> tuple[str, ...]:
    """Translations in edition order; a missing one stays as ``""``."""
    if not translation:
        return ()
    if isinstance(translation, str):
        translation = (translation,)
    out = tuple((t or "").strip() for t in translation)
    return out if any(out) else ()


def display_words(span: AyahSpan) -> list[str]:
    """Words to show: Uthmani with diacritics when available, else plain."""
    words = uthmani_words(span.surah, span.ayah)
    if words:
        return words
    return (span.text or span.ref).split()


# ---- Lines -------------------------------------------------------------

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
    # id(shaped word) -> index in the ayah's display words (Arabic block only)
    word_index: dict[int, int] = field(default_factory=dict)

    def add(self, line: _Line, space_before: int = 0) -> None:
        self.lines.append(line)
        self.spacing.append(space_before if self.lines[:-1] else 0)

    @property
    def height(self) -> int:
        return sum(ln.height for ln in self.lines) + sum(self.spacing)

    @property
    def width(self) -> float:
        return max((ln.width for ln in self.lines), default=0.0)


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
    """The inline end-of-ayah marker ﴿٢٥٥﴾, brackets curving outwards.

    Laid out left to right: U+FD3E (drawn like "(") on the left, the
    digits, U+FD3F (drawn like ")") on the right -- the way a mushaf
    encloses the number.
    """
    digits = shape(str(ayah).translate(_AR_DIGITS), font, size, "ltr")
    if has_glyphs("﴾﴿", font):
        left = shape("﴾", font, size, "ltr")
        right = shape("﴿", font, size, "ltr")
    else:
        left, right = shape("(", font, size, "ltr"), shape(")", font, size, "ltr")
    return _concat([left, digits, right])


def _medallion_marker(ayah: int, font: str, size: int) -> Shaped:
    """The ۝ end-of-ayah medallion with the number inside it.

    Fonts with Quranic support (Amiri, Scheherazade, Noto Naskh) enclose
    the digits that follow U+06DD.  Fonts without the glyph fall back to
    the bracket marker.
    """
    if not has_glyphs("۝", font):
        return _ayah_marker(ayah, font, size)
    return _enclosed_medallion(str(ayah).translate(_AR_DIGITS), font, size)


@lru_cache(maxsize=4096)
def _enclosed_medallion(digits: str, font: str, size: int) -> Shaped:
    """Shape ۝ + digits so the digits land inside the medallion.

    Fonts disagree on the pen position their digit offsets assume (Noto
    Naskh: the medallion's origin; Amiri / Scheherazade: its far side), so
    try both directions and keep the one whose digits sit inside the ring.
    """
    from qvp.overlay.textshape import sized_font

    f = sized_font(font, size)
    best, best_err = None, None
    for direction in ("rtl", "ltr"):
        sh = shape("۝" + digits, font, size, direction)
        ring = [g for g in sh.glyphs if f.glyph(g[0])[0].shape[1] > size * 0.6]
        if not ring:
            continue
        rg, rx, _ = ring[0]
        _, rl, _ = f.glyph(rg)
        r0 = rx + rl
        r1 = r0 + f.glyph(rg)[0].shape[1]
        err = 0.0
        for g, x, _ in sh.glyphs:
            if (g, x) == (rg, rx):
                continue
            arr, gl, _ = f.glyph(g)
            cx = x + gl + arr.shape[1] / 2
            err += max(0.0, r0 - cx, cx - r1)
        if best_err is None or err < best_err:
            best, best_err = sh, err
    sh = best or shape("۝" + digits, font, size, "rtl")
    left = ink_box(sh)[0]
    if left < 0:  # keep the ink at x >= 0 so it lines up as a word
        sh = Shaped(
            tuple((g, x - left, y) for g, x, y in sh.glyphs),
            max(sh.width, ink_box(sh)[2]) - left,
            sh.font_path,
            sh.size,
        )
    return sh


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


# ---- Element content ---------------------------------------------------


def _role(key: str) -> str:
    if key == "arabic":
        return "arabic"
    if key == "header":
        return "header"
    if key == "number":
        return "label"
    return "translation"


def _is_custom(opts: RenderOptions) -> bool:
    return any(s.box is not None for s in opts.elements)


def _element_specs(opts: RenderOptions, translations: tuple[str, ...]):
    """``[(spec, texts)]`` for the visible elements, top to bottom."""
    specs = list(opts.elements)
    if not specs:  # legacy options: derive from the flags
        if opts.surah_header:
            specs.append(ElementSpec("header"))
        if opts.show_ayah_number:
            specs.append(ElementSpec("number"))
        specs.append(ElementSpec("arabic"))
        if translations:
            specs.append(ElementSpec("translations"))
    out, tr_i = [], 0
    tr_specs = [s for s in specs if s.key.startswith("tr:")]
    for s in specs:
        if s.key == "translations":
            texts = tuple(t for t in translations if t)
            if texts:
                out.append((s, texts))
        elif s.key.startswith("tr:"):
            text = translations[tr_i] if tr_i < len(translations) else ""
            tr_i += 1
            if s is tr_specs[-1] and tr_i < len(translations):
                # more translations than boxes: stack the rest in the last
                text = "\n".join(t for t in (text, *translations[tr_i:]) if t)
            if text:
                out.append((s, tuple(text.split("\n"))))
        else:
            out.append((s, ()))
    return out


def _base_size(spec: ElementSpec, opts: RenderOptions) -> int:
    if spec.size:
        return int(spec.size)
    return opts.arabic_size if spec.key == "arabic" else opts.translation_size


def _min_size(spec: ElementSpec, opts: RenderOptions) -> int:
    base = _base_size(spec, opts)
    if spec.key == "arabic":
        return min(base, opts.min_arabic_size)
    short = min(opts.width, opts.height)
    floor = max(10, round(opts.min_translation_size * short / 1080))
    if spec.key in ("header", "number"):
        floor = int(floor * 0.8)
    return min(base, floor)


def _build(span, spec, texts, size, max_w, opts) -> _Block:
    """Lay out one element's lines at font *size*, wrapped to *max_w*."""
    block = _Block()
    if spec.key == "header":
        line = _header_line(span, opts, size)
        if line:
            block.add(line)
    elif spec.key == "number":
        label = shape(f"{span.surah}:{span.ayah}", _latin_font(opts), size, "ltr")
        block.add(_make_line([label], 0, int(size * 1.6), "label", rtl=False))
    elif spec.key == "arabic":
        font = _arabic_font(opts)
        words = [
            _shape_word(_drawable(w, font), font, size) for w in display_words(span)
        ]
        block.word_index = {id(w): i for i, w in enumerate(words)}
        if opts.medallion_marker:
            words.append(_medallion_marker(span.ayah, font, size))
        elif opts.inline_ayah_marker:
            words.append(_ayah_marker(span.ayah, font, size))
        gap = max(8.0, size / 4)
        line_h = int(size * opts.arabic_line_height)
        for ln in _wrap(words, gap, max_w):
            block.add(_make_line(ln, gap, line_h, "arabic", rtl=True))
    else:
        for i, text in enumerate(texts):
            for j, ln in enumerate(_translation_block(text, opts, size, max_w)):
                block.add(ln, int(size * 0.7) if (i and j == 0) else 0)
    _clear_ink_overlaps(block, pad=max(3, size // 6))
    return block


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


# ---- Placement ---------------------------------------------------------


@dataclass
class _Placed:
    key: str
    block: _Block
    top: float  # y of the block's first line box
    left: float  # x of the area the lines are aligned in
    area_w: float  # width of that area
    align: str
    rect: tuple[int, int, int, int]  # (x0, y0, x1, y1) of the text
    box: tuple[int, int, int, int] | None
    overflow: bool
    size: int
    color: RGB | None

    def line_xs(self):
        """``(line, x, baseline)`` for every line, in canvas pixels."""
        y = self.top
        for line, space in zip(self.block.lines, self.block.spacing, strict=True):
            y += space
            if self.align == "left":
                x = self.left
            elif self.align == "right":
                x = self.left + self.area_w - line.width
            else:
                x = self.left + (self.area_w - line.width) / 2
            yield line, x, y + line.baseline
            y += line.height


def _rect_of(p: _Placed) -> tuple[int, int, int, int]:
    xs = [(x, x + line.width) for line, x, _ in p.line_xs()]
    x0 = min((a for a, _ in xs), default=p.left)
    x1 = max((b for _, b in xs), default=p.left)
    return (int(x0), int(p.top), int(x1 + 0.5), int(p.top + p.block.height + 0.5))


def _place_elements(span, opts: RenderOptions, translations) -> list[_Placed]:
    items = _element_specs(opts, translations)
    if not items:
        return []
    if _is_custom(opts):
        return [_place_in_box(span, s, t, opts) for s, t in items]
    return _place_auto(span, items, opts)


def _place_in_box(span, spec: ElementSpec, texts, opts: RenderOptions) -> _Placed:
    """Custom layout: shrink the element's text until it fits its box."""
    W, H = opts.width, opts.height
    box = spec.box or (opts.margin_x, 0.1, 1 - 2 * opts.margin_x, 0.3)
    bx, by, bw, bh = box[0] * W, box[1] * H, box[2] * W, box[3] * H
    size, floor = _base_size(spec, opts), _min_size(spec, opts)
    while True:
        block = _build(span, spec, texts, size, bw, opts)
        fits = block.height <= bh and block.width <= bw + 0.5
        if fits or size <= floor:
            break
        size = max(floor, int(size * 0.92))
    slack = bh - block.height
    top = by + {"top": 0, "middle": slack / 2, "bottom": slack}.get(spec.valign, 0)
    if slack < 0:
        top = by  # overflowing text runs off the bottom, never over the top
    p = _Placed(
        spec.key,
        block,
        top,
        bx,
        bw,
        spec.align,
        (0, 0, 0, 0),
        (int(bx), int(by), int(bw), int(bh)),
        not fits,
        size,
        spec.color,
    )
    p.rect = _rect_of(p)
    return p


def _gap_before(key: str, prev: str | None, sizes: dict) -> int:
    if prev is None:
        return 0
    if _role(key) == "translation":
        if _role(prev) == "translation":
            return int(sizes[key] * 0.7)
        return int(sizes.get("arabic", sizes[key]) * 0.45)
    if key == "arabic":
        return int(sizes["arabic"] * 0.1)
    return 0


def _place_auto(span, items, opts: RenderOptions) -> list[_Placed]:
    """Auto layout: stack the elements; shrink long ayahs to fit.

    Arabic and translations shrink together, but a translation stops at a
    legible minimum and the Arabic at ``min_arabic_size``.
    """
    W, H = opts.width, opts.height
    max_w = W * (1 - 2 * opts.margin_x)
    budget = int(H * opts.max_block_height)
    scale = 1.0
    while True:
        sizes, blocks = {}, {}
        for spec, texts in items:
            size = max(_min_size(spec, opts), int(_base_size(spec, opts) * scale))
            sizes[spec.key] = size
            blocks[spec.key] = _build(span, spec, texts, size, max_w, opts)
        # One block over everything so ink clearance works across elements.
        whole, owner, prev = _Block(), [], None
        for spec, _ in items:
            b = blocks[spec.key]
            for i, (ln, sp) in enumerate(zip(b.lines, b.spacing, strict=True)):
                whole.add(ln, _gap_before(spec.key, prev, sizes) if i == 0 else sp)
                owner.append(spec.key)
            prev = spec.key
        _clear_ink_overlaps(whole, pad=max(4, opts.translation_size // 4))
        ar = sizes.get("arabic", 0)
        if whole.height <= budget or ar <= opts.min_arabic_size or scale < 0.2:
            break
        scale *= 0.92

    if opts.position == "lower":
        top = int(H * 0.93) - whole.height
    elif opts.position == "top":
        top = int(H * 0.07)
    else:
        top = int(H * opts.y_anchor) - whole.height // 2
    top = max(top, 0) if whole.height <= H else top

    placed, y, i = [], float(top), 0
    for spec, _ in items:
        el = _Block(word_index=blocks[spec.key].word_index)
        start = None
        while i < len(whole.lines) and owner[i] == spec.key:
            y += whole.spacing[i]
            if start is None:
                start = y
            el.add(whole.lines[i], 0 if not el.lines else whole.spacing[i])
            y += whole.lines[i].height
            i += 1
        if start is None:
            continue
        p = _Placed(
            spec.key,
            el,
            start,
            W * opts.margin_x,
            max_w,
            spec.align,
            (0, 0, 0, 0),
            None,
            whole.height > budget and spec.key == "arabic",
            sizes[spec.key],
            spec.color,
        )
        p.rect = _rect_of(p)
        placed.append(p)
    return placed


# ---- Drawing -----------------------------------------------------------


def _effect_pad(opts: RenderOptions) -> int:
    return int(opts.outline_width + opts.glow * 3 + 8 + (4 if opts.shadow else 0))


def _panel_pad(placed: list[_Placed], opts: RenderOptions) -> int:
    ar = next((p.size for p in placed if p.key == "arabic"), opts.arabic_size)
    return int(ar * 0.4)


def _panel_box(rects, pad) -> tuple[int, int, int, int]:
    return (
        min(r[0] for r in rects) - pad,
        min(r[1] for r in rects) - pad,
        max(r[2] for r in rects) + pad,
        max(r[3] for r in rects) + pad,
    )


def _panel_image(box, opts: RenderOptions):
    x0, y0, x1, y1 = box
    img = Image.new("RGBA", (max(1, x1 - x0), max(1, y1 - y0)), (0, 0, 0, 0))
    fill = (*opts.panel_color, int(255 * opts.panel_opacity))
    ImageDraw.Draw(img).rounded_rectangle(
        (0, 0, img.width - 1, img.height - 1), radius=opts.panel_radius, fill=fill
    )
    return img, x0, y0


def _draw_element(p: _Placed, opts: RenderOptions, own_panel: bool = False):
    """``(rgba, x0, y0)``: the element's text + effects, cropped."""
    pad = _effect_pad(opts)
    lines = list(p.line_xs())
    x0 = y0 = 10**9
    x1 = y1 = -(10**9)
    for line, x, base in lines:
        x0, x1 = min(x0, x - p.size * 0.5), max(x1, x + line.width + p.size * 0.5)
        y0 = min(y0, base + line.ink_top)
        y1 = max(y1, base + line.ink_bottom)
    if not lines:
        return Image.new("RGBA", (1, 1), (0, 0, 0, 0)), 0, 0
    panel_pad = int(p.size * 0.35)
    if own_panel:
        r = p.rect
        x0, y0 = min(x0, r[0] - panel_pad), min(y0, r[1] - panel_pad)
        x1, y1 = max(x1, r[2] + panel_pad), max(y1, r[3] + panel_pad)
    cx0, cy0 = int(x0) - pad, int(y0) - pad
    cw, ch = int(x1) + pad - cx0, int(y1) + pad - cy0
    masks: dict[str, np.ndarray] = {}
    for line, x, base in lines:
        mask = masks.setdefault(line.role, np.zeros((ch, cw), dtype=np.uint8))
        for run in line.runs:
            _blit(mask, run, x - cx0, base - cy0)
            x += run.width + line.gap
    out = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    if own_panel:
        r = p.rect
        box = (
            r[0] - panel_pad - cx0,
            r[1] - panel_pad - cy0,
            r[2] + panel_pad - cx0,
            r[3] + panel_pad - cy0,
        )
        fill = (*opts.panel_color, int(255 * opts.panel_opacity))
        ImageDraw.Draw(out).rounded_rectangle(box, radius=opts.panel_radius, fill=fill)
    out.alpha_composite(_effects(masks, opts, p.color))
    return out, cx0, cy0


def _draw_layer(span: AyahSpan, opts: RenderOptions, translations: tuple[str, ...]):
    layers, panel = render_element_layers(span, opts, translations)
    out = Image.new("RGBA", (opts.width, opts.height), (0, 0, 0, 0))
    for el in ([panel] if panel else []) + layers:
        _paste(out, el.image, el.x, el.y)
    return out


def _paste(dst: Image.Image, src: Image.Image, x: int, y: int) -> None:
    """alpha_composite *src* at (x, y), clipping at the canvas edges."""
    sx0, sy0 = max(0, -x), max(0, -y)
    sx1 = min(src.width, dst.width - x)
    sy1 = min(src.height, dst.height - y)
    if sx0 >= sx1 or sy0 >= sy1:
        return
    part = src.crop((sx0, sy0, sx1, sy1))
    dst.alpha_composite(part, dest=(x + sx0, y + sy0))


def _layer(color: RGB, alpha: np.ndarray, opacity: float = 1.0) -> Image.Image:
    a = alpha if opacity >= 1 else (alpha.astype(np.float32) * opacity).astype(np.uint8)
    img = Image.new("RGBA", (alpha.shape[1], alpha.shape[0]), (*color, 0))
    img.putalpha(Image.fromarray(a, "L"))
    return img


def _effects(
    masks: dict[str, np.ndarray], opts: RenderOptions, color: RGB | None = None
) -> Image.Image:
    """Colour the masks and stack glow, shadow, outline and fills."""
    h, w = next(iter(masks.values())).shape
    out = Image.new("RGBA", (w, h), (0, 0, 0, 0))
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
        out.alpha_composite(_layer(color or getattr(opts, attr), mask, opacity))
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


# ---- Word highlight (opt-in) ---------------------------------------------

_HL_CACHE: dict = {}


# Words not being recited are shown at this opacity while one is lit.
HIGHLIGHT_DIM = 0.45


def _arabic_placed(span, opts: RenderOptions, lines):
    return next(
        (q for q in _place_elements(span, opts, lines) if q.key == "arabic"), None
    )


def _boxes_of(p, span, opts: RenderOptions) -> list[tuple[int, int, int, int] | None]:
    boxes: list[tuple[int, int, int, int] | None] = [None] * len(display_words(span))
    if p is None:
        return boxes
    pad = _effect_pad(opts)
    for line, x, base in p.line_xs():
        for run in line.runs:
            k = p.block.word_index.get(id(run))
            if k is not None and k < len(boxes):
                half = line.gap / 2
                # within the word's own line: nothing above or below is touched
                top = base - line.baseline
                y0 = max(top, base + line.ink_top - pad)
                y1 = min(top + line.height, base + line.ink_bottom + pad)
                boxes[k] = (
                    max(0, int(x - half)),
                    max(0, int(y0)),
                    min(opts.width, int(x + run.width + half + 0.5)),
                    min(opts.height, int(y1 + 0.5)),
                )
            x += run.width + line.gap
    return boxes


def word_boxes(
    span: AyahSpan, opts: RenderOptions, translation: str | Sequence[str] = ""
) -> list[tuple[int, int, int, int] | None]:
    """Each display word's box on the canvas (layout only, nothing drawn)."""
    lines = _translation_lines(translation) if opts.show_translation else ()
    return _boxes_of(_arabic_placed(span, opts, lines), span, opts)


def render_highlight_layer(
    span: AyahSpan, opts: RenderOptions, translation: str | Sequence[str] = ""
) -> tuple[Image.Image, list[tuple[int, int, int, int] | None]]:
    """The Arabic drawn in the highlight colour, and each display word's box.

    A frame lights word *k* by showing the ayah with its Arabic dimmed and
    this layer inside ``boxes[k]`` (see :func:`highlight_word`), so an ayah is
    drawn twice, not once per word.  Boxes reach halfway to the neighbours.
    """
    lines = _translation_lines(translation) if opts.show_translation else ()
    key = (span.surah, span.ayah, span.text, lines, astuple(opts))
    hit = _HL_CACHE.get(key)
    if hit is not None:
        return hit
    out = Image.new("RGBA", (opts.width, opts.height), (0, 0, 0, 0))
    p = _arabic_placed(span, opts, lines)
    boxes = _boxes_of(p, span, opts)
    if p is not None:
        hl = replace(
            opts,
            glow=max(opts.glow, max(4, p.size // 12)),
            glow_color=opts.highlight_color,
        )
        img, x0, y0 = _draw_element(replace(p, color=opts.highlight_color), hl)
        _paste(out, img, x0, y0)
    if len(_HL_CACHE) >= _LAYER_CACHE_MAX:
        _HL_CACHE.pop(next(iter(_HL_CACHE)))
    _HL_CACHE[key] = (out, boxes)
    return out, boxes


def display_word_starts(span: AyahSpan, n_display: int) -> list[int | None]:
    """When each display word starts (see :func:`word_at`); None if unknown."""
    words = span.words or []
    out: list[int | None] = [None] * n_display
    for k, (s, _e) in enumerate(words):
        d = (
            k
            if len(words) == n_display
            else min(n_display - 1, int(k * n_display / len(words)))
        )
        if out[d] is None:
            out[d] = s
    return out


def highlight_word(
    layer: Image.Image,
    hl: Image.Image,
    box: tuple[int, int, int, int] | None,
    boxes: list | None = None,
) -> Image.Image:
    """``layer`` with the Arabic (inside ``boxes``) dimmed and ``box`` lit."""
    out = layer.copy()
    for b in boxes or ():
        if b and b != box and b[2] > b[0] and b[3] > b[1]:
            region = out.crop(b)
            a = region.getchannel("A").point(lambda v: int(v * HIGHLIGHT_DIM))
            region.putalpha(a)
            out.paste(region, b[:2])
    if box and box[2] > box[0] and box[3] > box[1]:
        region = out.crop(box)
        region.alpha_composite(hl.crop(box))
        out.paste(region, box[:2])
    return out


def word_at(span: AyahSpan, n_display: int, t_ms: int) -> int | None:
    """Index of the display word being recited at ``t_ms`` (None before the first).

    Timings are per canonical word; when the displayed (Uthmani) text splits
    words differently, positions are mapped proportionally.
    """
    words = span.words
    if not words or n_display <= 0:
        return None
    k = None
    for i, (s, _e) in enumerate(words):
        if s <= t_ms:
            k = i
        else:
            break
    if k is None:
        return None
    if len(words) == n_display:
        return k
    return min(n_display - 1, int(k * n_display / len(words)))


def frame_bytes(img: Image.Image) -> bytes:
    """Raw RGBA bytes for piping into ffmpeg (``-pix_fmt rgba``)."""
    if img.mode != "RGBA":
        img = img.convert("RGBA")
    return img.tobytes()
