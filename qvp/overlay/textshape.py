"""
Text shaping (HarfBuzz) + rasterization (FreeType) into alpha masks.

Pillow on Windows ships without libraqm, so its own text drawing cannot
shape Arabic: it only works with fonts that carry the legacy "presentation
form" glyphs, and it misplaces marks.  HarfBuzz shapes any OpenType font
correctly -- joining, ligatures, mark-to-base anchors (each haraka on its
letter), Uthmani pause marks, the end-of-ayah medallion, and complex scripts
(Urdu Nastaliq, Bengali, Devanagari...) for translations.  FreeType renders
the shaped glyph ids.

Everything here produces *masks* (8-bit coverage).  The renderer colours
them, so outline / shadow / glow are mask operations and every font and
script gets them for free.

Coordinates: a shaped word has its pen origin at x=0 on the baseline;
``y`` grows downwards in masks, so a glyph's top is ``-bitmap_top``.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np


@dataclass(frozen=True)
class FontMetrics:
    ascent: float  # pixels above the baseline
    descent: float  # pixels below the baseline (positive)


class _SizedFont:
    """A font file at one pixel size: HarfBuzz for shaping, FreeType to draw."""

    def __init__(self, path: str, size: int):
        import freetype
        import uharfbuzz as hb

        self.path, self.size = path, size
        face = _hb_face(path)
        self.hb = hb.Font(face)
        self.hb.scale = (size * 64, size * 64)  # positions come back in 26.6
        self.ft = freetype.Face(path)
        self.ft.set_char_size(size * 64)
        m = self.ft.size
        self.metrics = FontMetrics(m.ascender / 64.0, -m.descender / 64.0)
        self._glyphs: dict[int, tuple[np.ndarray, int, int]] = {}

    def glyph(self, gid: int) -> tuple[np.ndarray, int, int]:
        """``(coverage, left, top)`` of glyph *gid* (cached)."""
        hit = self._glyphs.get(gid)
        if hit is None:
            import freetype

            self.ft.load_glyph(
                gid, freetype.FT_LOAD_RENDER | freetype.FT_LOAD_NO_HINTING
            )
            g = self.ft.glyph
            bm = g.bitmap
            if bm.width and bm.rows:
                arr = np.array(bm.buffer, dtype=np.uint8).reshape(bm.rows, bm.pitch)
                arr = arr[:, : bm.width]
            else:
                arr = np.zeros((0, 0), dtype=np.uint8)
            hit = (arr, g.bitmap_left, g.bitmap_top)
            self._glyphs[gid] = hit
        return hit


@lru_cache(maxsize=32)
def _hb_face(path: str):
    import uharfbuzz as hb

    with open(path, "rb") as f:
        return hb.Face(f.read())


@lru_cache(maxsize=64)
def sized_font(path: str, size: int) -> _SizedFont:
    return _SizedFont(path, int(size))


def metrics(path: str, size: int) -> FontMetrics:
    return sized_font(path, size).metrics


@dataclass(frozen=True)
class Shaped:
    """One shaped run: glyph ids with pen positions (pixels, y up)."""

    glyphs: tuple[tuple[int, float, float], ...]
    width: float
    font_path: str
    size: int


@lru_cache(maxsize=50000)
def shape(text: str, path: str, size: int, direction: str | None = None) -> Shaped:
    """Shape *text* as a single run (no bidi; callers split mixed runs).

    *direction* (``"ltr"`` / ``"rtl"``) overrides HarfBuzz's guess -- used
    to keep digit runs left-to-right inside RTL lines.  Glyphs come back in
    visual (left-to-right) order.
    """
    import uharfbuzz as hb

    f = sized_font(path, size)
    buf = hb.Buffer()
    buf.add_str(text)
    buf.guess_segment_properties()
    if direction:
        buf.direction = direction
    hb.shape(f.hb, buf, {"kern": True, "liga": True})
    x = 0
    out = []
    for info, pos in zip(buf.glyph_infos, buf.glyph_positions, strict=True):
        out.append((info.codepoint, (x + pos.x_offset) / 64.0, pos.y_offset / 64.0))
        x += pos.x_advance
    return Shaped(tuple(out), x / 64.0, path, int(size))


def ink_box(sh: Shaped) -> tuple[int, int, int, int]:
    """``(left, top, right, bottom)`` of the run's ink, origin on the baseline."""
    f = sized_font(sh.font_path, sh.size)
    left = top = 10**9
    right = bottom = -(10**9)
    for gid, x, y in sh.glyphs:
        arr, gl, gt = f.glyph(gid)
        if not arr.size:
            continue
        x0 = int(round(x)) + gl
        y0 = -int(round(y)) - gt
        left, top = min(left, x0), min(top, y0)
        right = max(right, x0 + arr.shape[1])
        bottom = max(bottom, y0 + arr.shape[0])
    if left > right:
        return (0, 0, 0, 0)
    return (left, top, right, bottom)


def blit(mask: np.ndarray, sh: Shaped, x: float, baseline: float) -> None:
    """Draw *sh* into *mask* (uint8, in place) with its origin at (x, baseline)."""
    f = sized_font(sh.font_path, sh.size)
    h, w = mask.shape
    for gid, gx, gy in sh.glyphs:
        arr, gl, gt = f.glyph(gid)
        if not arr.size:
            continue
        x0 = int(round(x + gx)) + gl
        y0 = int(round(baseline - gy)) - gt
        x1, y1 = x0 + arr.shape[1], y0 + arr.shape[0]
        cx0, cy0, cx1, cy1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
        if cx0 >= cx1 or cy0 >= cy1:
            continue
        src = arr[cy0 - y0 : cy1 - y0, cx0 - x0 : cx1 - x0]
        dst = mask[cy0:cy1, cx0:cx1]
        np.maximum(dst, src, out=dst)


def has_glyphs(text: str, path: str) -> bool:
    """True when the font maps every non-space character of *text*."""
    f = sized_font(path, 16)
    return all(f.ft.get_char_index(ord(c)) for c in text if not c.isspace())
