"""
Arabic text with diacritics for Pillow's basic text layout.

Pillow can only position combining marks (fatha, kasra, shadda, the
Uthmani small marks, ...) correctly when it is built with libraqm.  The
Windows wheels ship without FriBiDi, so ``features.check("raqm")`` is
False and marks drawn via ``draw.text`` land on the neighbouring letter.

This module does the minimal shaping needed for Quran text itself:

1. ``arabic_reshaper`` picks the joined (initial/medial/final) letter forms
   while *keeping* the harakat in the string.
2. The word is split into clusters (base letter + its marks) and laid out
   right-to-left.
3. Base letters are drawn at their advances; each mark is centred over
   (or under) the ink box of its own base letter, stacking when a letter
   carries several marks (e.g. shadda + fatha).

Text containing digits (the ayah-end marker) falls back to the plain
reshape + bidi path, which handles numbers correctly.
"""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass
from functools import lru_cache

import arabic_reshaper
from bidi import get_display
from PIL import ImageFont

_RESHAPER = arabic_reshaper.ArabicReshaper(
    configuration={
        "delete_harakat": False,
        "support_ligatures": True,
    }
)

# Marks that sit below the letter; every other combining mark goes above.
_BELOW = {
    "ٍ",  # kasratan
    "ِ",  # kasra
    "ٕ",  # hamza below
    "ٖ",  # subscript alef
    "ٟ",  # wavy hamza below
    "ۣ",  # small low seen
    "۪",  # empty centre low stop
    "ۭ",  # small low meem
}

_MARK_GAP_RATIO = 0.04  # gap between letter and mark, x font size
_STACK_GAP_RATIO = 0.02


@lru_cache(maxsize=4096)
def _ink_cached(ch: str, font_key) -> tuple[int, int, int, int]:
    """True ink box of a glyph drawn at origin (0, 0) with anchor 'la'.

    ``font.getbbox`` is unreliable for zero-advance mark glyphs (it spans
    down to the baseline), so rasterize once and measure.
    """
    import numpy as np
    from PIL import Image, ImageDraw

    font = _FONTS[font_key]
    size = int(getattr(font, "size", 64))
    pad = size * 2
    img = Image.new("L", (size * 4, size * 4), 0)
    ImageDraw.Draw(img).text((pad, pad), ch, font=font, fill=255)
    ys, xs = np.nonzero(np.asarray(img))
    if xs.size == 0:
        return (0, 0, 0, 0)
    return (
        int(xs.min()) - pad,
        int(ys.min()) - pad,
        int(xs.max()) + 1 - pad,
        int(ys.max()) + 1 - pad,
    )


def _ink(font, ch):
    key = _font_key(font)
    _FONTS.setdefault(key, font)
    return _ink_cached(ch, key)


def _is_mark(ch: str) -> bool:
    return unicodedata.category(ch) == "Mn"


def _is_arabic(text: str) -> bool:
    return any("؀" <= ch <= "ۿ" or "ݐ" <= ch <= "ݿ" or "ﭐ" <= ch <= "﻿" for ch in text)


@dataclass(frozen=True)
class Shaped:
    """Pre-computed glyph placements relative to the text origin."""

    pieces: tuple[tuple[float, float, str], ...]  # (dx, dy, glyph string)
    width: int
    height: int
    top: int  # ink top relative to origin (can be negative)


def _font_key(font: ImageFont.FreeTypeFont):
    return (getattr(font, "path", None), getattr(font, "size", None))


_FONTS: dict = {}


@lru_cache(maxsize=20000)
def _shape_cached(text: str, font_key) -> Shaped:
    font = _FONTS[font_key]
    return _shape(text, font)


def shape(text: str, font: ImageFont.FreeTypeFont) -> Shaped:
    key = _font_key(font)
    _FONTS.setdefault(key, font)
    return _shape_cached(text, key)


def _shape(text: str, font: ImageFont.FreeTypeFont) -> Shaped:
    if not text:
        return Shaped((), 0, 0, 0)

    has_digits = any(unicodedata.category(c) == "Nd" for c in text)
    if not _is_arabic(text) or has_digits or not any(_is_mark(c) for c in text):
        return _shape_plain(text, font)

    layout = _Layout(font)
    for base, marks in reversed(_clusters(_RESHAPER.reshape(text))):  # RTL
        if base is None:
            layout.pause_marks(marks)
        else:
            layout.letter(base, marks)
    return layout.result()


def _shape_plain(text: str, font) -> Shaped:
    """No marks to place (or digits present): reshape + bidi is enough."""
    disp = get_display(arabic_reshaper.reshape(text)) if _is_arabic(text) else text
    _, top, _, bottom = font.getbbox(disp)
    return Shaped(((0.0, 0.0, disp),), int(font.getlength(disp)), bottom - top, top)


def _clusters(reshaped: str) -> list[list]:
    """Logical clusters ``[base, [marks...]]``; ``base`` None = lone mark."""
    clusters: list[list] = []
    for ch in reshaped:
        if not _is_mark(ch):
            clusters.append([ch, []])
        elif clusters and clusters[-1][0] not in (" ", None):
            clusters[-1][1].append(ch)
        else:
            clusters.append([None, [ch]])  # standalone pause sign
    return clusters


class _Layout:
    """Accumulates glyph placements left-to-right (visual order)."""

    def __init__(self, font):
        self.font = font
        size = getattr(font, "size", 46)
        self.size = size
        self.gap = size * _MARK_GAP_RATIO
        self.stack_gap = size * _STACK_GAP_RATIO
        self.pieces: list[tuple[float, float, str]] = []
        self.x = 0.0
        self.top, self.bottom = 0, 0

    def pause_marks(self, marks):
        """Waqf sign between words: a little above the letter body."""
        target_bottom = _ink(self.font, "ـ")[1] - self.size * 0.12
        for m in marks:
            left, top, right, bottom = _ink(self.font, m)
            if right <= left:
                continue
            dy = target_bottom - bottom
            self.pieces.append((self.x - left + 2, dy, m))
            self.top = min(self.top, int(top + dy))
            self.x += (right - left) + 4

    def letter(self, base, marks):
        font = self.font
        adv = font.getlength(base)
        self.pieces.append((self.x, 0.0, base))
        left, top, right, bottom = _ink(font, base)
        if base == " " or right <= left:
            left, right = 0, adv
            top, bottom = _ink(font, "ـ")[1], _ink(font, "ـ")[3]
        cx = self.x + (left + right) / 2.0
        self.top = min(self.top, top)
        self.bottom = max(self.bottom, bottom)
        above_y = top - self.gap  # next above-mark's bottom goes here
        below_y = bottom + self.gap  # next below-mark's top goes here
        for m in marks:
            ml, mt, mr, mb = _ink(font, m)
            if mr <= ml:
                continue
            mx = cx - (ml + mr) / 2.0
            if m in _BELOW:
                my = below_y - mt
                below_y = my + mb + self.stack_gap
                self.bottom = max(self.bottom, int(my + mb))
            else:
                my = above_y - mb
                above_y = my + mt - self.stack_gap
                self.top = min(self.top, int(my + mt))
            self.pieces.append((mx, my, m))
        self.x += adv

    def result(self) -> Shaped:
        return Shaped(
            tuple(self.pieces),
            int(round(self.x)),
            int(self.bottom - self.top),
            int(self.top),
        )


def draw_arabic(draw, xy, text: str, font: ImageFont.FreeTypeFont, fill) -> None:
    """Draw (logical-order) *text* with its top-left origin at *xy*."""
    x0, y0 = xy
    for dx, dy, glyph in shape(text, font).pieces:
        draw.text((x0 + dx, y0 + dy), glyph, fill=fill, font=font)


def text_size(text: str, font: ImageFont.FreeTypeFont) -> tuple[int, int]:
    s = shape(text, font)
    return s.width, s.height


# ---- Uthmani display text ----------------------------------------------

_BASMALA = ["بسم", "الله", "الرحمن", "الرحيم"]


@lru_cache(maxsize=1)
def _uthmani_index() -> dict | None:
    """The cached alquran.cloud Uthmani edition, if present on disk.

    Never touches the network: rendering must stay offline and fast.  When
    the cache is absent the caller falls back to the plain corpus text.
    """
    from qvp.quran.cache import load_cache

    return load_cache("quran-index")


def uthmani_words(surah: int, ayah: int) -> list[str] | None:
    """Display words of an ayah in Uthmani script with full diacritics.

    The API text prefixes the Basmala to ayah 1 of every surah but 1 and 9
    (it is not part of the ayah) -- stripped here.  Pause marks (``ۚ`` ...)
    are glued to the preceding word; ``۞`` to the following one.
    Returns ``None`` when the Uthmani cache is unavailable.
    """
    from qvp.quran.text_utils import normalize_arabic

    index = _uthmani_index()
    if not index:
        return None
    text = index.get(str(surah), {}).get("ayahs", {}).get(str(ayah))
    if not text:
        return None
    words: list[str] = []
    prefix = ""
    for tok in text.replace("﻿", "").split():
        if not normalize_arabic(tok):  # pause mark / decoration only
            if tok == "۞":
                prefix = tok + " "
            elif words:
                words[-1] += " " + tok
            continue
        words.append(prefix + tok)
        prefix = ""
    if ayah == 1 and surah not in (1, 9) and len(words) > 4:
        head = [normalize_arabic(w) for w in words[:4]]
        if [h.replace("ا", "") for h in head] == [b.replace("ا", "") for b in _BASMALA]:
            words = words[4:]
    return words
