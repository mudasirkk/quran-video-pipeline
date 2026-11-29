"""
Uthmani display text for the renderer.

The ayah text comes from the cached alquran.cloud ``quran-uthmani`` edition
(full diacritics and pause marks); shaping and drawing happen in
:mod:`qvp.overlay.textshape` (HarfBuzz + FreeType).
"""

from __future__ import annotations

from functools import lru_cache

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
                # Glued (no space) so the shaper stacks it over the word's
                # last letter, as printed mushafs place waqf signs.
                words[-1] += tok
            continue
        words.append(prefix + tok)
        prefix = ""
    if ayah == 1 and surah not in (1, 9) and len(words) > 4:
        head = [normalize_arabic(w) for w in words[:4]]
        if [h.replace("ا", "") for h in head] == [b.replace("ا", "") for b in _BASMALA]:
            words = words[4:]
    return words
