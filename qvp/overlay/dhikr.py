"""Dhikr lexicon — labels the non-recitation speech in a prayer.

Anything that fails to align to contiguous Quran is dropped from the
montage automatically (that *is* the skip-non-recitation behaviour).  This
module only adds a *label* so the review UI can say **why** a stretch was
dropped — takbeer vs. ruku tasbeeh vs. tashahhud vs. plain silence — rather
than leaving the user guessing.

The lexicon is data, not logic: extend ``DHIKR_PHRASES`` to cover madhhab /
reciter variations without touching the matcher.
"""

from __future__ import annotations

from qvp.quran.text_utils import normalize_arabic

# label -> representative phrases (will be normalized at import time)
DHIKR_PHRASES: dict[str, list[str]] = {
    "takbeer": ["الله أكبر", "الله اكبر"],
    "ruku": ["سبحان ربي العظيم", "سبحان ربي العظيم وبحمده"],
    "rising": ["سمع الله لمن حمده", "ربنا ولك الحمد", "ربنا لك الحمد"],
    "sujood": ["سبحان ربي الأعلى", "سبحان ربي الاعلى وبحمده"],
    "tashahhud": [
        "التحيات لله",
        "اشهد ان لا اله الا الله",
        "اشهد ان محمدا رسول الله",
        "اللهم صل على محمد",
    ],
    "salam": ["السلام عليكم ورحمة الله", "السلام عليكم"],
    "istiadha": ["اعوذ بالله من الشيطان الرجيم"],
    "ameen": ["امين", "آمين"],
}

# Pre-normalize once: label -> list of normalized phrases.
_NORM_DHIKR: dict[str, list[str]] = {
    label: [normalize_arabic(p) for p in phrases]
    for label, phrases in DHIKR_PHRASES.items()
}


def classify_dhikr(text: str) -> str | None:
    """Return the dhikr label for ``text`` if it matches the lexicon, else None.

    Matching is substring-on-normalized-text so partial ASR captures
    ("الله اكبر الله") still classify.  Order is by phrase specificity
    (longest normalized phrase first) so e.g. the full tashahhud wins over a
    bare takbeer fragment embedded in it.

    Args:
        text: raw or partially-transcribed Arabic.

    Returns:
        A label from :data:`DHIKR_PHRASES` keys, or ``None``.
    """
    norm = normalize_arabic(text)
    if not norm:
        return None

    best_label: str | None = None
    best_len = 0
    for label, phrases in _NORM_DHIKR.items():
        for p in phrases:
            if p and p in norm and len(p) > best_len:
                best_label, best_len = label, len(p)
    return best_label


def is_dhikr(text: str) -> bool:
    """True if ``text`` matches any dhikr phrase."""
    return classify_dhikr(text) is not None
