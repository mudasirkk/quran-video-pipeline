"""Transparent ayah-overlay rebuild.

A clean, recitation-only pipeline that turns a prayer recording into a
true-alpha overlay containing *only* the recited portions:

    transcribe → align to Quran corpus → keep recitation runs →
    render RGBA frames → encode alpha video (montage)

This package is the whole pipeline.  It reuses two supporting layers:
``qvp.transcribe`` (full-audio Whisper) and ``qvp.quran`` (corpus text +
normalization).

See ``docs/prayer-overlay-redesign-plan.html`` for the full design.
"""

from qvp.overlay.spans import AyahSpan, RecitationRun, Word

__all__ = ["AyahSpan", "RecitationRun", "Word"]
