"""Transparent ayah-overlay rebuild.

A clean, recitation-only pipeline that turns a prayer recording into a
true-alpha overlay containing *only* the recited portions:

    transcribe → align to Quran corpus → keep recitation runs →
    render RGBA frames → encode alpha video (montage)

New code lives here, isolated from the legacy ``qvp.transcribe`` /
``qvp.visuals`` pipeline so both can coexist during the rebuild.

See ``docs/prayer-overlay-redesign-plan.html`` for the full design.
"""

from qvp.overlay.spans import AyahSpan, RecitationRun, Word

__all__ = ["AyahSpan", "RecitationRun", "Word"]
