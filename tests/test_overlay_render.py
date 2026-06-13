"""Tests for the alpha renderer, encoder command builder, and montage.

These avoid invoking ffmpeg/Whisper so they run anywhere; they cover the
pure logic (transparency, command construction, run merging, EDL).
"""

import json

import pytest

from qvp.overlay.encode import build_ffmpeg_cmd
from qvp.overlay.montage import assign_rakats, merge_spans_into_runs
from qvp.overlay.render import (
    RenderOptions,
    _fit_arabic,
    _line_width,
    _load_font,
    render_ayah_frame,
)
from qvp.overlay.spans import AyahSpan, build_edl


def _span(surah, ayah, a, b, text="نص"):
    return AyahSpan(
        surah, ayah, a, b, confidence=0.9, word_count=2, matched_words=2, text=text
    )


def _max_alpha(img, xs, ys):
    return max(img.getpixel((x, y))[3] for x in xs for y in ys)


def test_frame_is_transparent_rgba():
    span = _span(1, 1, 0, 2000, "بسم الله الرحمن الرحيم")
    opts = RenderOptions(width=640, height=360)
    img = render_ayah_frame(span, 1000, opts, translation="In the name of God")
    assert img.mode == "RGBA"
    assert img.size == (640, 360)
    # Corners are fully transparent (no background).
    assert img.getpixel((0, 0))[3] == 0
    assert img.getpixel((639, 359))[3] == 0
    # Something was drawn somewhere (alpha > 0 in the central band).
    assert _max_alpha(img, range(0, 640, 8), range(100, 260, 4)) > 0
    # Translation line is actually rendered (regression guard: fractional
    # alpha must not floor to 0).  Detect it by its distinct color.
    tr_pixels = [
        img.getpixel((x, y))
        for x in range(0, 640, 2)
        for y in range(180, 360, 2)
        if img.getpixel((x, y))[:3] == opts.translation_color
    ]
    assert tr_pixels and max(p[3] for p in tr_pixels) > 0


def test_frame_transparent_outside_ayah_window():
    span = _span(1, 1, 1000, 2000)
    opts = RenderOptions(width=320, height=180)
    # Before the ayah starts → fully transparent frame.
    img = render_ayah_frame(span, 0, opts)
    assert all(img.getpixel((x, 90))[3] == 0 for x in range(0, 320, 16))


# ---- Wrapping + auto-fit ------------------------------------------------


def test_long_ayah_wraps_to_multiple_lines():
    # ~20 words at 72px cannot fit one 1120px line → must wrap, in logical
    # order (first words on the top line), every line within the safe width.
    text = "بسم الله الرحمن الرحيم " * 5
    max_w = 1280 - 2 * 80
    size, lines = _fit_arabic(text.strip(), None, 72, max_w, 4, 24)
    assert len(lines) > 1
    assert lines[0].startswith("بسم")  # logical order preserved
    font = _load_font(None, size)
    assert all(_line_width(ln, font) <= max_w for ln in lines)


def test_long_ayah_frame_respects_margins():
    span = _span(2, 282, 0, 10000, ("بسم الله الرحمن الرحيم " * 12).strip())
    opts = RenderOptions(width=1280, height=720)
    img = render_ayah_frame(span, 5000, opts, translation="A long translation " * 6)
    # Nothing rendered in the extreme left/right margins (text used to be
    # cropped on both sides when one centered line overflowed the canvas).
    assert _max_alpha(img, range(0, 60, 4), range(0, 720, 8)) == 0
    assert _max_alpha(img, range(1220, 1280, 4), range(0, 720, 8)) == 0
    # The wrapped block is actually drawn.
    assert _max_alpha(img, range(0, 1280, 8), range(200, 520, 4)) > 0


def test_auto_shrink_when_one_word_is_too_wide():
    # A single unbreakable word wider than the canvas: wrapping can't help,
    # so the font must step down until the word fits.
    word = "بسم" * 15
    max_w = 640 - 2 * 80
    size, lines = _fit_arabic(word, None, 72, max_w, 4, 24)
    assert size < 72
    assert len(lines) == 1
    assert _line_width(lines[0], _load_font(None, size)) <= max_w


def test_auto_shrink_caps_line_count():
    # A very long ayah must end up within the line cap (or bottom out at the
    # minimum size while every line still fits the safe width).
    text = "بسم الله الرحمن الرحيم " * 32
    max_w = 1920 - 2 * 80
    size, lines = _fit_arabic(text.strip(), None, 72, max_w, 4, 24)
    assert size < 72
    assert len(lines) <= 4 or size == 24
    font = _load_font(None, size)
    assert all(_line_width(ln, font) <= max_w for ln in lines)


def test_build_ffmpeg_cmd_mov():
    cmd = build_ffmpeg_cmd("overlay.mov", 1920, 1080, 30, "audio.m4a")
    assert "prores_ks" in cmd and "yuva444p10le" in cmd
    assert "-pix_fmt" in cmd and "rgba" in cmd  # stdin format
    assert cmd[-1] == "overlay.mov"
    assert "audio.m4a" in cmd


def test_build_ffmpeg_cmd_webm_no_audio():
    cmd = build_ffmpeg_cmd("overlay.webm", 1280, 720, 24)
    assert "libvpx-vp9" in cmd and "yuva420p" in cmd
    assert "-c:a" not in cmd  # no audio input


def test_build_ffmpeg_cmd_rejects_bad_container():
    with pytest.raises(ValueError):
        build_ffmpeg_cmd("overlay.mp4", 1920, 1080, 30)


def test_merge_runs_and_gaps():
    spans = [
        _span(1, 1, 0, 1000),
        _span(1, 2, 1200, 2000),  # 200ms gap → same run
        _span(112, 1, 60000, 61000),  # huge gap → new run
    ]
    runs = merge_spans_into_runs(spans, max_gap_ms=400)
    assert len(runs) == 2
    assert len(runs[0].spans) == 2
    assert runs[0].ayah_range == "1:1-1:2"
    assert runs[1].ayah_range == "112:1"


def test_assign_rakats_on_fatiha():
    runs = merge_spans_into_runs(
        [
            _span(1, 1, 0, 1000),
            _span(1, 2, 1100, 2000),
        ],
        max_gap_ms=400,
    ) + merge_spans_into_runs(
        [
            _span(1, 1, 60000, 61000),
            _span(2, 255, 61100, 62000),
        ],
        max_gap_ms=400,
    )
    assign_rakats(runs)
    assert runs[0].rakat == 1
    assert runs[-1].rakat == 2  # second Fatiha → rakat 2


def test_edl_shape():
    runs = merge_spans_into_runs([_span(1, 1, 1000, 3000)], max_gap_ms=400)
    assign_rakats(runs)
    edl = build_edl("prayer.m4a", runs)
    assert edl["source"] == "prayer.m4a"
    assert edl["runs"][0]["i"] == "00:00:01.000"
    assert edl["runs"][0]["o"] == "00:00:03.000"
    assert edl["total_recitation"] == "00:00:02.000"
    # round-trips through JSON
    assert json.loads(json.dumps(edl))["runs"][0]["ayahs"] == "1:1"


# ---- Corpus display text -------------------------------------------------


def test_corpus_verse_text_has_tashkeel_but_tokens_unchanged():
    """verse_text carries diacritics for rendering; alignment tokens don't.

    Sanity check that switching display text to the tashkeel form did not
    change per-ayah token counts (alignment indices depend on them): the
    normalized split of the tashkeel text must equal the undiacritized text.
    """
    pq = pytest.importorskip("pyquran")
    from qvp.overlay.corpus import load_corpus
    from qvp.quran.text_utils import _TASHKEEL_RE, normalize_arabic

    corpus = load_corpus()
    # Display text is diacritized.
    assert _TASHKEEL_RE.search(corpus.verse_text[(1, 1)])
    assert _TASHKEEL_RE.search(corpus.verse_text[(2, 282)])
    # Tokens stay normalized (tashkeel-free).
    assert not any(_TASHKEEL_RE.search(t.norm) for t in corpus.tokens[:100])
    # Per-ayah token counts are identical to the undiacritized build.
    for surah, ayah in [(1, 1), (1, 7), (2, 282), (112, 1), (114, 6)]:
        plain = pq.quran.get_sura(surah)[ayah - 1]
        n_plain = len(normalize_arabic(plain).split())
        n_tokens = sum(1 for t in corpus.tokens if t.surah == surah and t.ayah == ayah)
        assert n_tokens == n_plain, f"{surah}:{ayah}"
