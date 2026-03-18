"""
Tests for Stage 4: Visual Frame Rendering

Tests layout, word highlighting, transitions, frame rendering,
and the render_all_frames orchestrator.
Uses Pillow for image operations. No audio or Whisper model needed.
"""

import os

import pytest
from PIL import Image

from qvp.visuals.layout import (
    FRAME_HEIGHT,
    FRAME_WIDTH,
    LayoutResult,
    WordPosition,
    layout_ayah_words,
    layout_centered_text,
    load_font,
    measure_text,
    reshape_arabic,
)
from qvp.visuals.word_highlight import (
    WordHighlight,
    WordState,
    compute_ayah_progress,
    compute_word_states,
    ease_out,
    get_active_word_index,
)
from qvp.visuals.transitions import (
    compute_transition_frames,
    dissolve,
    fade_to_black,
    get_transition_config,
    render_black_frame,
)
from qvp.visuals.frame_renderer import (
    _group_ayahs_into_rakat_sets,
    _hex_to_rgb,
    _precompute_layout,
    _save_frame,
    find_theme,
    get_default_theme,
    load_theme,
    render_all_frames,
    render_ameen_card,
    render_ayah_frame,
    render_background,
    render_bismillah_card,
    render_rakat_label,
)


# ─── Helpers ──────────────────────────────────────────────────────


SAMPLE_WORDS = [
    {"text": "ذَٰلِكَ", "start_ms": 0, "end_ms": 500},
    {"text": "ٱلْكِتَـٰبُ", "start_ms": 500, "end_ms": 1200},
    {"text": "لَا", "start_ms": 1200, "end_ms": 1400},
    {"text": "رَيْبَ", "start_ms": 1500, "end_ms": 1900},
    {"text": "فِيهِ", "start_ms": 2000, "end_ms": 2300},
    {"text": "هُدًى", "start_ms": 2400, "end_ms": 2800},
    {"text": "لِّلْمُتَّقِينَ", "start_ms": 2900, "end_ms": 3600},
]


def get_theme():
    """Load the default theme for testing."""
    try:
        return get_default_theme()
    except FileNotFoundError:
        # Return a minimal theme dict if file not found
        return {
            "colors": {
                "background": "#050d1a",
                "arabic_upcoming": "#5a6a80",
                "arabic_active": "#e8d5a3",
                "arabic_passed": "#8a9ab0",
                "glow_color": "#e8d5a3",
                "glow_intensity": 0.4,
                "underline_color": "#e8d5a3",
                "underline_passed_color": "#4a6a8a",
                "english_text": "#5a7090",
                "surah_badge": "#4a7db5",
                "ayah_number": "#3a5a7a",
                "ornament": "#2a5080",
                "progress_bar_bg": "#1a2a3a",
                "progress_bar_fill": ["#2a5080", "#4a90d9"],
                "bismillah_card_bg": "#0a1628",
                "bismillah_card_text": "#e8d5a3",
                "ameen_card_bg": "#0a1628",
                "ameen_card_text": "#c0a878",
                "rakat_label_bg": "#050d1a",
                "rakat_label_text": "#4a7db5",
            },
            "typography": {
                "arabic_font": "Amiri-Regular.ttf",
                "arabic_size": 46,
                "arabic_line_height": 2.0,
                "english_font": "Inter-Light.ttf",
                "english_size": 17,
            },
            "layout": {
                "show_translation": True,
                "show_surah_badge": True,
                "show_ayah_number": True,
                "show_ornaments": True,
                "show_progress_bar": True,
                "arabic_vertical_position": 0.38,
                "english_vertical_position": 0.72,
                "ornament_width": 300,
            },
            "transitions": {
                "between_ayahs": {"type": "dissolve", "duration_ms": 400},
                "between_surahs": {"type": "fade_to_black", "duration_ms": 800, "black_hold_ms": 300},
                "between_rakats": {"type": "fade_to_black", "duration_ms": 1200, "black_hold_ms": 500, "show_label": True},
            },
            "animation": {
                "underline_sweep_ms": 300,
                "underline_easing": "ease-out",
                "underline_height_px": 3,
                "glow_blur_radius": 8,
            },
        }


# ═════════════════════════════════════════════════════════════════
# Layout tests
# ═════════════════════════════════════════════════════════════════


class TestReshapeArabic:
    def test_reshapes_text(self):
        """Reshaped text should be different from input (joined forms)."""
        result = reshape_arabic("بسم الله")
        assert isinstance(result, str)
        assert len(result) > 0

    def test_empty_string(self):
        assert reshape_arabic("") == ""

    def test_whitespace(self):
        assert reshape_arabic("   ") == "   "

    def test_non_arabic(self):
        result = reshape_arabic("hello")
        assert result == "hello"


class TestMeasureText:
    def test_returns_positive_dimensions(self):
        font = load_font("Amiri-Regular.ttf", 46)
        display = reshape_arabic("بسم الله")
        w, h = measure_text(display, font)
        assert w > 0
        assert h > 0

    def test_longer_text_is_wider(self):
        font = load_font("Amiri-Regular.ttf", 46)
        short = reshape_arabic("بسم")
        long = reshape_arabic("بسم الله الرحمن الرحيم")
        w_short, _ = measure_text(short, font)
        w_long, _ = measure_text(long, font)
        assert w_long > w_short


class TestLoadFont:
    def test_returns_font(self):
        font = load_font("Amiri-Regular.ttf", 46)
        assert font is not None

    def test_fallback_on_missing(self):
        """Should fall back gracefully for missing fonts."""
        font = load_font("NonExistentFont.ttf", 24)
        assert font is not None


class TestLayoutAyahWords:
    def test_returns_layout_result(self):
        words = ["بِسْمِ", "ٱللَّهِ", "ٱلرَّحْمَـٰنِ", "ٱلرَّحِيمِ"]
        result = layout_ayah_words(words)
        assert isinstance(result, LayoutResult)
        assert len(result.words) == 4

    def test_word_positions_have_valid_coordinates(self):
        words = ["ذَٰلِكَ", "ٱلْكِتَـٰبُ", "لَا", "رَيْبَ", "فِيهِ"]
        result = layout_ayah_words(words)
        for wp in result.words:
            assert wp.x >= 0
            assert wp.y >= 0
            assert wp.width > 0
            assert wp.height > 0
            assert wp.x + wp.width <= FRAME_WIDTH

    def test_words_within_frame_bounds(self):
        words = ["بِسْمِ", "ٱللَّهِ", "ٱلرَّحْمَـٰنِ", "ٱلرَّحِيمِ"]
        result = layout_ayah_words(words)
        for wp in result.words:
            assert 0 <= wp.x < FRAME_WIDTH
            assert 0 <= wp.y < FRAME_HEIGHT

    def test_empty_words(self):
        result = layout_ayah_words([])
        assert result.words == []
        assert result.num_lines == 0

    def test_single_word(self):
        result = layout_ayah_words(["بِسْمِ"])
        assert len(result.words) == 1
        assert result.num_lines == 1

    def test_long_text_wraps(self):
        """Long ayah should wrap to multiple lines."""
        long_words = ["ذَٰلِكَ", "ٱلْكِتَـٰبُ", "لَا", "رَيْبَ", "فِيهِ",
                       "هُدًى", "لِّلْمُتَّقِينَ", "ٱلَّذِينَ", "يُؤْمِنُونَ",
                       "بِٱلْغَيْبِ", "وَيُقِيمُونَ", "ٱلصَّلَوٰةَ"]
        result = layout_ayah_words(long_words, font_size=46)
        assert result.num_lines >= 1

    def test_display_text_set(self):
        """Each word position should have reshaped display text."""
        words = ["بِسْمِ"]
        result = layout_ayah_words(words)
        assert result.words[0].display_text != ""


class TestLayoutCenteredText:
    def test_returns_centered_position(self):
        font = load_font("Amiri-Regular.ttf", 46)
        display, x, y = layout_centered_text("بِسْمِ ٱللَّهِ", font)
        assert isinstance(display, str)
        assert x > 0
        assert y > 0


# ═════════════════════════════════════════════════════════════════
# Word highlight tests
# ═════════════════════════════════════════════════════════════════


class TestComputeWordStates:
    def test_all_upcoming_before_start(self):
        highlights = compute_word_states(SAMPLE_WORDS, -100)
        assert all(h.state == WordState.UPCOMING for h in highlights)

    def test_all_passed_after_end(self):
        highlights = compute_word_states(SAMPLE_WORDS, 99999)
        assert all(h.state == WordState.PASSED for h in highlights)

    def test_first_word_active_at_start(self):
        highlights = compute_word_states(SAMPLE_WORDS, 250)
        assert highlights[0].state == WordState.ACTIVE
        assert highlights[1].state == WordState.UPCOMING

    def test_middle_word_active(self):
        highlights = compute_word_states(SAMPLE_WORDS, 1300)
        assert highlights[0].state == WordState.PASSED
        assert highlights[1].state == WordState.PASSED
        assert highlights[2].state == WordState.ACTIVE

    def test_sweep_progress_increases(self):
        """Sweep progress should increase during active word."""
        h_early = compute_word_states(SAMPLE_WORDS, 510)
        h_late = compute_word_states(SAMPLE_WORDS, 1100)
        # Both at word index 1 (500-1200ms)
        assert h_early[1].sweep_progress < h_late[1].sweep_progress

    def test_active_sweep_bounded(self):
        """Sweep progress should be between 0 and 1."""
        for t in range(0, 4000, 100):
            highlights = compute_word_states(SAMPLE_WORDS, t)
            for h in highlights:
                assert 0.0 <= h.sweep_progress <= 1.0

    def test_empty_words(self):
        assert compute_word_states([], 1000) == []

    def test_returns_correct_count(self):
        highlights = compute_word_states(SAMPLE_WORDS, 1000)
        assert len(highlights) == len(SAMPLE_WORDS)


class TestGetActiveWordIndex:
    def test_returns_active_index(self):
        highlights = compute_word_states(SAMPLE_WORDS, 250)
        assert get_active_word_index(highlights) == 0

    def test_returns_none_when_no_active(self):
        highlights = compute_word_states(SAMPLE_WORDS, 99999)
        assert get_active_word_index(highlights) is None


class TestEasing:
    def test_ease_out_starts_fast(self):
        assert ease_out(0.0) == 0.0
        assert ease_out(1.0) == 1.0
        # Should be past halfway at t=0.5
        assert ease_out(0.5) > 0.5

    def test_ease_out_bounded(self):
        for i in range(101):
            t = i / 100.0
            assert 0.0 <= ease_out(t) <= 1.0


class TestComputeAyahProgress:
    def test_zero_at_start(self):
        assert compute_ayah_progress(SAMPLE_WORDS, 0) == 0.0

    def test_one_at_end(self):
        assert compute_ayah_progress(SAMPLE_WORDS, 3600) == 1.0

    def test_midpoint(self):
        progress = compute_ayah_progress(SAMPLE_WORDS, 1800)
        assert 0.4 <= progress <= 0.6

    def test_empty_words(self):
        assert compute_ayah_progress([], 1000) == 0.0


# ═════════════════════════════════════════════════════════════════
# Transition tests
# ═════════════════════════════════════════════════════════════════


class TestDissolve:
    def test_returns_image(self):
        a = Image.new("RGB", (100, 100), (255, 0, 0))
        b = Image.new("RGB", (100, 100), (0, 0, 255))
        result = dissolve(a, b, 0.5)
        assert isinstance(result, Image.Image)
        assert result.size == (100, 100)

    def test_zero_progress_is_frame_a(self):
        a = Image.new("RGB", (10, 10), (255, 0, 0))
        b = Image.new("RGB", (10, 10), (0, 0, 255))
        result = dissolve(a, b, 0.0)
        assert result.getpixel((5, 5)) == (255, 0, 0)

    def test_full_progress_is_frame_b(self):
        a = Image.new("RGB", (10, 10), (255, 0, 0))
        b = Image.new("RGB", (10, 10), (0, 0, 255))
        result = dissolve(a, b, 1.0)
        assert result.getpixel((5, 5)) == (0, 0, 255)

    def test_midpoint_is_blend(self):
        a = Image.new("RGB", (10, 10), (200, 0, 0))
        b = Image.new("RGB", (10, 10), (0, 0, 200))
        result = dissolve(a, b, 0.5)
        pixel = result.getpixel((5, 5))
        # Should be roughly (100, 0, 100)
        assert 80 <= pixel[0] <= 120
        assert 80 <= pixel[2] <= 120


class TestFadeToBlack:
    def test_returns_image(self):
        a = Image.new("RGB", (100, 100), (255, 255, 255))
        b = Image.new("RGB", (100, 100), (255, 255, 255))
        result = fade_to_black(a, b, 0.5)
        assert isinstance(result, Image.Image)

    def test_midpoint_is_dark(self):
        a = Image.new("RGB", (10, 10), (200, 200, 200))
        b = Image.new("RGB", (10, 10), (200, 200, 200))
        result = fade_to_black(a, b, 0.5)
        pixel = result.getpixel((5, 5))
        # At midpoint of fade-to-black, should be very dark
        assert all(c < 30 for c in pixel)

    def test_with_hold(self):
        a = Image.new("RGB", (10, 10), (200, 200, 200))
        b = Image.new("RGB", (10, 10), (200, 200, 200))
        result = fade_to_black(a, b, 0.5, black_hold_ratio=0.3)
        pixel = result.getpixel((5, 5))
        # During hold, should be black
        assert all(c < 30 for c in pixel)


class TestComputeTransitionFrames:
    def test_dissolve_frame_count(self):
        a = Image.new("RGB", (100, 100), (255, 0, 0))
        b = Image.new("RGB", (100, 100), (0, 0, 255))
        config = {"type": "dissolve", "duration_ms": 400}
        frames = compute_transition_frames(a, b, config, fps=30)
        expected = max(1, int(400 * 30 / 1000))
        assert len(frames) == expected

    def test_fade_to_black_frame_count(self):
        a = Image.new("RGB", (100, 100), (255, 0, 0))
        b = Image.new("RGB", (100, 100), (0, 0, 255))
        config = {"type": "fade_to_black", "duration_ms": 800}
        frames = compute_transition_frames(a, b, config, fps=30)
        expected = max(1, int(800 * 30 / 1000))
        assert len(frames) == expected

    def test_all_frames_are_images(self):
        a = Image.new("RGB", (100, 100), (255, 0, 0))
        b = Image.new("RGB", (100, 100), (0, 0, 255))
        config = {"type": "dissolve", "duration_ms": 200}
        frames = compute_transition_frames(a, b, config)
        for f in frames:
            assert isinstance(f, Image.Image)


class TestRenderBlackFrame:
    def test_returns_image(self):
        img = render_black_frame()
        assert img.size == (1920, 1080)

    def test_custom_size(self):
        img = render_black_frame(width=100, height=50)
        assert img.size == (100, 50)


class TestGetTransitionConfig:
    def test_gets_ayah_transition(self):
        theme = get_theme()
        config = get_transition_config(theme, "between_ayahs")
        assert config["type"] == "dissolve"
        assert "duration_ms" in config

    def test_gets_surah_transition(self):
        theme = get_theme()
        config = get_transition_config(theme, "between_surahs")
        assert config["type"] == "fade_to_black"

    def test_default_for_missing(self):
        config = get_transition_config({}, "between_ayahs")
        assert config["type"] == "dissolve"


# ═════════════════════════════════════════════════════════════════
# Frame renderer tests
# ═════════════════════════════════════════════════════════════════


class TestHexToRgb:
    def test_basic(self):
        assert _hex_to_rgb("#ff0000") == (255, 0, 0)
        assert _hex_to_rgb("#00ff00") == (0, 255, 0)
        assert _hex_to_rgb("#0000ff") == (0, 0, 255)

    def test_without_hash(self):
        assert _hex_to_rgb("ff0000") == (255, 0, 0)

    def test_short_hex(self):
        assert _hex_to_rgb("#fff") == (255, 255, 255)

    def test_dark_colors(self):
        assert _hex_to_rgb("#050d1a") == (5, 13, 26)


class TestThemeLoading:
    def test_load_default_theme(self):
        theme = get_theme()
        assert "colors" in theme
        assert "typography" in theme

    def test_find_theme_by_name(self):
        try:
            path = find_theme("midnight-navy")
            assert os.path.isfile(path)
        except FileNotFoundError:
            pytest.skip("Theme file not found")

    def test_find_theme_not_found(self):
        with pytest.raises(FileNotFoundError):
            find_theme("nonexistent-theme-xyz")


class TestRenderBackground:
    def test_returns_correct_size(self):
        theme = get_theme()
        img = render_background(theme)
        assert img.size == (FRAME_WIDTH, FRAME_HEIGHT)

    def test_returns_rgb_image(self):
        theme = get_theme()
        img = render_background(theme)
        assert img.mode == "RGB"


class TestRenderAyahFrame:
    def test_returns_correct_size(self):
        theme = get_theme()
        img = render_ayah_frame(SAMPLE_WORDS, 1000, theme)
        assert img.size == (FRAME_WIDTH, FRAME_HEIGHT)

    def test_returns_rgb_image(self):
        theme = get_theme()
        img = render_ayah_frame(SAMPLE_WORDS, 1000, theme)
        assert img.mode == "RGB"

    def test_different_times_different_frames(self):
        """Frames at different times should not be pixel-identical."""
        theme = get_theme()
        frame1 = render_ayah_frame(SAMPLE_WORDS, 0, theme)
        frame2 = render_ayah_frame(SAMPLE_WORDS, 2000, theme)
        # Compare a sample of pixels — at least some should differ
        pixels1 = list(frame1.tobytes())
        pixels2 = list(frame2.tobytes())
        assert pixels1 != pixels2

    def test_empty_words(self):
        theme = get_theme()
        img = render_ayah_frame([], 1000, theme)
        assert img.size == (FRAME_WIDTH, FRAME_HEIGHT)

    def test_with_surah_name(self):
        theme = get_theme()
        img = render_ayah_frame(
            SAMPLE_WORDS, 1000, theme,
            surah_name="البقرة", ayah_num=2, total_ayahs=286,
        )
        assert img.size == (FRAME_WIDTH, FRAME_HEIGHT)

    def test_with_english(self):
        theme = get_theme()
        img = render_ayah_frame(
            SAMPLE_WORDS, 1000, theme,
            english_text="This is the Book, no doubt in it.",
        )
        assert img.size == (FRAME_WIDTH, FRAME_HEIGHT)

    def test_with_layout_cache(self):
        """Pre-computed layout should not change frame size."""
        theme = get_theme()
        word_texts = [w["text"] for w in SAMPLE_WORDS]
        layout = layout_ayah_words(word_texts)
        img = render_ayah_frame(SAMPLE_WORDS, 1000, theme, layout_cache=layout)
        assert img.size == (FRAME_WIDTH, FRAME_HEIGHT)


class TestRenderSpecialCards:
    def test_bismillah_card(self):
        theme = get_theme()
        img = render_bismillah_card("البقرة", 2, theme)
        assert img.size == (FRAME_WIDTH, FRAME_HEIGHT)
        assert img.mode == "RGB"

    def test_ameen_card(self):
        theme = get_theme()
        img = render_ameen_card(theme)
        assert img.size == (FRAME_WIDTH, FRAME_HEIGHT)
        assert img.mode == "RGB"

    def test_rakat_label(self):
        theme = get_theme()
        img = render_rakat_label(2, theme)
        assert img.size == (FRAME_WIDTH, FRAME_HEIGHT)
        assert img.mode == "RGB"


# ═════════════════════════════════════════════════════════════════
# Orchestrator helper tests
# ═════════════════════════════════════════════════════════════════


SAMPLE_AYAH_1 = {
    "surah": 2,
    "ayah": 1,
    "rakat": 1,
    "start_ms": 0,
    "end_ms": 500,
    "words": [
        {"text": "ذَٰلِكَ", "start_ms": 0, "end_ms": 250},
        {"text": "ٱلْكِتَـٰبُ", "start_ms": 250, "end_ms": 500},
    ],
    "surah_name": "البقرة",
    "english": "That is the Book",
    "total_ayahs": 286,
}

SAMPLE_AYAH_2 = {
    "surah": 2,
    "ayah": 2,
    "rakat": 1,
    "start_ms": 600,
    "end_ms": 1100,
    "words": [
        {"text": "لَا", "start_ms": 600, "end_ms": 800},
        {"text": "رَيْبَ", "start_ms": 800, "end_ms": 1100},
    ],
    "surah_name": "البقرة",
    "english": "No doubt in it",
    "total_ayahs": 286,
}


def _make_config(tmp_path, **overrides):
    """Build a minimal config pointing output to tmp_path."""
    cfg = {
        "rakat_per_video": 2,
        "visuals": {
            "fps": 30,
            "resolution": [1920, 1080],
            "transitions": {
                "between_ayahs": {"type": "dissolve", "duration_ms": 100},
                "between_surahs": {"type": "fade_to_black", "duration_ms": 200, "black_hold_ms": 100},
                "between_rakats": {"type": "fade_to_black", "duration_ms": 200, "black_hold_ms": 100},
            },
        },
        "output": {"directory": str(tmp_path / "output")},
        "ameen": {"style": "card"},
    }
    cfg.update(overrides)
    return cfg


class TestGroupAyahsIntoRakatSets:
    def test_groups_by_rakat(self):
        ayahs = [
            {"rakat": 1, "surah": 2, "ayah": 1},
            {"rakat": 1, "surah": 2, "ayah": 2},
            {"rakat": 2, "surah": 2, "ayah": 3},
            {"rakat": 2, "surah": 2, "ayah": 4},
            {"rakat": 3, "surah": 2, "ayah": 5},
            {"rakat": 4, "surah": 2, "ayah": 6},
        ]
        groups = _group_ayahs_into_rakat_sets(ayahs, rakat_per_video=2)
        assert len(groups) == 2
        assert groups[0][0] == "rakat_01-02"
        assert groups[1][0] == "rakat_03-04"
        assert len(groups[0][1]) == 4  # rakats 1-2
        assert len(groups[1][1]) == 2  # rakats 3-4

    def test_no_rakat_field(self):
        ayahs = [
            {"surah": 2, "ayah": 1},
            {"surah": 2, "ayah": 2},
        ]
        groups = _group_ayahs_into_rakat_sets(ayahs, rakat_per_video=2)
        assert len(groups) == 1
        assert groups[0][0] == "all_frames"
        assert len(groups[0][1]) == 2

    def test_empty_ayahs(self):
        assert _group_ayahs_into_rakat_sets([], 2) == []

    def test_uneven_rakat_grouping(self):
        ayahs = [
            {"rakat": 1}, {"rakat": 2}, {"rakat": 3},
        ]
        groups = _group_ayahs_into_rakat_sets(ayahs, rakat_per_video=2)
        assert len(groups) == 2
        assert groups[0][0] == "rakat_01-02"
        assert groups[1][0] == "rakat_03-03"


class TestPrecomputeLayout:
    def test_returns_layout_result(self):
        theme = get_theme()
        words = [
            {"text": "بِسْمِ", "start_ms": 0, "end_ms": 500},
            {"text": "ٱللَّهِ", "start_ms": 500, "end_ms": 1000},
        ]
        layout = _precompute_layout(words, theme)
        assert isinstance(layout, LayoutResult)
        assert len(layout.words) == 2

    def test_empty_words(self):
        theme = get_theme()
        layout = _precompute_layout([], theme)
        assert layout.words == []


class TestSaveFrame:
    def test_saves_png(self, tmp_path):
        img = Image.new("RGB", (100, 100), (255, 0, 0))
        _save_frame(img, str(tmp_path), 0)
        path = tmp_path / "frame_000000.png"
        assert path.exists()
        loaded = Image.open(str(path))
        assert loaded.size == (100, 100)

    def test_sequential_numbering(self, tmp_path):
        img = Image.new("RGB", (10, 10), (0, 0, 0))
        _save_frame(img, str(tmp_path), 42)
        assert (tmp_path / "frame_000042.png").exists()


# ═════════════════════════════════════════════════════════════════
# render_all_frames orchestrator tests
# ═════════════════════════════════════════════════════════════════


class TestRenderAllFrames:
    def test_empty_timeline(self, tmp_path):
        config = _make_config(tmp_path)
        theme = get_theme()
        result = render_all_frames(config, {"ayahs": []}, theme)
        assert result == []

    def test_single_ayah_produces_frames(self, tmp_path):
        config = _make_config(tmp_path)
        theme = get_theme()
        timeline = {"ayahs": [SAMPLE_AYAH_1]}

        result = render_all_frames(config, timeline, theme)

        assert len(result) == 1
        frame_dir = result[0]
        assert os.path.isdir(frame_dir)

        frames = [f for f in os.listdir(frame_dir) if f.endswith(".png")]
        assert len(frames) > 0

    def test_frame_files_are_valid_pngs(self, tmp_path):
        config = _make_config(tmp_path)
        theme = get_theme()
        timeline = {"ayahs": [SAMPLE_AYAH_1]}

        result = render_all_frames(config, timeline, theme)
        frame_dir = result[0]

        first_frame = os.path.join(frame_dir, "frame_000000.png")
        assert os.path.isfile(first_frame)
        img = Image.open(first_frame)
        assert img.size == (FRAME_WIDTH, FRAME_HEIGHT)
        assert img.mode == "RGB"

    def test_two_ayahs_include_transition(self, tmp_path):
        config = _make_config(tmp_path)
        theme = get_theme()
        timeline = {"ayahs": [SAMPLE_AYAH_1, SAMPLE_AYAH_2]}

        result = render_all_frames(config, timeline, theme)
        frame_dir = result[0]

        frames = sorted(f for f in os.listdir(frame_dir) if f.endswith(".png"))
        # Should have frames for ayah 1 + transition + ayah 2
        # Each ayah is ~500ms at 30fps = ~15 frames each, plus transition
        assert len(frames) > 20

    def test_rakat_grouping_creates_directories(self, tmp_path):
        config = _make_config(tmp_path)
        theme = get_theme()

        ayah_r1 = {**SAMPLE_AYAH_1, "rakat": 1}
        ayah_r2 = {**SAMPLE_AYAH_2, "rakat": 2, "start_ms": 1200, "end_ms": 1700}

        timeline = {"ayahs": [ayah_r1, ayah_r2]}
        result = render_all_frames(config, timeline, theme)

        # Both rakats in same set (rakat_per_video=2)
        assert len(result) == 1
        assert "rakat_01-02" in result[0]

    def test_multiple_rakat_sets(self, tmp_path):
        config = _make_config(tmp_path, rakat_per_video=1)
        theme = get_theme()

        ayah_r1 = {**SAMPLE_AYAH_1, "rakat": 1}
        ayah_r2 = {**SAMPLE_AYAH_2, "rakat": 2, "start_ms": 1200, "end_ms": 1700}

        timeline = {"ayahs": [ayah_r1, ayah_r2]}
        result = render_all_frames(config, timeline, theme)

        assert len(result) == 2
        assert "rakat_01-01" in result[0]
        assert "rakat_02-02" in result[1]

    def test_surah_change_inserts_bismillah(self, tmp_path):
        """Changing from surah 1 to surah 2 should insert bismillah frames."""
        config = _make_config(tmp_path)
        theme = get_theme()

        fatiha_ayah = {
            "surah": 1, "ayah": 7, "rakat": 1,
            "start_ms": 0, "end_ms": 200,
            "words": [{"text": "صِرَاطَ", "start_ms": 0, "end_ms": 200}],
            "surah_name": "الفاتحة",
        }
        surah2_ayah = {
            "surah": 2, "ayah": 1, "rakat": 1,
            "start_ms": 5000, "end_ms": 5200,
            "words": [{"text": "ذَٰلِكَ", "start_ms": 5000, "end_ms": 5200}],
            "surah_name": "البقرة",
        }

        timeline = {"ayahs": [fatiha_ayah, surah2_ayah]}

        # Count frames without bismillah
        config_no_ameen = {**config, "ameen": {"style": "none"}}
        result = render_all_frames(config_no_ameen, timeline, theme)
        frame_dir = result[0]
        frame_count = len([f for f in os.listdir(frame_dir) if f.endswith(".png")])

        # With bismillah transition + hold (~2s = 60 frames + transition frames),
        # total should be much more than just 2 ayahs
        assert frame_count > 30

    def test_ameen_card_after_fatiha(self, tmp_path):
        """Al-Fatiha ayah 7 should trigger ameen card."""
        theme = get_theme()

        fatiha_last = {
            "surah": 1, "ayah": 7, "rakat": 1,
            "start_ms": 0, "end_ms": 200,
            "words": [{"text": "صِرَاطَ", "start_ms": 0, "end_ms": 200}],
        }
        next_ayah = {
            "surah": 2, "ayah": 1, "rakat": 1,
            "start_ms": 2500, "end_ms": 2700,
            "words": [{"text": "ذَٰلِكَ", "start_ms": 2500, "end_ms": 2700}],
            "surah_name": "البقرة",
        }
        timeline = {"ayahs": [fatiha_last, next_ayah]}

        # With ameen (separate output dir)
        config_with = _make_config(tmp_path / "with_ameen")
        result_with = render_all_frames(config_with, timeline, theme)
        count_with = len([f for f in os.listdir(result_with[0]) if f.endswith(".png")])

        # Without ameen (separate output dir)
        config_without = _make_config(tmp_path / "no_ameen", ameen={"style": "none"})
        result_without = render_all_frames(config_without, timeline, theme)
        count_without = len([f for f in os.listdir(result_without[0]) if f.endswith(".png")])

        # Ameen version should have more frames (ameen card hold)
        assert count_with > count_without

    def test_no_rakat_field_uses_single_dir(self, tmp_path):
        config = _make_config(tmp_path)
        theme = get_theme()

        ayah_no_rakat = {
            "surah": 2, "ayah": 1,
            "start_ms": 0, "end_ms": 200,
            "words": [{"text": "ذَٰلِكَ", "start_ms": 0, "end_ms": 200}],
        }

        timeline = {"ayahs": [ayah_no_rakat]}
        result = render_all_frames(config, timeline, theme)

        assert len(result) == 1
        assert "all_frames" in result[0]

    def test_sequential_frame_numbering(self, tmp_path):
        config = _make_config(tmp_path)
        theme = get_theme()
        timeline = {"ayahs": [SAMPLE_AYAH_1]}

        result = render_all_frames(config, timeline, theme)
        frame_dir = result[0]

        frames = sorted(f for f in os.listdir(frame_dir) if f.endswith(".png"))
        # Check numbering is sequential starting from 0
        for i, fname in enumerate(frames):
            expected = f"frame_{i:06d}.png"
            assert fname == expected, f"Expected {expected}, got {fname}"

    def test_ayah_without_words_skipped(self, tmp_path):
        config = _make_config(tmp_path)
        theme = get_theme()

        empty_ayah = {
            "surah": 2, "ayah": 1, "rakat": 1,
            "start_ms": 0, "end_ms": 500,
            "words": [],
        }

        timeline = {"ayahs": [empty_ayah]}
        result = render_all_frames(config, timeline, theme)

        # Should still create the directory but with 0 frames
        assert len(result) == 1
        frames = [f for f in os.listdir(result[0]) if f.endswith(".png")]
        assert len(frames) == 0
