"""Tests for qvp.ui.auto_review — auto-approve logic for pipeline checkpoints."""

import pytest

from qvp.ui.auto_review import (
    filter_uncertain_ayahs,
    filter_uncertain_segments,
    get_review_config,
    should_auto_approve_ayahs,
    should_auto_approve_segments,
)


# ═══════════════════════════════════════════════════════════════
# get_review_config
# ═══════════════════════════════════════════════════════════════


class TestGetReviewConfig:
    def test_defaults(self):
        mode, threshold = get_review_config({})
        assert mode == "always"
        assert threshold == 0.80

    def test_reads_config(self):
        config = {"review": {"mode": "auto", "confidence_threshold": 0.90}}
        mode, threshold = get_review_config(config)
        assert mode == "auto"
        assert threshold == 0.90

    def test_skip_mode(self):
        config = {"review": {"mode": "skip"}}
        mode, _ = get_review_config(config)
        assert mode == "skip"

    def test_invalid_mode_defaults_to_always(self):
        config = {"review": {"mode": "bogus"}}
        mode, _ = get_review_config(config)
        assert mode == "always"

    def test_old_block_mode_defaults_to_always(self):
        config = {"review": {"mode": "block"}}
        mode, _ = get_review_config(config)
        assert mode == "always"


# ═══════════════════════════════════════════════════════════════
# should_auto_approve_segments
# ═══════════════════════════════════════════════════════════════


def _seg(type_="recitation", keep=True, prob=0.95):
    return {"type": type_, "keep": keep, "avg_probability": prob}


class TestShouldAutoApproveSegments:
    def test_all_confident(self):
        segs = [_seg(prob=0.95), _seg(prob=0.88), _seg(type_="silence")]
        assert should_auto_approve_segments(segs) is True

    def test_uncertain_type_blocks(self):
        segs = [_seg(prob=0.95), _seg(type_="uncertain")]
        assert should_auto_approve_segments(segs) is False

    def test_low_probability_blocks(self):
        segs = [_seg(prob=0.95), _seg(prob=0.50)]
        assert should_auto_approve_segments(segs) is False

    def test_threshold_boundary(self):
        segs = [_seg(prob=0.80)]
        assert should_auto_approve_segments(segs, confidence_threshold=0.80) is True

    def test_below_threshold(self):
        segs = [_seg(prob=0.79)]
        assert should_auto_approve_segments(segs, confidence_threshold=0.80) is False

    def test_non_recitation_ignored(self):
        segs = [_seg(type_="takbeer", prob=0.10)]
        assert should_auto_approve_segments(segs) is True

    def test_non_kept_recitation_ignored(self):
        segs = [_seg(keep=False, prob=0.10)]
        assert should_auto_approve_segments(segs) is True

    def test_empty_list(self):
        assert should_auto_approve_segments([]) is True

    def test_custom_threshold(self):
        segs = [_seg(prob=0.85)]
        assert should_auto_approve_segments(segs, confidence_threshold=0.90) is False
        assert should_auto_approve_segments(segs, confidence_threshold=0.80) is True


# ═══════════════════════════════════════════════════════════════
# should_auto_approve_ayahs
# ═══════════════════════════════════════════════════════════════


def _ayah(conf=0.90):
    return {"surah": 1, "ayah": 1, "confidence": conf, "start_ms": 0, "end_ms": 1000}


class TestShouldAutoApproveAyahs:
    def test_all_confident(self):
        timeline = {"ayahs": [_ayah(0.95), _ayah(0.88)]}
        assert should_auto_approve_ayahs(timeline) is True

    def test_low_confidence_blocks(self):
        timeline = {"ayahs": [_ayah(0.95), _ayah(0.50)]}
        assert should_auto_approve_ayahs(timeline) is False

    def test_threshold_boundary(self):
        timeline = {"ayahs": [_ayah(0.80)]}
        assert should_auto_approve_ayahs(timeline, confidence_threshold=0.80) is True

    def test_below_threshold(self):
        timeline = {"ayahs": [_ayah(0.79)]}
        assert should_auto_approve_ayahs(timeline, confidence_threshold=0.80) is False

    def test_empty_ayahs_needs_review(self):
        timeline = {"ayahs": []}
        assert should_auto_approve_ayahs(timeline) is False

    def test_no_ayahs_key(self):
        assert should_auto_approve_ayahs({}) is False

    def test_custom_threshold(self):
        timeline = {"ayahs": [_ayah(0.85)]}
        assert should_auto_approve_ayahs(timeline, confidence_threshold=0.90) is False
        assert should_auto_approve_ayahs(timeline, confidence_threshold=0.80) is True


# ═══════════════════════════════════════════════════════════════
# filter_uncertain_segments
# ═══════════════════════════════════════════════════════════════


class TestFilterUncertainSegments:
    def test_no_uncertain(self):
        segs = [_seg(prob=0.95), _seg(type_="silence")]
        assert filter_uncertain_segments(segs) == []

    def test_finds_uncertain_type(self):
        segs = [_seg(prob=0.95), _seg(type_="uncertain")]
        assert filter_uncertain_segments(segs) == [1]

    def test_finds_low_prob(self):
        segs = [_seg(prob=0.50), _seg(prob=0.95)]
        assert filter_uncertain_segments(segs) == [0]

    def test_multiple_uncertain(self):
        segs = [_seg(prob=0.50), _seg(type_="uncertain"), _seg(prob=0.95)]
        assert filter_uncertain_segments(segs) == [0, 1]

    def test_empty(self):
        assert filter_uncertain_segments([]) == []


# ═══════════════════════════════════════════════════════════════
# filter_uncertain_ayahs
# ═══════════════════════════════════════════════════════════════


class TestFilterUncertainAyahs:
    def test_no_uncertain(self):
        timeline = {"ayahs": [_ayah(0.95), _ayah(0.88)]}
        assert filter_uncertain_ayahs(timeline) == []

    def test_finds_low_confidence(self):
        timeline = {"ayahs": [_ayah(0.95), _ayah(0.50)]}
        assert filter_uncertain_ayahs(timeline) == [1]

    def test_multiple_uncertain(self):
        timeline = {"ayahs": [_ayah(0.50), _ayah(0.95), _ayah(0.60)]}
        assert filter_uncertain_ayahs(timeline) == [0, 2]

    def test_empty(self):
        assert filter_uncertain_ayahs({"ayahs": []}) == []

    def test_custom_threshold(self):
        timeline = {"ayahs": [_ayah(0.85)]}
        assert filter_uncertain_ayahs(timeline, confidence_threshold=0.90) == [0]
        assert filter_uncertain_ayahs(timeline, confidence_threshold=0.80) == []
