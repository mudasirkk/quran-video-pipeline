"""
Auto-review logic for pipeline checkpoints.

Evaluates whether checkpoint data can be auto-approved based on confidence
scores, or whether manual review is needed.

Review modes:
  - "auto": Auto-approve high-confidence results, open browser only for uncertain items
  - "always": Always open the browser review UI (current default behavior)
  - "skip": Never open the browser, approve everything automatically
"""

from __future__ import annotations


def should_auto_approve_segments(
    classified: list[dict],
    confidence_threshold: float = 0.80,
) -> bool:
    """Check if all classified segments are confident enough to skip review.

    A segment is considered "uncertain" if:
    - Its type is "uncertain"
    - It's a recitation segment with avg_probability below threshold

    Args:
        classified: List of classified segment dicts.
        confidence_threshold: Minimum avg_probability for recitation segments.

    Returns:
        True if all segments can be auto-approved.
    """
    for seg in classified:
        if seg.get("type") == "uncertain":
            return False
        if seg.get("type") == "recitation" and seg.get("keep", False):
            prob = seg.get("avg_probability", 0.0)
            if prob < confidence_threshold:
                return False
    return True


def should_auto_approve_ayahs(
    clean_timeline: dict,
    confidence_threshold: float = 0.80,
) -> bool:
    """Check if all ayah detections are confident enough to skip review.

    An ayah is considered "uncertain" if its confidence is below threshold.

    Args:
        clean_timeline: Dict with "ayahs" key containing ayah timeline entries.
        confidence_threshold: Minimum confidence for auto-approval.

    Returns:
        True if all ayahs can be auto-approved.
    """
    ayahs = clean_timeline.get("ayahs", [])
    if not ayahs:
        return False  # No ayahs detected — needs manual review

    for ayah in ayahs:
        conf = ayah.get("confidence", 0.0)
        if conf < confidence_threshold:
            return False
    return True


def filter_uncertain_segments(
    classified: list[dict],
    confidence_threshold: float = 0.80,
) -> list[int]:
    """Return indices of segments that need manual review.

    Args:
        classified: List of classified segment dicts.
        confidence_threshold: Minimum avg_probability for recitation segments.

    Returns:
        List of segment indices that are uncertain.
    """
    uncertain = []
    for i, seg in enumerate(classified):
        if seg.get("type") == "uncertain":
            uncertain.append(i)
        elif seg.get("type") == "recitation" and seg.get("keep", False):
            if seg.get("avg_probability", 0.0) < confidence_threshold:
                uncertain.append(i)
    return uncertain


def filter_uncertain_ayahs(
    clean_timeline: dict,
    confidence_threshold: float = 0.80,
) -> list[int]:
    """Return indices of ayahs that need manual review.

    Args:
        clean_timeline: Dict with "ayahs" key.
        confidence_threshold: Minimum confidence for auto-approval.

    Returns:
        List of ayah indices that are uncertain.
    """
    uncertain = []
    for i, ayah in enumerate(clean_timeline.get("ayahs", [])):
        if ayah.get("confidence", 0.0) < confidence_threshold:
            uncertain.append(i)
    return uncertain


def get_review_config(config: dict) -> tuple[str, float]:
    """Extract review mode and threshold from config.

    Args:
        config: Full pipeline config dict.

    Returns:
        Tuple of (mode, confidence_threshold).
        mode is one of "auto", "always", "skip".
    """
    review = config.get("review", {})
    mode = review.get("mode", "always")
    threshold = review.get("confidence_threshold", 0.80)
    if mode == "block":
        mode = "always"
    elif mode not in ("auto", "always", "skip"):
        mode = "always"
    return mode, threshold
