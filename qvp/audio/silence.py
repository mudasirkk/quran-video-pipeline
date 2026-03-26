"""
Stage 1: Silence Detection & Splitting

Loads a raw audio file and detects silence gaps to split it into
alternating segments of audio and silence. Uses pydub for audio I/O
and energy-based silence detection.

Output: list of segments with {id, start_ms, end_ms, type, duration_ms}
"""

import json
import math
import os
from dataclasses import dataclass

from pydub import AudioSegment
from pydub.silence import detect_silence as pydub_detect_silence


@dataclass
class Segment:
    """A contiguous span of audio or silence."""

    id: int
    start_ms: int
    end_ms: int
    type: str  # "audio" or "silence"
    duration_ms: int

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "start_ms": self.start_ms,
            "end_ms": self.end_ms,
            "type": self.type,
            "duration_ms": self.duration_ms,
        }


def find_segments(
    audio: AudioSegment,
    threshold_dbfs: float = -40,
    min_silence_duration_ms: int = 800,
    min_segment_duration_ms: int = 500,
) -> list[Segment]:
    """
    Detect silence in an AudioSegment and return interleaved segments.

    Args:
        audio: The audio to analyze.
        threshold_dbfs: Volume below this (in dBFS) is considered silence.
        min_silence_duration_ms: Gaps shorter than this are NOT treated as silence.
        min_segment_duration_ms: Audio segments shorter than this are discarded
            (merged into adjacent silence).

    Returns:
        List of Segment objects alternating between "audio" and "silence".
    """
    total_ms = len(audio)
    if total_ms == 0:
        return []

    # pydub returns list of [start_ms, end_ms] for each silent range
    silent_ranges = pydub_detect_silence(
        audio,
        min_silence_len=min_silence_duration_ms,
        silence_thresh=threshold_dbfs,
    )

    # Build interleaved (start, end, type) tuples from silent ranges
    raw_segments: list[tuple[int, int, str]] = []
    cursor = 0

    for silence_start, silence_end in silent_ranges:
        # Audio before this silence
        if silence_start > cursor:
            raw_segments.append((cursor, silence_start, "audio"))
        # The silence itself
        raw_segments.append((silence_start, silence_end, "silence"))
        cursor = silence_end

    # Trailing audio after last silence
    if cursor < total_ms:
        raw_segments.append((cursor, total_ms, "audio"))

    # If no silence found, the whole thing is one audio segment
    if not raw_segments:
        raw_segments.append((0, total_ms, "audio"))

    # Filter out short audio segments (re-label as silence and merge)
    filtered: list[tuple[int, int, str]] = []
    for start, end, seg_type in raw_segments:
        duration = end - start
        if seg_type == "audio" and duration < min_segment_duration_ms:
            seg_type = "silence"

        # Merge consecutive same-type segments
        if filtered and filtered[-1][2] == seg_type:
            filtered[-1] = (filtered[-1][0], end, seg_type)
        else:
            filtered.append((start, end, seg_type))

    # Build Segment objects with sequential IDs
    return [
        Segment(
            id=i,
            start_ms=start,
            end_ms=end,
            type=seg_type,
            duration_ms=end - start,
        )
        for i, (start, end, seg_type) in enumerate(filtered)
    ]


def compute_auto_threshold(audio: AudioSegment, offset_db: float = 3.0) -> float:
    """Compute a silence threshold from the audio's RMS energy.

    Samples evenly-spaced 1-second chunks, finds the quietest 10th
    percentile, and returns that level + *offset_db*.  This lands a
    few dB above the actual silence floor, so silence is detected
    reliably even for quiet recordings.

    Args:
        audio: The audio to analyze.
        offset_db: Added to the quiet-floor estimate (higher = more
            aggressive silence detection).

    Returns:
        A threshold in dBFS (negative float).
    """
    chunk_ms = 1000
    total_ms = len(audio)
    if total_ms == 0:
        return -40.0

    # Collect dBFS of each 1-second chunk
    levels: list[float] = []
    for start in range(0, total_ms, chunk_ms):
        chunk = audio[start : start + chunk_ms]
        if len(chunk) < 100:  # skip tiny trailing chunk
            continue
        dbfs = chunk.dBFS
        if math.isfinite(dbfs):
            levels.append(dbfs)

    if not levels:
        return -40.0

    levels.sort()

    # 10th percentile = the "silence floor"
    idx = min(int(len(levels) * 0.10), len(levels) - 1)
    silence_floor = levels[idx]

    # Mean of all levels (for user info)
    mean_level = sum(levels) / len(levels)

    threshold = silence_floor + offset_db
    print(f"  Auto-threshold: silence floor={silence_floor:.1f}dBFS, "
          f"mean={mean_level:.1f}dBFS -> threshold={threshold:.1f}dBFS")
    return threshold


def detect_silence(
    config: dict,
    audio: AudioSegment | None = None,
) -> list[dict]:
    """
    Main entry point for Stage 1. Called by pipeline.py.

    Detects silence using parameters from config["silence"], saves
    segments.json, and returns the segment list as dicts.

    Args:
        config: Full pipeline config dict.
        audio: Pre-loaded AudioSegment. When provided the audio is
            used directly, avoiding a redundant disk read. If *None*,
            the audio is loaded from ``config["input_audio"]``.

    The threshold_dbfs setting supports:
      - "auto" (default): automatically computed from audio levels
      - A numeric value: used directly as the silence threshold
    """
    audio_path = config["input_audio"]
    silence_cfg = config.get("silence", {})

    threshold_raw = silence_cfg.get("threshold_dbfs", "auto")
    min_silence_ms = silence_cfg.get("min_silence_duration_ms", 800)
    min_segment_ms = silence_cfg.get("min_segment_duration_ms", 500)

    if audio is None:
        print(f"  Loading audio: {audio_path}")
        audio = AudioSegment.from_file(audio_path)
    else:
        print(f"  Using pre-loaded audio (skipping disk read)")
    print(f"  Duration: {len(audio) / 1000:.1f}s ({len(audio)}ms)")

    # Resolve threshold: "auto" or numeric
    if isinstance(threshold_raw, str) and threshold_raw.strip().lower() == "auto":
        threshold_dbfs = compute_auto_threshold(audio)
    else:
        threshold_dbfs = float(threshold_raw)

    print(
        f"  Params: threshold={threshold_dbfs:.1f}dBFS, "
        f"min_silence={min_silence_ms}ms, min_segment={min_segment_ms}ms"
    )

    segments = find_segments(
        audio,
        threshold_dbfs=threshold_dbfs,
        min_silence_duration_ms=min_silence_ms,
        min_segment_duration_ms=min_segment_ms,
    )

    segment_dicts = [s.to_dict() for s in segments]

    # Summary stats
    audio_segs = [s for s in segments if s.type == "audio"]
    silence_segs = [s for s in segments if s.type == "silence"]
    total_audio = sum(s.duration_ms for s in audio_segs)
    total_silence = sum(s.duration_ms for s in silence_segs)
    print(
        f"  Found {len(segments)} segments: "
        f"{len(audio_segs)} audio ({total_audio / 1000:.1f}s), "
        f"{len(silence_segs)} silence ({total_silence / 1000:.1f}s)"
    )

    # Save segments.json
    output_dir = config.get("output", {}).get("directory", "output/")
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "segments.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(segment_dicts, f, indent=2, ensure_ascii=False)
    print(f"  Saved: {output_path}")

    return segment_dicts
