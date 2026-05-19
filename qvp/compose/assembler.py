"""
Stage 5: Video Assembler

Orchestrates the composition of rendered frames and processed audio
into final MP4 video files — one video per N-rakat set (default: 2).

Called by pipeline.py as::

    from qvp.compose.assembler import compose_videos
    output_files = compose_videos(config, frame_dirs, processed_audio, rakat_boundaries)

Workflow for each rakat set:
1. Determine audio time range from rakat boundaries
2. Extract the audio segment (pydub)
3. Resolve and merge frame directories
4. Build the FFmpeg concat demuxer file
5. Call ffmpeg_runner to produce the MP4
"""

from __future__ import annotations

import logging
import os
import shutil

from pydub import AudioSegment

from qvp.compose.ffmpeg_runner import (
    build_frame_list_file,
    run_ffmpeg_compose,
    run_ffmpeg_pipe_compose,
)

logger = logging.getLogger(__name__)


# ── Rakat grouping ────────────────────────────────────────────────────


def group_rakats(
    rakat_boundaries: list[dict],
    rakat_per_video: int,
) -> list[list[dict]]:
    """
    Group rakat boundaries into sets for video composition.

    Args:
        rakat_boundaries: List of rakat boundary dicts, each containing
            at minimum ``rakat``, ``start_ms``, and ``end_ms``.
        rakat_per_video: How many rakats to include in each output video.

    Returns:
        List of groups, where each group is a list of rakat boundary
        dicts sorted by rakat number.
    """
    sorted_bounds = sorted(rakat_boundaries, key=lambda b: b["rakat"])
    groups = []
    for i in range(0, len(sorted_bounds), rakat_per_video):
        groups.append(sorted_bounds[i : i + rakat_per_video])
    return groups


# ── Audio extraction ──────────────────────────────────────────────────


def extract_audio_segment(
    audio: "str | AudioSegment",
    start_ms: int,
    end_ms: int,
    output_path: str,
) -> str:
    """
    Extract a time range from audio and save as WAV.

    Args:
        audio: A pre-loaded :class:`~pydub.AudioSegment` **or** a
            file path (``str``).  Passing an ``AudioSegment`` avoids
            reloading the full audio from disk for every group.
        start_ms: Start of the segment in milliseconds.
        end_ms: End of the segment in milliseconds.
        output_path: Where to save the extracted WAV.

    Returns:
        *output_path*.
    """
    if isinstance(audio, str):
        audio = AudioSegment.from_file(audio)
    segment = audio[start_ms:end_ms]
    segment.export(output_path, format="wav")
    return output_path


# ── Frame directory resolution ────────────────────────────────────────


def resolve_frame_dirs_for_group(
    frame_dirs: list[str],
    group_index: int,
    group: list[dict],
    total_groups: int,
) -> list[str]:
    """
    Determine which frame directories correspond to a rakat group.

    Handles two conventions:

    1. **One dir per rakat set** — ``len(frame_dirs) == total_groups``
    2. **One dir per rakat** — ``len(frame_dirs) == total rakats``

    Args:
        frame_dirs: All frame directories returned by ``render_all_frames``.
        group_index: 0-based index of the current group.
        group: List of rakat boundary dicts in this group.
        total_groups: Total number of groups.

    Returns:
        List of frame directory paths for this group.
    """
    if len(frame_dirs) == total_groups:
        # One directory per video
        return [frame_dirs[group_index]]

    # One directory per rakat — map by rakat number
    dirs = []
    for b in group:
        rakat_idx = b["rakat"] - 1  # 0-based
        if rakat_idx < len(frame_dirs):
            dirs.append(frame_dirs[rakat_idx])
    return dirs


def merge_frame_dirs(
    frame_dirs: list[str],
    work_dir: str,
    group_index: int,
) -> str:
    """
    Combine multiple frame directories into one with sequential numbering.

    If only one directory is provided, it is returned directly (no copy).
    Otherwise, frames from all directories are linked/copied into a
    merged directory with continuous ``frame_XXXXXX`` numbering.

    Args:
        frame_dirs: Frame directories to merge.
        work_dir: Temporary working directory for the merged output.
        group_index: Used to name the merged directory.

    Returns:
        Path to the (possibly merged) frame directory.
    """
    if len(frame_dirs) == 1:
        return frame_dirs[0]

    merged_dir = os.path.join(work_dir, f"merged_frames_{group_index:02d}")
    os.makedirs(merged_dir, exist_ok=True)

    frame_counter = 0
    for fdir in frame_dirs:
        frames = sorted(
            f for f in os.listdir(fdir)
            if f.startswith("frame_") and f.endswith((".png", ".jpg"))
        )
        for frame_name in frames:
            src = os.path.abspath(os.path.join(fdir, frame_name))
            ext = os.path.splitext(frame_name)[1]
            dst = os.path.join(merged_dir, f"frame_{frame_counter:06d}{ext}")
            if not os.path.exists(dst):
                try:
                    os.symlink(src, dst)
                except OSError:
                    try:
                        os.link(src, dst)
                    except OSError:
                        shutil.copy2(src, dst)
            frame_counter += 1

    return merged_dir


# ── Cleanup ───────────────────────────────────────────────────────────


def cleanup_work_dir(work_dir: str) -> None:
    """Remove the temporary working directory used during composition."""
    try:
        shutil.rmtree(work_dir)
    except OSError as e:
        logger.warning("Could not clean up temp dir %s: %s", work_dir, e)


# ── Main entry point ─────────────────────────────────────────────────


def compose_videos(
    config: dict,
    frame_dirs: list[str],
    processed_audio: "str | AudioSegment",
    rakat_boundaries: list[dict],
) -> list[str]:
    """
    Main entry point for Stage 5.  Called by ``pipeline.py``.

    Composes rendered frames and processed audio into final MP4 videos,
    one per rakat set (typically 2-rakat pairs → 5 videos for 10 rakats).

    Args:
        config: Full pipeline config dict.
        frame_dirs: Frame directory paths from ``render_all_frames()``.
        processed_audio: A pre-loaded :class:`~pydub.AudioSegment` or
            a file path (``str``).  Passing an ``AudioSegment`` avoids
            reloading the full audio from disk for every rakat group.
        rakat_boundaries: Rakat boundary dicts from ``detect_rakat_boundaries()``.

    Returns:
        List of output MP4 file paths.
    """
    output_cfg = config.get("output", {})
    output_dir = output_cfg.get("directory", "output/")
    filename_pattern = output_cfg.get(
        "filename_pattern", "taraweeh_rakat_{start:02d}-{end:02d}.mp4"
    )
    rakat_per_video = config.get("rakat_per_video", 2)
    fps = config.get("visuals", {}).get("fps", 30)

    os.makedirs(output_dir, exist_ok=True)

    # Ensure we have an AudioSegment in memory (load once if path given)
    if isinstance(processed_audio, str):
        print(f"  Loading audio: {processed_audio}")
        processed_audio = AudioSegment.from_file(processed_audio)

    groups = group_rakats(rakat_boundaries, rakat_per_video)
    print(f"  Composing {len(groups)} videos ({rakat_per_video} rakats each)")

    work_dir = os.path.join(output_dir, "_compose_temp")
    os.makedirs(work_dir, exist_ok=True)

    output_files = []

    try:
        for i, group in enumerate(groups):
            start_rakat = group[0]["rakat"]
            end_rakat = group[-1]["rakat"]

            output_name = filename_pattern.format(start=start_rakat, end=end_rakat)
            output_path = os.path.join(output_dir, output_name)

            print(f"  [{i + 1}/{len(groups)}] Rakat {start_rakat}\u2013{end_rakat}: {output_name}")

            # Audio range for this group
            audio_start_ms = group[0]["start_ms"]
            audio_end_ms = group[-1]["end_ms"]

            audio_seg_path = os.path.join(
                work_dir, f"audio_{start_rakat:02d}-{end_rakat:02d}.wav"
            )
            extract_audio_segment(
                processed_audio, audio_start_ms, audio_end_ms, audio_seg_path
            )
            duration_s = (audio_end_ms - audio_start_ms) / 1000
            print(f"    Audio: {audio_start_ms}ms\u2013{audio_end_ms}ms ({duration_s:.1f}s)")

            # Resolve and merge frame directories
            group_frame_dirs = resolve_frame_dirs_for_group(
                frame_dirs, i, group, len(groups)
            )
            merged_dir = merge_frame_dirs(group_frame_dirs, work_dir, i)

            # Build frame list
            frame_list_path = os.path.join(
                work_dir, f"frames_{start_rakat:02d}-{end_rakat:02d}.txt"
            )
            build_frame_list_file(merged_dir, fps=fps, output_path=frame_list_path)

            frame_count = sum(
                1 for f in os.listdir(merged_dir)
                if f.startswith("frame_") and f.endswith((".png", ".jpg"))
            )
            print(f"    Frames: {frame_count} ({frame_count / fps:.1f}s at {fps}fps)")

            # Compose video
            background = config.get("visuals", {}).get("background", {})
            run_ffmpeg_compose(
                frame_list_path, audio_seg_path, output_path, config,
                background=background,
            )

            output_files.append(output_path)
            print(f"    \u2192 {output_path}")

    finally:
        cleanup_work_dir(work_dir)

    return output_files


def compose_videos_pipe(
    config: dict,
    clean_timeline: dict,
    theme: dict,
    processed_audio: "str | AudioSegment",
    rakat_boundaries: list[dict],
) -> list[str]:
    """Render frames and pipe directly to FFmpeg — no disk I/O for frames.

    Combines Stage 4 (frame rendering) and Stage 5 (video composition)
    into a single pass per rakat group.  Each frame is rendered in
    memory and piped as raw bytes to FFmpeg's stdin.

    Activate via ``visuals.render_mode: "pipe"`` in config.

    Args:
        config: Full pipeline config dict.
        clean_timeline: Dict with ``"ayahs"`` key from Stage 3.
        theme: Loaded theme dict.
        processed_audio: Pre-loaded :class:`~pydub.AudioSegment` or
            file path.
        rakat_boundaries: Rakat boundary dicts.

    Returns:
        List of output MP4 file paths.
    """
    from qvp.visuals.frame_renderer import (
        _group_ayahs_into_rakat_sets,
        generate_rakat_set_frames,
    )

    output_cfg = config.get("output", {})
    output_dir = output_cfg.get("directory", "output/")
    filename_pattern = output_cfg.get(
        "filename_pattern", "taraweeh_rakat_{start:02d}-{end:02d}.mp4"
    )
    visuals_cfg = config.get("visuals", {})
    rakat_per_video = config.get("rakat_per_video", 2)
    fps = visuals_cfg.get("fps", 30)
    ms_per_frame = 1000.0 / fps
    resolution = visuals_cfg.get("resolution", [1920, 1080])
    width, height = resolution[0], resolution[1]

    trans_cfg = visuals_cfg.get("transitions", {})
    ameen_style = config.get("ameen", {}).get("style", "card")

    os.makedirs(output_dir, exist_ok=True)

    if isinstance(processed_audio, str):
        print(f"  Loading audio: {processed_audio}")
        processed_audio = AudioSegment.from_file(processed_audio)

    ayahs = clean_timeline.get("ayahs", [])
    if not ayahs:
        print("  No ayahs in timeline -- nothing to render")
        return []

    rakat_groups_timeline = _group_ayahs_into_rakat_sets(
        ayahs, rakat_per_video, rakat_boundaries,
    )
    rakat_groups_boundary = group_rakats(rakat_boundaries, rakat_per_video)
    total_ayah_count = len(ayahs)
    global_ayah_idx = 0

    print(
        f"  Pipe mode: rendering + composing {len(rakat_groups_boundary)} videos "
        f"({rakat_per_video} rakats each, {fps}fps)"
    )

    work_dir = os.path.join(output_dir, "_compose_temp")
    os.makedirs(work_dir, exist_ok=True)

    output_files = []
    background = visuals_cfg.get("background", {})

    try:
        for i, boundary_group in enumerate(rakat_groups_boundary):
            start_rakat = boundary_group[0]["rakat"]
            end_rakat = boundary_group[-1]["rakat"]

            output_name = filename_pattern.format(start=start_rakat, end=end_rakat)
            output_path = os.path.join(output_dir, output_name)

            print(f"  [{i + 1}/{len(rakat_groups_boundary)}] Rakat {start_rakat}\u2013{end_rakat}: {output_name}")

            # Extract audio segment
            audio_start_ms = boundary_group[0]["start_ms"]
            audio_end_ms = boundary_group[-1]["end_ms"]
            audio_seg_path = os.path.join(
                work_dir, f"audio_{start_rakat:02d}-{end_rakat:02d}.wav"
            )
            extract_audio_segment(
                processed_audio, audio_start_ms, audio_end_ms, audio_seg_path
            )
            duration_s = (audio_end_ms - audio_start_ms) / 1000
            print(f"    Audio: {duration_s:.1f}s")

            # Get ayahs for this rakat group from the timeline grouping
            if i < len(rakat_groups_timeline):
                _, group_ayahs = rakat_groups_timeline[i]
            else:
                group_ayahs = []

            # Generate frames and pipe to FFmpeg
            frame_gen = generate_rakat_set_frames(
                group_ayahs, fps, ms_per_frame, theme, trans_cfg,
                ameen_style, global_ayah_idx, total_ayah_count,
                config=config,
            )

            run_ffmpeg_pipe_compose(
                frame_gen, audio_seg_path, output_path, config,
                width=width, height=height, background=background,
            )

            global_ayah_idx += len(group_ayahs)
            output_files.append(output_path)
            print(f"    -> {output_path}")

    finally:
        cleanup_work_dir(work_dir)

    return output_files
