"""
Stage 5: FFmpeg Runner

Builds and executes FFmpeg commands to combine frame sequences with
audio into final MP4 video files.

Handles:
- Frame list file generation (concat demuxer format)
- FFmpeg command construction from config
- Subprocess execution with error reporting
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import tempfile

logger = logging.getLogger(__name__)


def _find_ffmpeg_winget() -> str | None:
    """Search WinGet package directories for ffmpeg on Windows."""
    if os.name != "nt":
        return None
    winget_pkgs = os.path.join(
        os.environ.get("LOCALAPPDATA", ""), "Microsoft", "WinGet", "Packages",
    )
    if not os.path.isdir(winget_pkgs):
        return None
    for root, _dirs, files in os.walk(winget_pkgs):
        if "ffmpeg.exe" in files:
            return os.path.join(root, "ffmpeg.exe")
    return None


def check_ffmpeg() -> str:
    """
    Verify that ffmpeg is available on PATH and actually runs.

    Returns:
        Path to the ffmpeg executable.

    Raises:
        FileNotFoundError: If ffmpeg is not installed or not on PATH.
        RuntimeError: If ffmpeg is found but fails to execute (e.g. missing DLLs).
    """
    ffmpeg_path = shutil.which("ffmpeg")

    # Fallback: check WinGet package directory (common on Windows after
    # `winget install Gyan.FFmpeg` when the PATH hasn't been refreshed).
    if ffmpeg_path is None:
        ffmpeg_path = _find_ffmpeg_winget()

    if ffmpeg_path is None:
        raise FileNotFoundError(
            "ffmpeg not found in PATH. Install it from https://ffmpeg.org/download.html"
        )

    # Verify the binary actually runs (catches DLL-not-found errors).
    try:
        result = subprocess.run(
            [ffmpeg_path, "-version"],
            capture_output=True,
            text=True,
            timeout=15,
        )
        if result.returncode != 0:
            raise RuntimeError(
                f"FFmpeg found at {ffmpeg_path} but exited with code "
                f"{result.returncode}. stderr: {result.stderr}"
            )
    except OSError as exc:
        # 0xC0000135 = STATUS_DLL_NOT_FOUND (3221225781 unsigned)
        raise RuntimeError(
            f"FFmpeg found at {ffmpeg_path} but failed to run - DLL "
            f"dependencies may be missing. Delete ffmpeg.exe and re-run "
            f"setup to download the static build. ({exc})"
        ) from exc

    return ffmpeg_path


def build_frame_list_file(
    frame_dir: str,
    fps: int = 30,
    output_path: str | None = None,
) -> str:
    """
    Build a concat demuxer file listing all frames in a directory.

    Frames must be named ``frame_XXXXXX.png`` or ``frame_XXXXXX.jpg``
    (zero-padded 6 digits).  The generated file uses the FFmpeg concat
    demuxer format::

        file '/path/to/frame_000000.jpg'
        duration 0.033333
        file '/path/to/frame_000001.jpg'
        duration 0.033333
        ...
        file '/path/to/frame_000999.jpg'

    The last entry is repeated without a duration line, which is required
    by the concat demuxer to avoid cutting off the final frame.

    Args:
        frame_dir: Directory containing ``frame_*.png`` or ``frame_*.jpg``
            files.
        fps: Frame rate (determines duration per frame).
        output_path: Where to write the list file.  Uses a temp file
            if *None*.

    Returns:
        Path to the generated frame list file.

    Raises:
        ValueError: If no matching frame files are found.
    """
    frames = sorted(
        f for f in os.listdir(frame_dir)
        if f.startswith("frame_") and f.endswith((".png", ".jpg"))
    )

    if not frames:
        raise ValueError(f"No frame_*.png or frame_*.jpg files found in {frame_dir}")

    duration = 1.0 / fps

    if output_path is None:
        fd, output_path = tempfile.mkstemp(suffix=".txt", prefix="framelist_")
        os.close(fd)

    with open(output_path, "w", encoding="utf-8") as f:
        for frame_name in frames:
            # Use forward slashes for cross-platform FFmpeg compatibility
            frame_path = os.path.join(
                os.path.abspath(frame_dir), frame_name
            ).replace("\\", "/")
            f.write(f"file '{frame_path}'\n")
            f.write(f"duration {duration:.6f}\n")

        # Repeat last file without duration (concat demuxer requirement)
        last_path = os.path.join(
            os.path.abspath(frame_dir), frames[-1]
        ).replace("\\", "/")
        f.write(f"file '{last_path}'\n")

    return output_path


def run_ffmpeg_pipe_compose(
    frame_generator,
    audio_file: str,
    output_file: str,
    config: dict,
    width: int = 1920,
    height: int = 1080,
    background: dict | None = None,
) -> str:
    """Compose a video by piping raw frames from a generator to FFmpeg.

    Instead of reading frames from disk, each PIL Image is converted to
    raw bytes and written to FFmpeg's stdin.  This eliminates all
    intermediate disk I/O for frames.

    Args:
        frame_generator: Iterable of :class:`~PIL.Image.Image` objects
            (RGB mode, ``width`` x ``height``).
        audio_file: Path to audio file (WAV).
        output_file: Path for the output MP4.
        config: Full pipeline config dict.
        width: Frame width in pixels.
        height: Frame height in pixels.
        background: Optional background config dict.

    Returns:
        *output_file* on success.
    """
    ffmpeg_path = check_ffmpeg()

    output_cfg = config.get("output", {})
    visuals_cfg = config.get("visuals", {})
    fps = visuals_cfg.get("fps", 30)

    use_video_bg = background and background.get("type") == "video"

    if use_video_bg:
        bg_path = background["path"]
        pix_fmt_in = "rgba"
        cmd = [
            ffmpeg_path,
            "-stream_loop", "-1",
            "-i", bg_path,
            "-f", "rawvideo", "-pix_fmt", pix_fmt_in,
            "-s", f"{width}x{height}", "-r", str(fps),
            "-i", "pipe:0",
            "-i", audio_file,
            "-filter_complex",
            (
                "[0:v]scale=1920:1080:force_original_aspect_ratio=decrease,"
                "pad=1920:1080:(ow-iw)/2:(oh-ih)/2[bg];"
                "[bg][1:v]overlay=0:0:shortest=1[out]"
            ),
            "-map", "[out]",
            "-map", "2:a",
            "-r", str(fps),
            "-c:v", output_cfg.get("video_codec", "libx264"),
            "-preset", output_cfg.get("video_preset", "medium"),
            "-crf", str(output_cfg.get("video_crf", 18)),
            "-pix_fmt", "yuv420p",
            "-c:a", output_cfg.get("audio_codec", "aac"),
            "-b:a", output_cfg.get("audio_bitrate", "192k"),
            "-movflags", "+faststart",
            "-shortest",
            "-y",
            output_file,
        ]
    else:
        pix_fmt_in = "rgb24"
        cmd = [
            ffmpeg_path,
            "-f", "rawvideo", "-pix_fmt", pix_fmt_in,
            "-s", f"{width}x{height}", "-r", str(fps),
            "-i", "pipe:0",
            "-i", audio_file,
            "-c:v", output_cfg.get("video_codec", "libx264"),
            "-preset", output_cfg.get("video_preset", "medium"),
            "-crf", str(output_cfg.get("video_crf", 18)),
            "-b:v", output_cfg.get("video_bitrate", "4000k"),
            "-c:a", output_cfg.get("audio_codec", "aac"),
            "-b:a", output_cfg.get("audio_bitrate", "192k"),
            "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            "-shortest",
            "-y",
            output_file,
        ]

    logger.info("Running FFmpeg pipe: %s", " ".join(cmd))

    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    try:
        frame_count = 0
        target_mode = "RGBA" if use_video_bg else "RGB"
        for frame in frame_generator:
            if frame.mode != target_mode:
                frame = frame.convert(target_mode)
            proc.stdin.write(frame.tobytes())
            frame_count += 1
    except BrokenPipeError:
        pass
    finally:
        if proc.stdin:
            proc.stdin.close()

    _, stderr = proc.communicate()
    if proc.returncode != 0:
        logger.error("FFmpeg stderr:\n%s", stderr.decode(errors="replace"))
        raise RuntimeError(
            f"FFmpeg pipe failed (exit code {proc.returncode}):\n"
            f"{stderr.decode(errors='replace')}"
        )

    if not os.path.isfile(output_file):
        raise RuntimeError(f"FFmpeg did not produce output file: {output_file}")

    file_size_mb = os.path.getsize(output_file) / (1024 * 1024)
    logger.info(
        "Output: %s (%.1f MB, %d frames piped)", output_file, file_size_mb, frame_count
    )
    print(f"    Piped {frame_count} frames -> {file_size_mb:.1f} MB")

    return output_file


def run_ffmpeg_compose(
    frame_list_file: str,
    audio_file: str,
    output_file: str,
    config: dict,
    background: dict | None = None,
) -> str:
    """
    Execute FFmpeg to compose frames + audio into a video.

    Constructs and runs an FFmpeg command that:

    1. Reads frames via the concat demuxer (``-f concat``)
    2. Reads the audio track
    3. Encodes video with H.264 (configurable codec/preset/CRF)
    4. Encodes audio with AAC (configurable bitrate)
    5. Writes an MP4 with ``faststart`` for streaming

    When *background* has ``type == "video"``, the overlay frames (PNGs
    with alpha) are composited on top of the looping background video.
    For ``type == "image"`` or ``type == "theme"`` (or *None*), the
    standard concat-demuxer pipeline is used — the image background is
    already baked into the rendered frames.

    Args:
        frame_list_file: Path to concat demuxer text file.
        audio_file: Path to audio file (WAV).
        output_file: Path for the output MP4.
        config: Full pipeline config dict — reads ``output`` and
            ``visuals`` sections for codec/quality settings.
        background: Optional background config dict with at least a
            ``type`` key (``"video"``, ``"image"``, or ``"theme"``).
            For ``type == "video"`` a ``path`` key is also required.

    Returns:
        *output_file* on success.

    Raises:
        FileNotFoundError: If ffmpeg is not available.
        RuntimeError: If FFmpeg exits with a non-zero code.
    """
    ffmpeg_path = check_ffmpeg()

    output_cfg = config.get("output", {})
    visuals_cfg = config.get("visuals", {})
    fps = visuals_cfg.get("fps", 30)

    if background and background.get("type") == "video":
        # Overlay transparent PNG frames on top of a looping background video
        bg_path = background["path"]
        cmd = [
            ffmpeg_path,
            "-stream_loop", "-1",           # Loop background video if shorter than audio
            "-i", bg_path,                  # Input 0: background video
            "-f", "concat", "-safe", "0",
            "-i", frame_list_file,          # Input 1: ayah overlay frames (PNG with alpha)
            "-i", audio_file,               # Input 2: audio
            "-filter_complex",
            (
                "[0:v]scale=1920:1080:force_original_aspect_ratio=decrease,"
                "pad=1920:1080:(ow-iw)/2:(oh-ih)/2[bg];"
                "[bg][1:v]overlay=0:0:shortest=1[out]"
            ),
            "-map", "[out]",
            "-map", "2:a",
            "-r", str(fps),
            "-c:v", output_cfg.get("video_codec", "libx264"),
            "-preset", output_cfg.get("video_preset", "medium"),
            "-crf", str(output_cfg.get("video_crf", 18)),
            "-pix_fmt", "yuv420p",
            "-c:a", output_cfg.get("audio_codec", "aac"),
            "-b:a", output_cfg.get("audio_bitrate", "192k"),
            "-movflags", "+faststart",
            "-shortest",
            "-y",
            output_file,
        ]
    else:
        # Default path: image/theme background already baked into frames,
        # or no background specified — use standard concat demuxer pipeline
        cmd = [
            ffmpeg_path,
            "-f", "concat",
            "-safe", "0",
            "-i", frame_list_file,
            "-i", audio_file,
            "-r", str(fps),
            "-c:v", output_cfg.get("video_codec", "libx264"),
            "-preset", output_cfg.get("video_preset", "medium"),
            "-crf", str(output_cfg.get("video_crf", 18)),
            "-b:v", output_cfg.get("video_bitrate", "4000k"),
            "-c:a", output_cfg.get("audio_codec", "aac"),
            "-b:a", output_cfg.get("audio_bitrate", "192k"),
            "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            "-shortest",
            "-y",
            output_file,
        ]

    logger.info("Running FFmpeg: %s", " ".join(cmd))

    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
    )

    if result.returncode != 0:
        logger.error("FFmpeg stderr:\n%s", result.stderr)
        raise RuntimeError(
            f"FFmpeg failed (exit code {result.returncode}):\n{result.stderr}"
        )

    if not os.path.isfile(output_file):
        raise RuntimeError(f"FFmpeg did not produce output file: {output_file}")

    file_size_mb = os.path.getsize(output_file) / (1024 * 1024)
    logger.info("Output: %s (%.1f MB)", output_file, file_size_mb)

    return output_file
