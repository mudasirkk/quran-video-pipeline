"""Alpha-video encoding and montage assembly.

Streams RGBA frames straight into ffmpeg (no frame folders on disk) and
muxes the recitation audio, producing a true-alpha overlay.  Two codecs:

* **ProRes 4444** (``.mov``, ``yuva444p10le``) — Premiere / FCP / DaVinci /
  CapCut.  The recommended default.
* **VP9 alpha** (``.webm``, ``yuva420p``) — web / lightweight.

The montage cuts on :class:`RecitationRun` objects, so only recited
portions appear and continuous recitation is never chopped mid-flow.
"""

from __future__ import annotations

import os
import shutil
import subprocess

from qvp.overlay.render import RenderOptions, frame_bytes, render_ayah_frame
from qvp.overlay.spans import RecitationRun

# ---- ffmpeg command building (pure, unit-testable) --------------------

CODECS = {
    # container : (ffmpeg video args)
    "mov": ["-c:v", "prores_ks", "-profile:v", "4444", "-pix_fmt", "yuva444p10le"],
    "webm": ["-c:v", "libvpx-vp9", "-pix_fmt", "yuva420p", "-auto-alt-ref", "0"],
}


def build_ffmpeg_cmd(
    out_path: str,
    width: int,
    height: int,
    fps: int,
    audio_path: str | None = None,
    *,
    ffmpeg: str = "ffmpeg",
) -> list[str]:
    """Build the ffmpeg command that reads raw RGBA frames from stdin.

    Args:
        out_path: output file; extension (``.mov``/``.webm``) selects the codec.
        width, height, fps: frame geometry.
        audio_path: optional recitation audio to mux; omitted → silent overlay.
        ffmpeg: ffmpeg executable.

    Returns:
        The argv list (frames are fed via stdin as ``-pix_fmt rgba``).
    """
    ext = os.path.splitext(out_path)[1].lstrip(".").lower()
    if ext not in CODECS:
        raise ValueError(
            f"Unsupported alpha container '.{ext}'. Use one of: "
            + ", ".join(f".{e}" for e in CODECS)
        )

    cmd = [
        ffmpeg,
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgba",
        "-s",
        f"{width}x{height}",
        "-r",
        str(fps),
        "-i",
        "-",
    ]
    if audio_path:
        cmd += ["-i", audio_path, "-c:a", "aac", "-b:a", "192k", "-shortest"]
    cmd += CODECS[ext]
    cmd += [out_path]
    return cmd


# ---- Frame generation for a montage -----------------------------------


def iter_run_frames(
    run: RecitationRun,
    fps: int,
    opts: RenderOptions,
    translations: dict[str, str] | None = None,
):
    """Yield RGBA frame bytes for one run, time-collapsed to start at 0.

    The run's absolute timeline is shifted so the montage is gap-free: a
    frame's lookup time is ``run.start_ms + offset``, but output position is
    contiguous from the previous run.
    """
    translations = translations or {}
    n_frames = max(1, round(run.duration_ms / 1000 * fps))
    spans = run.spans
    si = 0
    for f in range(n_frames):
        t_ms = run.start_ms + int(f / fps * 1000)
        # Advance to the span covering t_ms (spans are time-ordered).
        while si + 1 < len(spans) and t_ms >= spans[si + 1].start_ms:
            si += 1
        span = spans[si]
        tr = translations.get(span.ref, "")
        yield frame_bytes(render_ayah_frame(span, t_ms, opts, translation=tr))


# ---- Driving ffmpeg ----------------------------------------------------


def check_ffmpeg(ffmpeg: str = "ffmpeg") -> str:
    """Return the resolved ffmpeg path or raise FileNotFoundError."""
    path = shutil.which(ffmpeg)
    if path is None:
        raise FileNotFoundError(
            "ffmpeg not found on PATH. Install it (e.g. `pip install "
            "ffmpeg-downloader && ffdl install`) or add it to PATH."
        )
    return path


def encode_overlay(
    runs: list[RecitationRun],
    out_path: str,
    *,
    fps: int = 30,
    opts: RenderOptions | None = None,
    audio_path: str | None = None,
    translations: dict[str, str] | None = None,
    ffmpeg: str = "ffmpeg",
) -> str:
    """Render all runs and encode a single alpha overlay file.

    Frames are streamed to ffmpeg's stdin; nothing hits disk except the
    output.  ``audio_path`` should already be the *trimmed* recitation audio
    (montage of runs) so it lines up with the frames.

    Returns the output path.
    """
    opts = opts or RenderOptions()
    check_ffmpeg(ffmpeg)
    cmd = build_ffmpeg_cmd(
        out_path, opts.width, opts.height, fps, audio_path, ffmpeg=ffmpeg
    )
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        for run in runs:
            for fb in iter_run_frames(run, fps, opts, translations):
                proc.stdin.write(fb)
    finally:
        proc.stdin.close()
        rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg exited with code {rc}")
    return out_path
