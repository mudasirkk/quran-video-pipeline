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

from PIL import Image

from qvp.overlay.render import (
    RenderOptions,
    _ayah_alpha,
    fade,
    frame_bytes,
    render_ayah_layer,
)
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
    """Yield RGBA frame bytes for one run, time-collapsed to start at 0."""
    yield from iter_montage_frames([run], fps, opts, translations)


def montage_times(runs: list[RecitationRun], fps: int):
    """Yield ``(run, source_ms)`` for every output frame of the montage.

    Frames are placed on one global output clock (frame ``k`` at
    ``k / fps``) and mapped back to the source recording.  Rounding each
    run's frame count separately would let picture and sound drift apart
    by up to half a frame per run -- noticeable after dozens of runs.
    """
    total_ms = sum(r.duration_ms for r in runs)
    n_frames = round(total_ms * fps / 1000)
    ri, run_out_start = 0, 0.0
    for k in range(n_frames):
        tau = k * 1000 / fps
        while ri < len(runs) - 1 and tau >= run_out_start + runs[ri].duration_ms:
            run_out_start += runs[ri].duration_ms
            ri += 1
        run = runs[ri]
        yield run, run.start_ms + int(tau - run_out_start)


def iter_montage_frames(
    runs: list[RecitationRun],
    fps: int,
    opts: RenderOptions,
    translations: dict[str, str] | None = None,
):
    """Yield RGBA frame bytes for the whole montage (all runs, in order)."""
    translations = translations or {}
    blank = frame_bytes(Image.new("RGBA", (opts.width, opts.height), (0, 0, 0, 0)))
    full: dict[int, bytes] = {}  # id(span) -> bytes of its fully opaque frame
    cur_run, si = None, 0
    for run, t_ms in montage_times(runs, fps):
        if run is not cur_run:
            cur_run, si = run, 0
        spans = run.spans
        while si + 1 < len(spans) and t_ms >= spans[si + 1].start_ms:
            si += 1
        span = spans[si]
        alpha = _ayah_alpha(span, t_ms, opts.fade_ms)
        if alpha <= 0:
            yield blank
            continue
        tr = translations.get(span.ref, "")
        if alpha >= 1:
            if id(span) not in full:
                full = {id(span): frame_bytes(render_ayah_layer(span, opts, tr))}
            yield full[id(span)]
        else:
            yield frame_bytes(fade(render_ayah_layer(span, opts, tr), alpha))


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
        for fb in iter_montage_frames(runs, fps, opts, translations):
            proc.stdin.write(fb)
    finally:
        proc.stdin.close()
        rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg exited with code {rc}")
    return out_path
