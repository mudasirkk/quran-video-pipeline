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

import contextlib
import os
import shutil
import subprocess
import threading

from PIL import Image

from qvp.overlay.render import RenderOptions, frame_bytes, render_ayah_frame
from qvp.overlay.spans import RecitationRun

# ---- ffmpeg command building (pure, unit-testable) --------------------

CODECS = {
    # container : (ffmpeg video args, audio codec)
    # WebM only muxes Vorbis/Opus audio, so the audio codec is per-container.
    "mov": (
        ["-c:v", "prores_ks", "-profile:v", "4444", "-pix_fmt", "yuva444p10le"],
        "aac",
    ),
    "webm": (
        ["-c:v", "libvpx-vp9", "-pix_fmt", "yuva420p", "-auto-alt-ref", "0"],
        "libopus",
    ),
}

# How many trailing ffmpeg stderr lines to include in error messages.
STDERR_TAIL_LINES = 30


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
    video_args, audio_codec = CODECS[ext]
    if audio_path:
        cmd += ["-i", audio_path, "-c:a", audio_codec, "-b:a", "192k", "-shortest"]
    cmd += video_args
    cmd += [out_path]
    return cmd


# ---- Frame generation for a montage -----------------------------------


def iter_run_frames(
    run: RecitationRun,
    fps: int,
    opts: RenderOptions,
    translations: dict[str, str] | None = None,
    *,
    frames_before: int = 0,
    montage_ms_before: int = 0,
):
    """Yield RGBA frame bytes for one run, time-collapsed to start at 0.

    The run's absolute timeline is shifted so the montage is gap-free: a
    frame's lookup time is ``run.start_ms + offset``, but output position is
    contiguous from the previous run.

    ``frames_before`` / ``montage_ms_before`` carry the cumulative frame and
    millisecond totals of the runs already emitted, so the frame count is
    derived from the *cumulative* montage timeline: after every run the total
    is ``round(cumulative_ms * fps / 1000)`` and per-run rounding error never
    accumulates into A/V drift, no matter how many runs the montage has.
    """
    translations = translations or {}
    end_total_ms = montage_ms_before + run.duration_ms
    n_frames = max(0, round(end_total_ms * fps / 1000) - frames_before)
    # Degenerate spans (start_ms >= end_ms) can never cover a frame; skip
    # them so they don't swallow frames belonging to a real neighbour.
    spans = [s for s in run.spans if s.end_ms > s.start_ms]
    if not spans:
        blank = frame_bytes(Image.new("RGBA", (opts.width, opts.height), (0, 0, 0, 0)))
        for _ in range(n_frames):
            yield blank
        return
    si = 0
    max_offset_ms = max(run.duration_ms - 1, 0)
    for f in range(n_frames):
        # Montage-clock time of this frame, mapped into the run (clamped so
        # cumulative rounding can't sample just outside the run's window).
        offset_ms = int((frames_before + f) / fps * 1000) - montage_ms_before
        t_ms = run.start_ms + min(max(offset_ms, 0), max_offset_ms)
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
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None and proc.stderr is not None

    # Drain stderr on a thread so a chatty ffmpeg can't fill the pipe and
    # deadlock against our frame writes.
    stderr_chunks: list[bytes] = []
    drain = threading.Thread(
        target=lambda: stderr_chunks.append(proc.stderr.read()), daemon=True
    )
    drain.start()

    write_error: OSError | None = None
    frames_done = 0
    montage_ms = 0
    try:
        for run in runs:
            for fb in iter_run_frames(
                run,
                fps,
                opts,
                translations,
                frames_before=frames_done,
                montage_ms_before=montage_ms,
            ):
                proc.stdin.write(fb)
                frames_done += 1
            montage_ms += run.duration_ms
    except OSError as e:  # BrokenPipeError: ffmpeg died early — report below.
        write_error = e
    finally:
        # close() can itself raise on an already-dead ffmpeg; the real
        # error is reported below.
        with contextlib.suppress(OSError):
            proc.stdin.close()
        drain.join()
        rc = proc.wait()
    if rc != 0 or write_error is not None:
        stderr_text = b"".join(stderr_chunks).decode("utf-8", errors="replace")
        tail = "\n".join(stderr_text.splitlines()[-STDERR_TAIL_LINES:])
        raise RuntimeError(
            f"ffmpeg exited with code {rc}.\n--- ffmpeg stderr (tail) ---\n{tail}"
        ) from write_error
    return out_path
