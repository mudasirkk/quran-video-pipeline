"""Video encoding and montage assembly.

Streams RGBA frames straight into ffmpeg (no frame folders on disk) and
muxes the recitation audio.  Without a background the result is a
true-alpha overlay:

* **ProRes 4444** (``.mov``, ``yuva444p10le``) — Premiere / FCP / DaVinci /
  CapCut.  The recommended default.
* **VP9 alpha** (``.webm``, ``yuva420p``) — web / lightweight.

With a background (see :mod:`qvp.overlay.backgrounds`) ffmpeg composites
the text over it and writes an ordinary **H.264** ``.mp4``.

The montage cuts on :class:`RecitationRun` objects, so only recited
portions appear and continuous recitation is never chopped mid-flow.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor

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
    # Realtime VP9: ~5x faster than the default "good" deadline and visually
    # the same on mostly-still text (alpha needs -auto-alt-ref 0).
    "webm": [
        "-c:v",
        "libvpx-vp9",
        "-pix_fmt",
        "yuva420p",
        "-auto-alt-ref",
        "0",
        "-deadline",
        "realtime",
        "-cpu-used",
        "8",
        "-row-mt",
        "1",
        "-b:v",
        "2M",
    ],
}


# x264 "veryfast": 25% faster than "medium" over an animated background and
# visually the same at CRF 18 (SSIM 0.994 on a real montage).
OPAQUE_CODECS = {
    "mp4": [
        "-c:v",
        "libx264",
        "-crf",
        "18",
        "-preset",
        "veryfast",
        "-movflags",
        "+faststart",
    ],
    "mov": ["-c:v", "libx264", "-crf", "18", "-preset", "veryfast"],
    "mkv": ["-c:v", "libx264", "-crf", "18", "-preset", "veryfast"],
    "webm": ["-c:v", "libvpx-vp9", "-crf", "30", "-b:v", "0"],
}


def audio_args(ext: str) -> list[str]:
    """Audio codec for a container: WebM only takes Opus / Vorbis."""
    if ext.lstrip(".").lower() == "webm":
        return ["-c:a", "libopus", "-b:a", "128k"]
    return ["-c:a", "aac", "-b:a", "192k"]


def build_ffmpeg_cmd(
    out_path: str,
    width: int,
    height: int,
    fps: int,
    audio_path: str | None = None,
    *,
    ffmpeg: str = "ffmpeg",
    background=None,
    start_frame: int = 0,
) -> list[str]:
    """Build the ffmpeg command that reads raw RGBA frames from stdin.

    Args:
        out_path: output file; extension (``.mov``/``.webm``) selects the codec.
        width, height, fps: frame geometry.
        audio_path: optional recitation audio to mux; omitted → silent overlay.
        ffmpeg: ffmpeg executable.
        start_frame: first frame's index in the whole video (a chunk of a
            parallel render), so an animated background carries on.

    Returns:
        The argv list (frames are fed via stdin as ``-pix_fmt rgba``).
    """
    ext = os.path.splitext(out_path)[1].lstrip(".").lower()
    if background is not None and background.enabled:
        return _background_cmd(
            out_path,
            ext,
            width,
            height,
            fps,
            audio_path,
            ffmpeg,
            background,
            start_frame,
        )
    if ext == "mp4":
        raise ValueError(
            "An .mp4 has no transparency: choose a background, or write a "
            ".mov / .webm overlay."
        )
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
        cmd += ["-i", audio_path, *audio_args(ext), "-shortest"]
    cmd += CODECS[ext]
    cmd += [out_path]
    return cmd


def _background_cmd(
    out_path, ext, width, height, fps, audio_path, ffmpeg, background, start_frame=0
):
    from qvp.overlay.backgrounds import composite_filter, input_args

    if ext not in OPAQUE_CODECS:
        raise ValueError(
            f"Unsupported container '.{ext}' for a video with a background. "
            "Use .mp4 (recommended), .mov, .mkv or .webm."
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
        *input_args(background, width, height, fps, start_frame),
    ]
    if audio_path:
        cmd += ["-i", audio_path]
    cmd += [
        "-filter_complex",
        composite_filter(background, width, height, fps, start_frame),
    ]
    cmd += ["-map", "[v]"]
    if audio_path:
        cmd += ["-map", "2:a", *audio_args(ext), "-shortest"]
    cmd += OPAQUE_CODECS[ext] + ["-pix_fmt", "yuv420p", out_path]
    return cmd


# ---- Frame generation for a montage -----------------------------------


def iter_run_frames(
    run: RecitationRun,
    fps: int,
    opts: RenderOptions,
    translations: dict | None = None,
):
    """Yield RGBA frame bytes for one run, time-collapsed to start at 0."""
    yield from iter_montage_frames([run], fps, opts, translations)


def montage_frame_count(runs: list[RecitationRun], fps: int) -> int:
    """Frames in the montage (see :func:`montage_times`)."""
    return round(sum(r.duration_ms for r in runs) * fps / 1000)


def montage_times(runs: list[RecitationRun], fps: int):
    """Yield ``(run, source_ms)`` for every output frame of the montage.

    Frames are placed on one global output clock (frame ``k`` at
    ``k / fps``) and mapped back to the source recording.  Rounding each
    run's frame count separately would let picture and sound drift apart
    by up to half a frame per run -- noticeable after dozens of runs.
    """
    n_frames = montage_frame_count(runs, fps)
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
    translations: dict | None = None,
    start: int = 0,
    stop: int | None = None,
):
    """Yield RGBA frame bytes for the montage (frames ``start``..``stop``)."""
    translations = translations or {}
    blank = frame_bytes(Image.new("RGBA", (opts.width, opts.height), (0, 0, 0, 0)))
    full: dict = {}  # (id(span), lit word) -> bytes of its fully opaque frame
    cur_run, si = None, 0
    for k, (run, t_ms) in enumerate(montage_times(runs, fps)):
        if stop is not None and k >= stop:
            return
        if run is not cur_run:
            cur_run, si = run, 0
        spans = run.spans
        while si + 1 < len(spans) and t_ms >= spans[si + 1].start_ms:
            si += 1
        span = spans[si]
        if k < start:
            continue
        alpha = _ayah_alpha(span, t_ms, opts.fade_ms)
        if alpha <= 0:
            yield blank
            continue
        tr = translations.get(span.ref, "")
        word = _lit_word(span, t_ms, opts, tr)
        key = (id(span), word)
        if alpha >= 1:
            if key not in full:
                full = {key: frame_bytes(_ayah_picture(span, opts, tr, word))}
            yield full[key]
        else:
            yield frame_bytes(fade(_ayah_picture(span, opts, tr, word), alpha))


def _lit_word(span, t_ms: int, opts: RenderOptions, tr) -> int | None:
    """The word to highlight at ``t_ms`` (None: highlight off or not yet)."""
    if not opts.word_highlight or not span.words:
        return None
    from qvp.overlay.render import display_words, word_at

    return word_at(span, len(display_words(span)), t_ms)


def _ayah_picture(span, opts: RenderOptions, tr, word: int | None) -> Image.Image:
    layer = render_ayah_layer(span, opts, tr)
    if word is None:
        return layer
    from qvp.overlay.render import highlight_word, render_highlight_layer

    hl, boxes = render_highlight_layer(span, opts, tr)
    return highlight_word(layer, hl, boxes[word] if word < len(boxes) else None, boxes)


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
    translations: dict | None = None,
    ffmpeg: str = "ffmpeg",
    background=None,
    workers: int | None = None,
) -> str:
    """Render all runs and encode the video (alpha overlay, or over a background).

    Frames are streamed to ffmpeg's stdin; nothing hits disk except the
    output (and, with ``workers`` > 1, its parts while they're joined).
    ``audio_path`` should already be the *trimmed* recitation audio
    (montage of runs) so it lines up with the frames.  ``workers`` > 1
    encodes in that many parts at once (see :func:`part_bounds`).

    Returns the output path.
    """
    opts = opts or RenderOptions()
    check_ffmpeg(ffmpeg)
    workers = default_workers() if workers is None else max(1, workers)
    bounds = part_bounds(runs, fps, workers)
    if len(bounds) == 2:
        cmd = build_ffmpeg_cmd(
            out_path,
            opts.width,
            opts.height,
            fps,
            audio_path,
            ffmpeg=ffmpeg,
            background=background,
        )
        _feed(cmd, iter_montage_frames(runs, fps, opts, translations))
        return out_path

    # In parts: each a contiguous range of frames in its own file, joined
    # without re-encoding, the audio muxed last.  On one machine this rarely
    # helps (each encoder already uses every core); it exists so a cloud
    # render can spread the parts over several machines.
    ext = os.path.splitext(out_path)[1].lower()
    tmp = tempfile.mkdtemp(
        prefix="qvp-parts-", dir=os.path.dirname(os.path.abspath(out_path))
    )
    parts = [os.path.join(tmp, f"part{i:03d}{ext}") for i in range(len(bounds) - 1)]
    try:
        with ThreadPoolExecutor(len(parts)) as pool:
            futures = [
                pool.submit(
                    encode_part,
                    runs,
                    parts[i],
                    bounds[i],
                    bounds[i + 1],
                    fps=fps,
                    opts=opts,
                    translations=translations,
                    ffmpeg=ffmpeg,
                    background=background,
                )
                for i in range(len(parts))
            ]
            for f in futures:
                f.result()
        join_parts(parts, out_path, audio_path, ffmpeg)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return out_path


def default_workers() -> int:
    """Encoders to run side by side on this machine: one.

    Measured on a 12-thread CPU: ProRes 4444 1.48x realtime with one encoder,
    1.43x with four -- each encoder already uses every core.
    """
    return 1


def part_bounds(runs: list[RecitationRun], fps: int, parts: int) -> list[int]:
    """Frame boundaries splitting the montage into ``parts`` (each >= 1 min)."""
    n_frames = montage_frame_count(runs, fps)
    parts = max(1, min(parts, n_frames // (fps * 60)))
    return [round(i * n_frames / parts) for i in range(parts + 1)]


def encode_part(
    runs: list[RecitationRun],
    out_path: str,
    start: int,
    stop: int,
    *,
    fps: int = 30,
    opts: RenderOptions | None = None,
    translations: dict | None = None,
    ffmpeg: str = "ffmpeg",
    background=None,
) -> str:
    """Encode montage frames ``start``..``stop`` (no audio) to ``out_path``."""
    opts = opts or RenderOptions()
    cmd = build_ffmpeg_cmd(
        out_path,
        opts.width,
        opts.height,
        fps,
        None,
        ffmpeg=ffmpeg,
        background=background,
        start_frame=start,
    )
    cmd = [cmd[0], "-v", "error", *cmd[1:]]
    _feed(cmd, iter_montage_frames(runs, fps, opts, translations, start, stop))
    return out_path


def _feed(cmd: list[str], frames) -> None:
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        for fb in frames:
            proc.stdin.write(fb)
    finally:
        proc.stdin.close()
        rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg exited with code {rc}")


def join_parts(
    parts: list[str],
    out_path: str,
    audio_path: str | None = None,
    ffmpeg: str = "ffmpeg",
) -> None:
    """Concatenate encoded parts (stream copy) and mux the audio."""
    listing = os.path.join(os.path.dirname(parts[0]), "parts.txt")
    with open(listing, "w", encoding="utf-8") as f:
        for p in parts:
            f.write("file '" + p.replace("\\", "/").replace("'", "'\\''") + "'\n")
    cmd = [ffmpeg, "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", listing]
    if audio_path:
        cmd += [
            "-i",
            audio_path,
            "-map",
            "0:v",
            "-map",
            "1:a",
            *audio_args(os.path.splitext(out_path)[1]),
        ]
        cmd += ["-shortest"]
    cmd += ["-c:v", "copy"]
    if out_path.lower().endswith(".mp4"):
        cmd += ["-movflags", "+faststart"]
    cmd += [out_path]
    subprocess.run(cmd, check=True)
