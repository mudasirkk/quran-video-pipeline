"""Batch mode — run the overlay pipeline over many recordings, sequentially.

The single-recording path is :func:`qvp.overlay.pipeline.run_overlay`. Batch
mode wraps it: each recording is processed one at a time into its own output
subdirectory (so the fixed checkpoint filenames ``word_stream.json`` /
``spans.json`` / ``runs.json`` / ``cuts.json`` never collide), and a callback
fires the instant each overlay finalizes so callers can stream results.

Sequential by design — Whisper transcription and ffmpeg encoding are
resource-heavy, and the Quran corpus (``load_corpus``) is cached across items.
One bad recording is marked ``error`` and the batch continues.
"""

from __future__ import annotations

import os
import re
from collections.abc import Callable
from dataclasses import dataclass

from qvp.overlay.montage import TARGET_LUFS
from qvp.overlay.pipeline import run_overlay
from qvp.overlay.render import RenderOptions

AUDIO_EXTS = {
    ".m4a",
    ".mp3",
    ".wav",
    ".flac",
    ".ogg",
    ".aac",
    ".opus",
    ".webm",
    ".wma",
}


@dataclass
class BatchItem:
    """One recording's place in the batch and its outcome."""

    audio_path: str
    out_dir: str
    out_path: str
    status: str = "pending"  # pending | running | done | error
    summary: dict | None = None
    error: str | None = None


def _slugify(text: str) -> str:
    """Filesystem-safe slug from an input filename stem."""
    s = (text or "").strip().lower()
    s = re.sub(r"[^\w\s-]", "", s)
    s = re.sub(r"[\s_-]+", "-", s)
    return s.strip("-") or "recording"


def _unique_slug(text: str, used: set[str]) -> str:
    base = _slugify(text)
    slug = base
    n = 2
    while slug in used:
        slug = f"{base}-{n}"
        n += 1
    used.add(slug)
    return slug


def expand_inputs(paths: list[str]) -> list[str]:
    """Expand any directories in *paths* into the audio files they contain.

    Files are passed through as-is; directory contents are sorted by name and
    filtered to known audio extensions. Lets ``qvp overlay recordings/`` pick
    up a whole folder of recordings.
    """
    out: list[str] = []
    for p in paths:
        if os.path.isdir(p):
            for name in sorted(os.listdir(p)):
                fp = os.path.join(p, name)
                if (
                    os.path.isfile(fp)
                    and os.path.splitext(name)[1].lower() in AUDIO_EXTS
                ):
                    out.append(fp)
        else:
            out.append(p)
    return out


def plan_batch(
    audio_paths: list[str], out_dir: str, fmt: str = "mov"
) -> list[BatchItem]:
    """Lay out per-recording output dirs + overlay paths, with unique slugs."""
    ext = {"webm": ".webm", "mp4": ".mp4"}.get(fmt, ".mov")
    used: set[str] = set()
    items: list[BatchItem] = []
    for p in audio_paths:
        stem = os.path.splitext(os.path.basename(p))[0]
        slug = _unique_slug(stem, used)
        d = os.path.join(out_dir, slug)
        items.append(
            BatchItem(
                audio_path=p, out_dir=d, out_path=os.path.join(d, f"overlay{ext}")
            )
        )
    return items


def run_batch(
    audio_paths: list[str],
    *,
    out_dir: str = "output",
    fps: int = 30,
    opts: RenderOptions | None = None,
    fmt: str = "mov",
    do_encode: bool = True,
    config: dict | None = None,
    target_lufs: float | None = TARGET_LUFS,
    style=None,
    on_item_start: Callable[[BatchItem, int, int], None] | None = None,
    on_item_done: Callable[[BatchItem, int, int], None] | None = None,
    workers: int | None = None,
) -> list[BatchItem]:
    """Run the overlay pipeline over every recording, one at a time.

    Args:
        audio_paths: input recordings (already expanded — see ``expand_inputs``).
        out_dir: batch root; each recording lands in ``out_dir/<slug>/``.
        fps / opts / do_encode / config / target_lufs / style: forwarded to
            ``run_overlay``.
        fmt: ``"mov"`` (ProRes 4444), ``"webm"`` (VP9) or ``"mp4"`` (with a
            background) — sets the output extension.
        on_item_start / on_item_done: callbacks ``(item, index, total)`` invoked
            as each recording begins and finalizes (the basis for streaming
            results "as they finalize").

    Returns:
        The list of :class:`BatchItem`, each carrying its status + summary/error.
    """
    opts = opts or RenderOptions()
    items = plan_batch(audio_paths, out_dir, fmt)
    total = len(items)
    for i, item in enumerate(items):
        item.status = "running"
        if on_item_start is not None:
            on_item_start(item, i, total)
        try:
            item.summary = run_overlay(
                item.audio_path,
                item.out_path,
                out_dir=item.out_dir,
                fps=fps,
                opts=opts,
                do_encode=do_encode,
                config=config,
                target_lufs=target_lufs,
                style=style,
                workers=workers,
            )
            item.status = "done"
        except Exception as exc:  # one bad recording must not abort the batch
            item.status = "error"
            item.error = str(exc)
        if on_item_done is not None:
            on_item_done(item, i, total)
    return items
