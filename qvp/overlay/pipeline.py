"""Overlay pipeline orchestrator.

The whole product in one linear pass:

    transcribe → align → merge runs → (review) → render → encode montage

Each step writes a JSON checkpoint so it can be re-run independently, but
the user only ever runs one command (see :mod:`qvp.overlay.cli`).
"""

from __future__ import annotations

import json
import os

from qvp.overlay.aligner import align_stream
from qvp.overlay.corpus import load_corpus
from qvp.overlay.montage import (
    assign_rakats,
    cut_audio_montage,
    merge_spans_into_runs,
)
from qvp.overlay.render import RenderOptions
from qvp.overlay.spans import AyahSpan, RecitationRun, build_edl


def _save(path: str, data) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def transcribe(audio_path: str, out_dir: str, config: dict | None = None) -> list[dict]:
    """Transcribe the full audio to a flat word stream (reuses legacy worker).

    Cached: if ``word_stream.json`` already exists in ``out_dir`` it is
    reused, so re-runs skip the expensive Whisper pass.
    """
    cache = os.path.join(out_dir, "word_stream.json")
    if os.path.exists(cache):
        with open(cache, encoding="utf-8") as f:
            return json.load(f)

    cfg = dict(config or {})
    cfg.setdefault("input_audio", audio_path)
    cfg.setdefault("output", {})["directory"] = out_dir
    from qvp.transcribe.full_transcriber import transcribe_full

    return transcribe_full(cfg, audio_path=audio_path)


def locate_recitation(word_stream: list[dict]) -> list[AyahSpan]:
    """Align the word stream to the Quran corpus → ordered ayah spans."""
    corpus = load_corpus()
    return align_stream(word_stream, corpus)


def build_runs(spans: list[AyahSpan]) -> list[RecitationRun]:
    runs = merge_spans_into_runs(spans)
    assign_rakats(runs)
    return runs


def run_overlay(
    audio_path: str,
    out_path: str = "overlay.mov",
    *,
    out_dir: str = "output",
    fps: int = 30,
    opts: RenderOptions | None = None,
    word_stream: list[dict] | None = None,
    do_encode: bool = True,
    config: dict | None = None,
) -> dict:
    """Run the full overlay pipeline.

    Args:
        audio_path: input prayer recording.
        out_path: alpha overlay output (``.mov`` ProRes 4444 / ``.webm`` VP9).
        out_dir: where checkpoints & intermediate audio land.
        fps: overlay frame rate.
        opts: render options.
        word_stream: skip transcription by supplying words directly (tests).
        do_encode: when False, stop after writing checkpoints (no ffmpeg).
        config: optional pipeline config passed to the transcriber.

    Returns:
        A summary dict with the checkpoint paths and run/span counts.
    """
    os.makedirs(out_dir, exist_ok=True)
    opts = opts or RenderOptions()

    # 1. Transcribe (or accept a provided stream).
    if word_stream is None:
        word_stream = transcribe(audio_path, out_dir, config)

    # 2. Align → spans.
    spans = locate_recitation(word_stream)
    _save(os.path.join(out_dir, "spans.json"), [s.to_dict() for s in spans])

    # 3. Merge into runs + derive rakats.
    runs = build_runs(spans)
    _save(os.path.join(out_dir, "runs.json"), [r.to_dict() for r in runs])

    # 4. cuts.json EDL so the user can re-trim their own footage.
    edl = build_edl(audio_path, runs)
    _save(os.path.join(out_dir, "cuts.json"), edl)

    summary = {
        "audio": audio_path,
        "n_spans": len(spans),
        "n_runs": len(runs),
        "total_recitation": edl["total_recitation"],
        "spans": os.path.join(out_dir, "spans.json"),
        "runs": os.path.join(out_dir, "runs.json"),
        "cuts": os.path.join(out_dir, "cuts.json"),
        "overlay": None,
    }

    if not do_encode or not runs:
        return summary

    # 5. Trim the recitation audio to match the montage, then encode.
    from qvp.overlay.encode import encode_overlay

    rec_audio = os.path.join(out_dir, "recitation_audio.m4a")
    try:
        cut_audio_montage(audio_path, runs, rec_audio)
    except Exception:
        rec_audio = None  # encode silent overlay if audio cutting unavailable

    encode_overlay(runs, out_path, fps=fps, opts=opts, audio_path=rec_audio)
    summary["overlay"] = out_path
    return summary
