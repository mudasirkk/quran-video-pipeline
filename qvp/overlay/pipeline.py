"""Overlay pipeline orchestrator.

The whole product in one linear pass, split into two re-runnable stages so a
human review (or a cloud job boundary) can sit between them:

    detect:  transcribe → align → merge runs   (writes spans/runs/cuts.json)
    render:  load (reviewed) spans → cut audio → encode alpha montage

``run_overlay`` chains them for the one-command local flow; the hosted
platform (Phase 4) calls ``run_detect`` → review → ``run_render`` as separate
serverless steps. Each stage writes JSON checkpoints so it is independently
re-runnable.
"""

from __future__ import annotations

import json
import os

from qvp.overlay.aligner import align_stream
from qvp.overlay.corpus import load_corpus
from qvp.overlay.montage import (
    TARGET_LUFS,
    assign_rakats,
    cut_audio_montage,
    flag_quotations,
    merge_spans_into_runs,
)
from qvp.overlay.render import RenderOptions
from qvp.overlay.spans import AyahSpan, RecitationRun, build_edl
from qvp.overlay.style import Style, to_render_options, translation_editions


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
    """Align the word stream to the Quran corpus → ordered ayah spans.

    Quranic phrases quoted in du'a come back flagged ``drop`` (see
    :func:`flag_quotations`); the review screen can restore them.
    """
    corpus = load_corpus()
    spans = align_stream(word_stream, corpus)
    flag_quotations(spans)
    return spans


def build_runs(spans: list[AyahSpan]) -> list[RecitationRun]:
    runs = merge_spans_into_runs(spans)
    assign_rakats(runs)
    return runs


def _source_audio(out_dir: str, fallback: str | None = None) -> str | None:
    """Resolve the original audio path: explicit fallback, else cuts.json source."""
    if fallback:
        return fallback
    cuts = os.path.join(out_dir, "cuts.json")
    if os.path.exists(cuts):
        with open(cuts, encoding="utf-8") as f:
            return json.load(f).get("source")
    return None


# ---- Stage 1: detect --------------------------------------------------


def run_detect(
    audio_path: str | None,
    *,
    out_dir: str = "output",
    word_stream: list[dict] | None = None,
    config: dict | None = None,
) -> dict:
    """Transcribe + locate recitation; write spans/runs/cuts checkpoints.

    No rendering. Returns a summary including ``needs_review`` so a caller
    can decide whether to show the review screen before rendering.
    """
    os.makedirs(out_dir, exist_ok=True)

    if word_stream is None:
        word_stream = transcribe(audio_path, out_dir, config)

    spans = locate_recitation(word_stream)
    _save(os.path.join(out_dir, "spans.json"), [s.to_dict() for s in spans])

    runs = build_runs(spans)
    _save(os.path.join(out_dir, "runs.json"), [r.to_dict() for r in runs])

    edl = build_edl(audio_path or "", runs)
    _save(os.path.join(out_dir, "cuts.json"), edl)

    from qvp.overlay.review import needs_review

    return {
        "audio": audio_path,
        "n_spans": sum(1 for s in spans if not s.drop),
        "n_runs": len(runs),
        "total_recitation": edl["total_recitation"],
        "needs_review": needs_review(spans),
        "spans": os.path.join(out_dir, "spans.json"),
        "runs": os.path.join(out_dir, "runs.json"),
        "cuts": os.path.join(out_dir, "cuts.json"),
    }


# ---- Stage 2: render --------------------------------------------------


def _translations(
    runs: list[RecitationRun], editions: list[str] | None = None
) -> dict[str, tuple[str, ...]]:
    """Translation lines for every ayah in the montage, per edition in order.

    Defaults to English (Sahih International).  Any alquran.cloud edition
    works (``ur.jalandhry``, ``en.transliteration`` ...); each is fetched
    once and cached.
    """
    from qvp.quran.translations import get_translation

    editions = ["en.sahih"] if editions is None else list(editions)
    out: dict[str, tuple[str, ...]] = {}
    for run in runs:
        for span in run.spans:
            if span.ref in out:
                continue
            lines = []
            for ed in editions:
                try:
                    lines.append(get_translation(ed, span.surah, span.ayah) or "")
                except Exception:
                    lines.append("")
            out[span.ref] = tuple(t for t in lines if t)
    return out


def runs_for_render(out_dir: str) -> list[RecitationRun]:
    """Rebuild recitation runs from the (possibly reviewed) ``spans.json``.

    ``spans.json`` is the single source of truth: the review screen writes
    edits there, so rendering always reflects the latest human decisions.
    """
    path = os.path.join(out_dir, "spans.json")
    with open(path, encoding="utf-8") as f:
        spans = [AyahSpan.from_dict(d) for d in json.load(f)]
    return build_runs(spans)


def render_inputs(
    out_dir: str, *, opts: RenderOptions | None = None, style: Style | None = None
) -> dict:
    """What a render draws: ``runs``, ``opts``, ``translations``, ``background``.

    Deterministic from the project folder, so machines rendering different
    parts of one video (see :func:`qvp.overlay.encode.encode_part`) agree.
    """
    editions = None
    background = None
    if style is not None:
        opts = to_render_options(style)
        editions = translation_editions(style)
        background = style.background if style.background.enabled else None
    opts = opts or RenderOptions()
    runs = runs_for_render(out_dir)
    translations = (
        _translations(runs, editions) if runs and opts.show_translation else {}
    )
    return {
        "runs": runs,
        "opts": opts,
        "translations": translations,
        "background": background,
    }


def recitation_audio(
    out_dir: str,
    runs: list,
    audio_path: str | None = None,
    target_lufs: float | None = TARGET_LUFS,
) -> str | None:
    """Cut the recitation audio to the montage (WAV in ``out_dir``), or None."""
    source = _source_audio(out_dir, audio_path)
    if not source:
        return None
    # WAV: sample-exact, so the track lines up with the frames; the encoder
    # compresses it inside the video file.
    rec_audio = os.path.join(out_dir, "recitation_audio.wav")
    try:
        cut_audio_montage(source, runs, rec_audio, target_lufs=target_lufs)
    except Exception as exc:
        print(
            f"  WARNING: could not cut the recitation audio ({exc}); "
            "the overlay will be silent."
        )
        return None
    return rec_audio


def run_render(
    out_dir: str,
    out_path: str = "overlay.mov",
    *,
    fps: int = 30,
    opts: RenderOptions | None = None,
    audio_path: str | None = None,
    target_lufs: float | None = TARGET_LUFS,
    style: Style | None = None,
    workers: int | None = None,
) -> dict:
    """Render + encode the video from the detected/reviewed runs.

    Reads ``spans.json`` (post-review), cuts the recitation audio to match,
    and encodes the montage. Returns a summary with the ``overlay`` path.
    A *style* (see :mod:`qvp.overlay.style`) sets fonts, layout,
    translations and background; without one the classic transparent
    overlay is produced (``opts`` still honoured).
    """
    inp = render_inputs(out_dir, opts=opts, style=style)
    runs = inp["runs"]
    if not runs:
        return {"overlay": None, "n_runs": 0}

    from qvp.overlay.encode import encode_overlay

    rec_audio = recitation_audio(out_dir, runs, audio_path, target_lufs)
    encode_overlay(
        runs,
        out_path,
        fps=fps,
        opts=inp["opts"],
        audio_path=rec_audio,
        translations=inp["translations"],
        background=inp["background"],
        workers=workers,
    )
    return {"overlay": out_path, "n_runs": len(runs)}


# ---- One-shot local flow ----------------------------------------------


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
    target_lufs: float | None = TARGET_LUFS,
    style: Style | None = None,
    workers: int | None = None,
) -> dict:
    """Run detect then render in one pass (the local one-command flow).

    Args:
        audio_path: input prayer recording.
        out_path: alpha overlay output (``.mov`` ProRes 4444 / ``.webm`` VP9).
        out_dir: where checkpoints & intermediate audio land.
        fps: overlay frame rate.
        opts: render options.
        word_stream: skip transcription by supplying words directly (tests).
        do_encode: when False, stop after detection (no ffmpeg).
        config: optional pipeline config passed to the transcriber.
        target_lufs: montage audio loudness (LUFS); ``None`` keeps the source level.
        style: visual style (fonts, translations, background ...).
        workers: parallel encoders (default: by CPU count; 1 = single pass).

    Returns:
        A summary dict with checkpoint paths, counts, and the overlay path.
    """
    opts = opts or RenderOptions()
    summary = run_detect(
        audio_path, out_dir=out_dir, word_stream=word_stream, config=config
    )
    summary["overlay"] = None

    if not do_encode or summary["n_runs"] == 0:
        return summary

    rendered = run_render(
        out_dir,
        out_path,
        fps=fps,
        opts=opts,
        audio_path=audio_path,
        target_lufs=target_lufs,
        style=style,
        workers=workers,
    )
    summary["overlay"] = rendered["overlay"]
    return summary
