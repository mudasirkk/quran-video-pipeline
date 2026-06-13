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
    assign_rakats,
    cut_audio_montage,
    merge_spans_into_runs,
)
from qvp.overlay.render import RenderOptions
from qvp.overlay.spans import AyahSpan, RecitationRun, build_edl

DEFAULT_WHISPER_MODEL = "tarteel-ai/whisper-base-ar-quran"


def _save(path: str, data) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def _transcript_meta(audio_path: str | None, config: dict | None) -> dict:
    """Identity of a transcript: source file (path/size/mtime) + model name.

    Used to validate the ``word_stream.json`` cache — a cached transcript is
    only reused when it was produced from the *same* audio with the same model.
    """
    model = (config or {}).get("whisper", {}).get("model", DEFAULT_WHISPER_MODEL)
    meta: dict = {
        "source": os.path.abspath(audio_path) if audio_path else "",
        "model": model,
        "size": None,
        "mtime": None,
    }
    if audio_path:
        try:
            st = os.stat(audio_path)
            meta["size"] = st.st_size
            meta["mtime"] = st.st_mtime
        except OSError:
            pass
    return meta


def transcribe(audio_path: str, out_dir: str, config: dict | None = None) -> list[dict]:
    """Transcribe the full audio to a flat word stream (reuses legacy worker).

    Cached: if ``word_stream.json`` exists in ``out_dir`` *and* its sidecar
    ``word_stream.meta.json`` matches the current source audio (path, size,
    mtime) and model, it is reused so re-runs skip the expensive Whisper pass.
    A missing or mismatching sidecar (different recording, edited audio, other
    model) forces a fresh transcription — the old keyed-on-out_dir-only cache
    silently aligned recording B against recording A's transcript.
    """
    cache = os.path.join(out_dir, "word_stream.json")
    meta_path = os.path.join(out_dir, "word_stream.meta.json")
    meta = _transcript_meta(audio_path, config)

    if os.path.exists(cache):
        cached_meta = None
        try:
            with open(meta_path, encoding="utf-8") as f:
                cached_meta = json.load(f)
        except (OSError, ValueError):
            pass
        if cached_meta == meta:
            print(f"  Reusing cached transcript for {audio_path}")
            with open(cache, encoding="utf-8") as f:
                return json.load(f)
        print(
            "  Cached transcript does not match the current audio/model — "
            "re-transcribing."
        )

    cfg = dict(config or {})
    cfg.setdefault("input_audio", audio_path)
    cfg.setdefault("output", {})["directory"] = out_dir
    from qvp.transcribe.full_transcriber import transcribe_full

    word_stream = transcribe_full(cfg, audio_path=audio_path)
    _save(meta_path, meta)
    return word_stream


def locate_recitation(word_stream: list[dict]) -> list[AyahSpan]:
    """Align the word stream to the Quran corpus → ordered ayah spans."""
    corpus = load_corpus()
    return align_stream(word_stream, corpus)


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


def runs_for_render(out_dir: str) -> list[RecitationRun]:
    """Rebuild recitation runs from the (possibly reviewed) ``spans.json``.

    ``spans.json`` is the single source of truth: the review screen writes
    edits there, so rendering always reflects the latest human decisions.
    """
    path = os.path.join(out_dir, "spans.json")
    with open(path, encoding="utf-8") as f:
        spans = [AyahSpan.from_dict(d) for d in json.load(f)]
    return build_runs(spans)


def _load_translations(
    runs: list[RecitationRun], opts: RenderOptions
) -> dict[str, str]:
    """English line per ayah, keyed by ``span.ref`` (the key ``iter_run_frames``
    looks up).

    Fail-soft by design: offline with no cache → empty dict and one warning
    line, never an exception — a missing translation must not block the render.
    """
    if not opts.show_translation:
        return {}
    try:
        from qvp.quran.api import get_english

        translations: dict[str, str] = {}
        for run in runs:
            for span in run.spans:
                if span.ref not in translations:
                    translations[span.ref] = get_english(span.surah, span.ayah)
        return translations
    except Exception as exc:
        print(
            f"  WARNING: English translations unavailable ({exc}) — "
            "rendering Arabic only."
        )
        return {}


def run_render(
    out_dir: str,
    out_path: str = "overlay.mov",
    *,
    fps: int = 30,
    opts: RenderOptions | None = None,
    audio_path: str | None = None,
) -> dict:
    """Render + encode the alpha overlay from the detected/reviewed runs.

    Reads ``spans.json`` (post-review), cuts the recitation audio to match,
    and encodes the montage. Returns a summary with the ``overlay`` path and,
    if cutting the audio failed, an ``audio_error`` message (the overlay is
    then encoded silent rather than aborting).
    """
    opts = opts or RenderOptions()
    runs = runs_for_render(out_dir)
    if not runs:
        return {"overlay": None, "n_runs": 0}

    from qvp.overlay.encode import encode_overlay

    source = _source_audio(out_dir, audio_path)
    rec_audio = None
    audio_error = None
    if source:
        rec_audio = os.path.join(out_dir, "recitation_audio.m4a")
        try:
            cut_audio_montage(source, runs, rec_audio)
        except Exception as exc:
            audio_error = str(exc)
            rec_audio = None
            print(f"  WARNING: encoding silent overlay because: {audio_error}")

    translations = _load_translations(runs, opts)
    encode_overlay(
        runs,
        out_path,
        fps=fps,
        opts=opts,
        audio_path=rec_audio,
        translations=translations,
    )
    summary = {"overlay": out_path, "n_runs": len(runs)}
    if audio_error:
        summary["audio_error"] = audio_error
    return summary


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

    rendered = run_render(out_dir, out_path, fps=fps, opts=opts, audio_path=audio_path)
    summary["overlay"] = rendered["overlay"]
    if rendered.get("audio_error"):
        summary["audio_error"] = rendered["audio_error"]
    return summary
