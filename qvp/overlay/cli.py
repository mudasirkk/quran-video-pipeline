"""Single-command CLI for the transparent ayah overlay.

    python -m qvp.overlay.cli prayer.m4a -o overlay.mov
    python -m qvp.overlay.cli prayer.m4a --audio-edit     # clean up audio in browser first
    python -m qvp.overlay.cli prayer.m4a --review        # verify spans in browser first
    python -m qvp.overlay.cli prayer.m4a --webm --no-translation
    python -m qvp.overlay.cli --word-stream output/word_stream.json --no-encode

Pass more than one recording (or a folder) to process them as a batch —
each runs the full pipeline into its own subdirectory and its overlay is
reported the instant it finalizes:

    python -m qvp.overlay.cli night1.m4a night2.m4a night3.m4a --out-dir output
    python -m qvp.overlay.cli recordings/ --webm

The happy path is one positional audio argument; everything else has a sane
default.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

from qvp.overlay.batch import BatchItem, expand_inputs, run_batch
from qvp.overlay.montage import TARGET_LUFS
from qvp.overlay.pipeline import run_detect, run_overlay, run_render
from qvp.overlay.render import RenderOptions


def _edit_and_clean(audio: str, out_dir: str, port: int) -> str:
    """Open the audio editor, then clean the full file with the chosen effects.

    Returns the cleaned audio path, or the original *audio* if the user skipped
    the editor (Ctrl-C).
    """
    from qvp.audio.editor import serve_until_finish as edit_audio
    from qvp.audio.effects_chain import clean_file

    chosen = edit_audio(audio, port=port)
    if chosen is None:
        print("  Audio editing skipped — using the original recording.")
        return audio

    cleaned = os.path.join(out_dir, "cleaned_audio.wav")
    print("  Cleaning audio with the chosen effects…")
    clean_file(
        audio, cleaned, chosen.get("effects"), noise_region=chosen.get("noise_region")
    )
    print(f"  Cleaned audio → {cleaned}")
    return cleaned


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="qvp overlay",
        description="Turn a prayer recording into a transparent, "
        "recitation-only ayah overlay.",
    )
    p.add_argument(
        "audio",
        nargs="*",
        help="input prayer recording(s); pass several files or a folder for batch mode",
    )
    p.add_argument(
        "-o",
        "--out",
        default="overlay.mov",
        help="output overlay file (.mov ProRes4444 / .webm VP9)",
    )
    p.add_argument(
        "--out-dir",
        default="output",
        help="directory for checkpoints & intermediate files",
    )
    p.add_argument("--fps", type=int, default=30)
    p.add_argument(
        "--webm",
        action="store_true",
        help="shortcut: write a .webm (VP9 alpha) instead of .mov",
    )
    p.add_argument(
        "--no-translation", action="store_true", help="hide the translation line"
    )
    p.add_argument(
        "--word-stream", help="use an existing word_stream.json (skip transcription)"
    )
    p.add_argument(
        "--no-encode",
        action="store_true",
        help="stop after detection; write checkpoints only (no ffmpeg)",
    )
    p.add_argument(
        "--review",
        action="store_true",
        help="open the browser review screen to verify spans before rendering",
    )
    p.add_argument("--review-port", type=int, default=5055)
    p.add_argument(
        "--audio-edit",
        action="store_true",
        help="open the browser audio editor to clean up the recording first "
        "(denoise / EQ / loudness / reverb), replacing the Audacity step",
    )
    p.add_argument("--audio-edit-port", type=int, default=5056)
    p.add_argument(
        "--loudness",
        type=float,
        default=TARGET_LUFS,
        metavar="LUFS",
        help=f"normalize the overlay audio to this loudness (default {TARGET_LUFS:g})",
    )
    p.add_argument(
        "--no-normalize",
        action="store_true",
        help="keep the recording's original audio level",
    )
    args = p.parse_args(argv)

    if not args.audio and not args.word_stream:
        p.error("provide an audio file (or --word-stream for re-runs)")

    opts = RenderOptions(show_translation=not args.no_translation)
    lufs = None if args.no_normalize else args.loudness

    # Batch mode: several recordings (or a folder) → one overlay each.
    audios = expand_inputs(args.audio)
    if not args.word_stream and len(audios) > 1:
        return _run_batch_cli(args, audios, opts, lufs)

    out = args.out
    if args.webm and out.endswith(".mov"):
        out = out[:-4] + ".webm"

    word_stream = None
    if args.word_stream:
        with open(args.word_stream, encoding="utf-8") as f:
            word_stream = json.load(f)

    # Audio-edit flow: clean the recording in the browser editor first, then run
    # the rest of the pipeline on the cleaned audio (better transcription + a
    # cleaned recitation montage). Skipped when re-running from a word stream.
    audio_path = audios[0] if audios else None
    if args.audio_edit and audio_path and not args.word_stream:
        audio_path = _edit_and_clean(audio_path, args.out_dir, args.audio_edit_port)

    # Review flow: detect → browser review (blocks until Finish) → render.
    # Otherwise the one-shot run_overlay (detect → render) is used.
    if args.review and not args.no_encode:
        summary = run_detect(
            audio_path,
            out_dir=args.out_dir,
            word_stream=word_stream,
            config=None,
        )
        from qvp.overlay.review import serve_until_finish

        flag = " (some spans low-confidence)" if summary["needs_review"] else ""
        print(
            f"\n  Detected {summary['n_spans']} spans, "
            f"{summary['n_runs']} runs{flag}. Opening review…"
        )
        serve_until_finish(args.out_dir, port=args.review_port)
        rendered = run_render(
            args.out_dir,
            out,
            fps=args.fps,
            opts=opts,
            audio_path=audio_path,
            target_lufs=lufs,
        )
        summary["overlay"] = rendered["overlay"]
    else:
        summary = run_overlay(
            audio_path,
            out,
            out_dir=args.out_dir,
            fps=args.fps,
            opts=opts,
            word_stream=word_stream,
            do_encode=not args.no_encode,
            target_lufs=lufs,
        )
        summary.setdefault("overlay", None)

    print("\n  Overlay pipeline complete:")
    print(f"    recitation spans : {summary['n_spans']}")
    print(f"    recitation runs  : {summary['n_runs']}")
    print(f"    total recitation : {summary['total_recitation']}")
    print(f"    checkpoints      : {summary['runs']}, {summary['cuts']}")
    if summary.get("overlay"):
        print(f"    overlay          : {summary['overlay']}")
    return 0


def _run_batch_cli(
    args, audios: list[str], opts: RenderOptions, lufs: float | None
) -> int:
    """Process several recordings sequentially, streaming each result."""
    fmt = "webm" if args.webm else "mov"
    print(f"  Batch: {len(audios)} recordings -> {args.out_dir}/\n")

    def on_start(item: BatchItem, i: int, total: int) -> None:
        print(f"  [{i + 1}/{total}] {os.path.basename(item.audio_path)} ...")

    def on_done(item: BatchItem, i: int, total: int) -> None:
        if item.status == "done":
            result = item.summary.get("overlay") or "(detection only)"
            print(f"  [{i + 1}/{total}] done -> {result}")
        else:
            print(f"  [{i + 1}/{total}] FAILED: {item.error}")

    items = run_batch(
        audios,
        out_dir=args.out_dir,
        fps=args.fps,
        opts=opts,
        fmt=fmt,
        do_encode=not args.no_encode,
        target_lufs=lufs,
        on_item_start=on_start,
        on_item_done=on_done,
    )

    done = sum(1 for it in items if it.status == "done")
    failed = [it for it in items if it.status == "error"]
    print(f"\n  Batch complete: {done}/{len(items)} succeeded", end="")
    print(f", {len(failed)} failed." if failed else ".")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
