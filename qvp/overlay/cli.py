"""Single-command CLI for the transparent ayah overlay.

    python -m qvp.overlay.cli prayer.m4a -o overlay.mov
    python -m qvp.overlay.cli prayer.m4a --review        # verify spans in browser first
    python -m qvp.overlay.cli prayer.m4a --webm --no-translation
    python -m qvp.overlay.cli --word-stream output/word_stream.json --no-encode

The happy path is one positional audio argument; everything else has a sane
default.
"""

from __future__ import annotations

import argparse
import json
import sys

from qvp.overlay.pipeline import run_detect, run_overlay, run_render
from qvp.overlay.render import RenderOptions


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="qvp overlay",
        description="Turn a prayer recording into a transparent, "
        "recitation-only ayah overlay.",
    )
    p.add_argument("audio", nargs="?", help="input prayer recording")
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
    args = p.parse_args(argv)

    if not args.audio and not args.word_stream:
        p.error("provide an audio file (or --word-stream for re-runs)")

    out = args.out
    if args.webm and out.endswith(".mov"):
        out = out[:-4] + ".webm"

    opts = RenderOptions(show_translation=not args.no_translation)

    word_stream = None
    if args.word_stream:
        with open(args.word_stream, encoding="utf-8") as f:
            word_stream = json.load(f)

    # Review flow: detect → browser review (blocks until Finish) → render.
    # Otherwise the one-shot run_overlay (detect → render) is used.
    if args.review and not args.no_encode:
        summary = run_detect(
            args.audio,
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
            args.out_dir, out, fps=args.fps, opts=opts, audio_path=args.audio
        )
        summary["overlay"] = rendered["overlay"]
    else:
        summary = run_overlay(
            args.audio,
            out,
            out_dir=args.out_dir,
            fps=args.fps,
            opts=opts,
            word_stream=word_stream,
            do_encode=not args.no_encode,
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


if __name__ == "__main__":
    sys.exit(main())
