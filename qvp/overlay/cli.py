"""Single-command CLI for the transparent ayah overlay.

    python -m qvp.overlay.cli prayer.m4a -o overlay.mov
    python -m qvp.overlay.cli prayer.m4a --audio-edit     # clean up audio in browser first
    python -m qvp.overlay.cli prayer.m4a --review        # verify spans in browser first
    python -m qvp.overlay.cli prayer.m4a --webm --no-translation
    python -m qvp.overlay.cli --word-stream output/word_stream.json --no-encode

Styling (fonts, translations, layout, backgrounds):

    python -m qvp.overlay.cli prayer.m4a --style-edit          # design it in the browser
    python -m qvp.overlay.cli prayer.m4a --style-preset "Night sky"
    python -m qvp.overlay.cli prayer.m4a --style mystyle.json
    python -m qvp.overlay.cli prayer.m4a --background builtin:geometric \
        --translation en.sahih,ur.jalandhry --aspect 9:16 --font "Amiri Quran"
    python -m qvp.overlay.cli --list-styles

With a background the output is an .mp4; without one, the transparent
overlay (.mov / .webm) as before.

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
from qvp.overlay.style import (
    ASPECTS,
    POSITIONS,
    Style,
    load_style,
    parse_background,
    save_style,
)
from qvp.overlay.style_presets import get_style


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


def _style_args(p) -> None:
    g = p.add_argument_group("style")
    g.add_argument("--style", help="style JSON file (from the style editor)")
    g.add_argument("--style-preset", help="named style (see --list-styles)")
    g.add_argument(
        "--style-edit",
        action="store_true",
        help="design the look in the browser style editor before rendering",
    )
    g.add_argument("--style-edit-port", type=int, default=5057)
    g.add_argument(
        "--background",
        help="none | #hex | #hex,#hex | builtin:NAME | path to an image or video",
    )
    g.add_argument(
        "--translation",
        help="comma-separated alquran.cloud editions, e.g. en.sahih,ur.jalandhry",
    )
    g.add_argument("--transliteration", action="store_true")
    g.add_argument("--aspect", choices=list(ASPECTS))
    g.add_argument("--position", choices=list(POSITIONS))
    g.add_argument("--font", help="Arabic font: catalog name or .ttf/.otf path")
    g.add_argument(
        "--list-styles",
        action="store_true",
        help="list style presets, built-in backgrounds and fonts, then exit",
    )


def build_style(args) -> Style | None:
    """The style from --style / --style-preset plus any shortcut flags.

    ``None`` keeps the classic transparent overlay (and RenderOptions).
    """
    style = None
    if args.style:
        style = load_style(args.style)
    elif args.style_preset:
        style = get_style(args.style_preset)
        if style is None:
            raise SystemExit(
                f"Unknown style preset {args.style_preset!r} (see --list-styles)"
            )
    shortcuts = (
        args.background,
        args.translation,
        args.transliteration,
        args.aspect,
        args.position,
        args.font,
    )
    if any(v for v in shortcuts) or (style is not None and args.no_translation):
        style = style or Style()
        if args.background is not None:
            style.background = parse_background(args.background)
        if args.translation is not None:
            eds = [e.strip() for e in args.translation.split(",")]
            style.translations = [e for e in eds if e and e != "none"]
        if args.transliteration:
            style.transliteration = True
        if args.no_translation:
            style.translations, style.transliteration = [], False
        if args.aspect:
            style.aspect = args.aspect
        if args.position:
            style.position = args.position
        if args.font:
            style.arabic_font = args.font
        style.validate()
    return style


def _output_path(out: str | None, webm: bool, style: Style | None) -> str:
    """Default output name/extension for the chosen style."""
    bg = style is not None and style.background.enabled
    if out is None:
        ext = ".webm" if webm else (".mp4" if bg else ".mov")
        return "overlay" + ext
    if webm and out.endswith(".mov"):
        out = out[:-4] + ".webm"
    if not bg and out.lower().endswith(".mp4"):
        raise SystemExit(
            "An .mp4 has no transparency: add a background (--background / "
            "--style-edit) or write a .mov / .webm overlay."
        )
    return out


def _list_styles() -> int:
    from qvp.overlay.backgrounds import builtin_list
    from qvp.overlay.fonts import list_fonts
    from qvp.overlay.style_presets import list_styles

    print("Style presets:")
    for name in list_styles():
        print(f"  {name}")
    print("\nBuilt-in backgrounds (--background builtin:NAME):")
    for b in builtin_list():
        print(f"  {b['name']:16s} {b['description']}")
    print("\nFonts (--font NAME, downloaded on first use):")
    for f in list_fonts():
        mark = "installed" if f["installed"] else ""
        print(f"  {f['name']:22s} {f['script']:10s} {mark}")
    return 0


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
        default=None,
        help="output file: .mov ProRes4444 / .webm VP9 overlay, or .mp4 with a "
        "background (default overlay.mov / overlay.mp4)",
    )
    p.add_argument(
        "--out-dir",
        default="output",
        help="directory for checkpoints & intermediate files",
    )
    p.add_argument("--fps", type=int, default=30)
    p.add_argument(
        "--workers",
        type=int,
        default=None,
        help="parallel video encoders (default: by CPU count; 1 = single pass)",
    )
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
        "--editor-pack",
        action="store_true",
        help="also write editor_pack.zip: a PNG per ayah, SRT captions and "
        "timelines for Premiere Pro / DaVinci Resolve / Final Cut Pro",
    )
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
    _style_args(p)
    args = p.parse_args(argv)

    if args.list_styles:
        return _list_styles()
    if not args.audio and not args.word_stream:
        p.error("provide an audio file (or --word-stream for re-runs)")

    opts = RenderOptions(show_translation=not args.no_translation)
    lufs = None if args.no_normalize else args.loudness
    style = build_style(args)

    # Batch mode: several recordings (or a folder) → one overlay each.
    audios = expand_inputs(args.audio)
    if not args.word_stream and len(audios) > 1:
        return _run_batch_cli(args, audios, opts, lufs, style)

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
    interactive = args.review or args.style_edit
    if interactive and not args.no_encode:
        summary = run_detect(
            audio_path,
            out_dir=args.out_dir,
            word_stream=word_stream,
            config=None,
        )
        if args.review:
            from qvp.overlay.review import serve_until_finish

            flag = " (some spans low-confidence)" if summary["needs_review"] else ""
            print(
                f"\n  Detected {summary['n_spans']} spans, "
                f"{summary['n_runs']} runs{flag}. Opening review…"
            )
            serve_until_finish(args.out_dir, port=args.review_port)
        if args.style_edit:
            from qvp.overlay.style_editor import serve_until_finish as edit_style

            style = edit_style(args.out_dir, style, port=args.style_edit_port) or style
        out = _output_path(args.out, args.webm, style)
        _save_style(style, args.out_dir)
        rendered = run_render(
            args.out_dir,
            out,
            fps=args.fps,
            opts=opts,
            audio_path=audio_path,
            target_lufs=lufs,
            style=style,
            workers=args.workers,
        )
        summary["overlay"] = rendered["overlay"]
    else:
        out = _output_path(args.out, args.webm, style)
        _save_style(style, args.out_dir)
        summary = run_overlay(
            audio_path,
            out,
            out_dir=args.out_dir,
            fps=args.fps,
            opts=opts,
            word_stream=word_stream,
            do_encode=not args.no_encode,
            target_lufs=lufs,
            style=style,
            workers=args.workers,
        )
        summary.setdefault("overlay", None)

    if args.editor_pack:
        summary["editor_pack"] = _write_pack(args, audio_path, style)

    print("\n  Overlay pipeline complete:")
    print(f"    recitation spans : {summary['n_spans']}")
    print(f"    recitation runs  : {summary['n_runs']}")
    print(f"    total recitation : {summary['total_recitation']}")
    print(f"    checkpoints      : {summary['runs']}, {summary['cuts']}")
    if summary.get("overlay"):
        print(f"    overlay          : {summary['overlay']}")
    if summary.get("editor_pack"):
        print(f"    editor pack      : {summary['editor_pack']}")
    return 0


_VIDEO_EXT = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v", ".mts"}


def _write_pack(args, audio_path: str | None, style: Style | None) -> str:
    from qvp.overlay.editor_pack import write_editor_pack

    dest = os.path.join(args.out_dir, "editor_pack.zip")
    opts = None
    if style is None:
        opts = RenderOptions(show_translation=not args.no_translation)
    write_editor_pack(
        args.out_dir,
        dest,
        style=style,
        opts=opts,
        fps=args.fps,
        source_name=os.path.basename(audio_path) if audio_path else None,
        source_has_video=bool(audio_path)
        and os.path.splitext(audio_path)[1].lower() in _VIDEO_EXT,
    )
    return dest


def _save_style(style: Style | None, out_dir: str) -> None:
    """Keep the style next to the checkpoints so a re-render looks the same."""
    if style is not None:
        os.makedirs(out_dir, exist_ok=True)
        save_style(style, os.path.join(out_dir, "style.json"))


def _run_batch_cli(
    args,
    audios: list[str],
    opts: RenderOptions,
    lufs: float | None,
    style: Style | None = None,
) -> int:
    """Process several recordings sequentially, streaming each result."""
    if args.style_edit:
        from qvp.overlay.style_editor import serve_until_finish as edit_style

        style = edit_style(None, style, port=args.style_edit_port) or style
    bg = style is not None and style.background.enabled
    fmt = "webm" if args.webm else ("mp4" if bg else "mov")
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
        style=style,
        on_item_start=on_start,
        on_item_done=on_done,
        workers=args.workers,
    )

    done = sum(1 for it in items if it.status == "done")
    failed = [it for it in items if it.status == "error"]
    print(f"\n  Batch complete: {done}/{len(items)} succeeded", end="")
    print(f", {len(failed)} failed." if failed else ".")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
