#!/usr/bin/env python3
"""
Quran Video Pipeline (QVP) — Main Entry Point

Turns raw Taraweeh prayer recordings into polished videos with
word-by-word highlighted Quran text.

Usage:
    python pipeline.py                      # Run full pipeline
    python pipeline.py --theme-editor       # Open theme editor only
    python pipeline.py --stage 1            # Run specific stage only
"""

import argparse
import yaml
import sys
import os


def load_config(path="config.yaml"):
    """Load and validate the pipeline configuration."""
    if not os.path.exists(path):
        print(f"ERROR: {path} not found. Copy config.example.yaml to config.yaml and edit it.")
        sys.exit(1)
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def run_pipeline(config, start_stage=1):
    """Execute the full pipeline, stage by stage."""

    # ── Stage 1: Silence Detection ──────────────────────────
    if start_stage <= 1:
        print("\n" + "=" * 60)
        print("  Stage 1: Silence Detection & Splitting")
        print("=" * 60)
        from qvp.audio.silence import detect_silence
        segments = detect_silence(config)
        print(f"  → Found {len(segments)} segments")

    # ── Stage 1.5: Audio Effects ────────────────────────────
    if start_stage <= 1:
        print("\n" + "=" * 60)
        print("  Stage 1.5: Audio Effects Processing")
        print("=" * 60)
        from qvp.audio.effects_chain import apply_effects
        processed_audio = apply_effects(config, segments)

    # ── Stage 2: Classify Segments ──────────────────────────
    if start_stage <= 2:
        print("\n" + "=" * 60)
        print("  Stage 2: Classify Segments (Recitation / Takbeer / Silence)")
        print("=" * 60)
        from qvp.transcribe.whisper_runner import transcribe_segments
        from qvp.transcribe.rakat_detector import detect_rakat_boundaries
        classified = transcribe_segments(config, segments)
        rakat_boundaries = detect_rakat_boundaries(classified)

        # ── Checkpoint 1: Review ────────────────────────────
        print("\n  ⏸  Opening browser for segment review (Checkpoint 1)...")
        from qvp.ui.server import run_checkpoint
        classified = run_checkpoint("segments", config, classified, rakat_boundaries)

    # ── Stage 3: Ayah + Word Detection ──────────────────────
    if start_stage <= 3:
        print("\n" + "=" * 60)
        print("  Stage 3: Ayah Detection & Word-Level Alignment")
        print("=" * 60)
        from qvp.transcribe.ayah_detector import detect_ayahs
        from qvp.transcribe.word_aligner import align_words
        from qvp.transcribe.mistake_tracker import build_clean_timeline
        ayahs = detect_ayahs(config, classified)
        word_timeline = align_words(config, ayahs)
        clean_timeline = build_clean_timeline(word_timeline)

        # ── Checkpoint 2: Review ────────────────────────────
        print("\n  ⏸  Opening browser for ayah review (Checkpoint 2)...")
        clean_timeline = run_checkpoint("ayahs", config, clean_timeline)

    # ── Checkpoint 3: Theme Selection ───────────────────────
    if start_stage <= 4:
        print("\n" + "=" * 60)
        print("  Theme Selection & Customization")
        print("=" * 60)
        theme = run_checkpoint("theme", config, clean_timeline)

    # ── Stage 4: Generate Visual Frames ─────────────────────
    if start_stage <= 4:
        print("\n" + "=" * 60)
        print("  Stage 4: Generating Visual Frames (30fps)")
        print("=" * 60)
        from qvp.visuals.frame_renderer import render_all_frames
        frame_dirs = render_all_frames(config, clean_timeline, theme)

    # ── Stage 5: Compose Final Videos ───────────────────────
    if start_stage <= 5:
        print("\n" + "=" * 60)
        print("  Stage 5: Composing Final Videos")
        print("=" * 60)
        from qvp.compose.assembler import compose_videos
        output_files = compose_videos(config, frame_dirs, processed_audio, rakat_boundaries)

        print("\n" + "=" * 60)
        print("  ✓ Pipeline Complete!")
        print("=" * 60)
        for f in output_files:
            print(f"  → {f}")
        print("")


def main():
    parser = argparse.ArgumentParser(description="Quran Video Pipeline")
    parser.add_argument("--config", default="config.yaml", help="Path to config file")
    parser.add_argument("--stage", type=int, default=1, help="Start from specific stage (1-5)")
    parser.add_argument("--theme-editor", action="store_true", help="Open theme editor only")
    args = parser.parse_args()

    config = load_config(args.config)

    if args.theme_editor:
        from qvp.ui.server import run_theme_editor
        run_theme_editor(config)
    else:
        run_pipeline(config, start_stage=args.stage)


if __name__ == "__main__":
    main()
