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
import json
import yaml
import sys
import os

# Force UTF-8 stdout/stderr so Arabic text and Unicode symbols print correctly
# on Windows consoles that default to cp1252.  Preserve line buffering so
# output reaches the pipeline runner immediately when piped.
if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
if sys.stderr and hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)


def load_config(path="config.yaml"):
    """Load and validate the pipeline configuration."""
    if not os.path.exists(path):
        print(f"ERROR: {path} not found. Copy config.example.yaml to config.yaml and edit it.")
        sys.exit(1)
    with open(path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    _validate_config(config, path)
    return config


def _validate_config(config, path="config.yaml"):
    """Validate required config fields and types early."""
    if not isinstance(config, dict):
        print(f"ERROR: {path} is empty or invalid YAML.")
        sys.exit(1)

    # input_audio is the only hard requirement
    if "input_audio" not in config:
        print(f"ERROR: {path} missing required field 'input_audio'.")
        sys.exit(1)

    audio_path = config["input_audio"]
    if not os.path.isfile(audio_path):
        print(f"ERROR: Input audio file not found: {audio_path}")
        sys.exit(1)

    # Warn about common misconfigurations
    visuals = config.get("visuals", {})
    if not isinstance(visuals, dict):
        print(f"WARNING: 'visuals' in {path} should be a mapping, got {type(visuals).__name__}")

    render_mode = visuals.get("render_mode", "disk") if isinstance(visuals, dict) else "disk"
    if render_mode not in ("disk", "pipe"):
        print(f"WARNING: visuals.render_mode '{render_mode}' not recognized. Using 'disk'.")

    review = config.get("review", {})
    if isinstance(review, dict):
        mode = review.get("mode", "always")
        if mode not in ("auto", "always", "skip"):
            print(f"WARNING: review.mode '{mode}' not recognized. Using 'always'.")


def _load_checkpoint(config, filename):
    """Load a JSON checkpoint file from the output directory."""
    output_dir = config.get("output", {}).get("directory", "output/")
    path = os.path.join(output_dir, filename)
    if not os.path.exists(path):
        print(f"  ERROR: Cannot resume -- {path} not found. Run earlier stages first.")
        sys.exit(1)
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    label = "items" if isinstance(data, list) else "keys"
    print(f"  Loaded checkpoint: {path} ({len(data)} {label})")
    return data


def _save_checkpoint(config, filename, data):
    """Save a JSON checkpoint file to the output directory."""
    output_dir = config.get("output", {}).get("directory", "output/")
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, filename)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    label = "items" if isinstance(data, list) else "keys"
    print(f"  Saved checkpoint: {path} ({len(data)} {label})")


def run_pipeline(config, start_stage=1):
    """Execute the full pipeline, stage by stage."""

    # Pre-declare cross-stage variables
    segments = None
    raw_audio = None          # original audio loaded once
    processed_audio = None    # AudioSegment after effects
    processed_audio_path = None
    classified = None
    rakat_boundaries = None
    clean_timeline = None
    theme = None
    frame_dirs = None

    # ── Load audio once ─────────────────────────────────────
    if start_stage <= 2:
        from pydub import AudioSegment
        audio_path = config["input_audio"]
        print(f"\n  Loading audio once: {audio_path}")
        raw_audio = AudioSegment.from_file(audio_path)
        print(f"  Duration: {len(raw_audio) / 1000:.1f}s ({len(raw_audio)}ms)")

    # ── Stage 1: Silence Detection ──────────────────────────
    if start_stage <= 1:
        print("\n" + "=" * 60)
        print("  Stage 1: Silence Detection & Splitting")
        print("=" * 60)
        from qvp.audio.silence import detect_silence
        segments = detect_silence(config, audio=raw_audio)
        print(f"  -> Found {len(segments)} segments")

    # ── Stage 1.5: Audio Effects ────────────────────────────
    if start_stage <= 1:
        print("\n" + "=" * 60)
        print("  Stage 1.5: Audio Effects Processing")
        print("=" * 60)
        from qvp.audio.effects_chain import apply_effects
        processed_audio, processed_audio_path = apply_effects(
            config, segments, audio=raw_audio
        )

    # ── Stage 2: Classify Segments ──────────────────────────
    if start_stage <= 2:
        print("\n" + "=" * 60)
        print("  Stage 2: Classify Segments (Recitation / Takbeer / Silence)")
        print("=" * 60)

        # Choose transcription backend
        whisper_backend = config.get("whisper", {}).get("backend", "faster-whisper")
        use_whisperx = False

        if whisper_backend == "whisperx":
            from qvp.transcribe.whisperx_runner import is_available
            if is_available():
                use_whisperx = True
                print("  Backend: WhisperX (full-audio + wav2vec2 alignment)")
            else:
                print("  WARNING: whisperx not installed — falling back to faster-whisper")

        if use_whisperx:
            from qvp.transcribe.whisperx_runner import transcribe_full_audio
            classified = transcribe_full_audio(config, audio=raw_audio)
        else:
            if not use_whisperx and whisper_backend != "whisperx":
                print("  Backend: faster-whisper (per-segment)")
            if segments is None:
                segments = _load_checkpoint(config, "segments.json")
            from qvp.transcribe.whisper_runner import transcribe_segments
            classified = transcribe_segments(config, segments, audio=raw_audio)

        from qvp.transcribe.rakat_detector import detect_rakat_boundaries
        rakat_boundaries = detect_rakat_boundaries(classified)
        _save_checkpoint(config, "rakat_boundaries.json", rakat_boundaries)

        # ── Checkpoint 1: Review ────────────────────────────
        from qvp.ui.auto_review import get_review_config, should_auto_approve_segments
        review_mode, review_threshold = get_review_config(config)

        if review_mode == "skip":
            print("\n  [SKIP] Segment review skipped (review.mode: skip)")
        elif review_mode == "auto" and should_auto_approve_segments(classified, review_threshold):
            print("\n  [AUTO] All segments confident — auto-approved (Checkpoint 1)")
        else:
            print("\n  [PAUSE] Opening browser for segment review (Checkpoint 1)...")
            from qvp.ui.server import run_checkpoint
            classified = run_checkpoint("segments", config, classified, rakat_boundaries)
            _save_checkpoint(config, "classified_segments.json", classified)

    # ── Stage 3: Ayah + Word Detection ──────────────────────
    if start_stage <= 3:
        print("\n" + "=" * 60)
        print("  Stage 3: Ayah Detection & Word-Level Alignment")
        print("=" * 60)
        if classified is None:
            classified = _load_checkpoint(config, "classified_segments.json")
        from qvp.transcribe.ayah_detector import detect_ayahs
        from qvp.transcribe.word_aligner import align_words
        from qvp.transcribe.mistake_tracker import build_visual_timeline
        import pyquran as pq
        ayahs = detect_ayahs(config, classified)

        # ── Cross-ayah DTW alignment ──────────────────────────
        # Group consecutive ayahs that share the same segment (from
        # multi-ayah splitting).  Instead of aligning each ayah
        # separately against proportionally-split words (inaccurate),
        # run a single DTW alignment across ALL ayahs in the segment
        # so word timestamps come from the actual audio timing.

        # Build groups of consecutive boundaries sharing segment_ids
        seg_groups = []
        for boundary in ayahs:
            seg_key = tuple(boundary.get("segment_ids", []))
            if seg_groups and seg_groups[-1][0] == seg_key and seg_key:
                seg_groups[-1][1].append(boundary)
            else:
                seg_groups.append((seg_key, [boundary]))

        ayah_timelines = []
        for seg_key, group in seg_groups:
            if len(group) > 1:
                # Multi-ayah segment: collect ALL whisper words and do
                # a single DTW pass against the full canonical sequence.
                all_whisper = []
                seen = set()
                for b in group:
                    for w in b.get("words", []):
                        wk = (w.get("start", 0), w.get("word", ""))
                        if wk not in seen:
                            seen.add(wk)
                            all_whisper.append(w)
                all_whisper.sort(key=lambda w: w.get("start", 0))

                # Build full canonical word sequence
                all_canonical = []
                ayah_word_counts = []
                for b in group:
                    words = pq.quran.get_verse(b["surah"], b["ayah"]).split()
                    all_canonical.extend(words)
                    ayah_word_counts.append(len(words))

                print(f"  Cross-ayah alignment: {len(group)} ayahs, "
                      f"{len(all_whisper)} whisper words, "
                      f"{len(all_canonical)} canonical words")

                aligned_all = align_words(all_whisper, all_canonical)
                aligned_all_dicts = [aw.to_dict() for aw in aligned_all]

                # Split aligned words back into per-ayah slices
                idx = 0
                for i, boundary in enumerate(group):
                    count = ayah_word_counts[i]
                    ayah_aligned = aligned_all_dicts[idx:idx + count]
                    idx += count

                    surah = boundary["surah"]
                    ayah_num = boundary["ayah"]

                    # Update ayah boundaries from aligned timestamps
                    if ayah_aligned:
                        boundary["start_ms"] = ayah_aligned[0]["start_ms"]
                        boundary["end_ms"] = ayah_aligned[-1]["end_ms"]

                    timeline = build_visual_timeline(
                        ayah_aligned, all_whisper, surah, ayah_num
                    )
                    timeline["surah"] = surah
                    timeline["ayah"] = ayah_num
                    timeline["start_ms"] = boundary["start_ms"]
                    timeline["end_ms"] = boundary["end_ms"]
                    timeline["confidence"] = boundary.get("confidence", 0.0)
                    timeline["duration_s"] = round(
                        (boundary["end_ms"] - boundary["start_ms"]) / 1000, 1
                    )
                    ayah_timelines.append(timeline)
            else:
                # Single ayah: standard per-ayah alignment
                boundary = group[0]
                surah = boundary["surah"]
                ayah_num = boundary["ayah"]
                whisper_words = boundary.get("words", [])
                canonical_words = pq.quran.get_verse(surah, ayah_num).split()
                aligned = align_words(whisper_words, canonical_words)
                aligned_dicts = [aw.to_dict() for aw in aligned]
                timeline = build_visual_timeline(
                    aligned_dicts, whisper_words, surah, ayah_num
                )
                timeline["surah"] = surah
                timeline["ayah"] = ayah_num
                timeline["start_ms"] = boundary["start_ms"]
                timeline["end_ms"] = boundary["end_ms"]
                timeline["confidence"] = boundary.get("confidence", 0.0)
                timeline["duration_s"] = round(
                    (boundary["end_ms"] - boundary["start_ms"]) / 1000, 1
                )
                ayah_timelines.append(timeline)

        # Populate English translations (Sahih International)
        from qvp.quran.api import get_english
        for timeline in ayah_timelines:
            timeline["english"] = get_english(timeline["surah"], timeline["ayah"])

        clean_timeline = {"ayahs": ayah_timelines}
        _save_checkpoint(config, "clean_timeline.json", clean_timeline)

        # ── Checkpoint 2: Review ────────────────────────────
        from qvp.ui.auto_review import get_review_config, should_auto_approve_ayahs
        review_mode, review_threshold = get_review_config(config)

        if review_mode == "skip":
            print("\n  [SKIP] Ayah review skipped (review.mode: skip)")
        elif review_mode == "auto" and should_auto_approve_ayahs(clean_timeline, review_threshold):
            print("\n  [AUTO] All ayahs confident — auto-approved (Checkpoint 2)")
        else:
            print("\n  [PAUSE] Opening browser for ayah review (Checkpoint 2)...")
            from qvp.ui.server import run_checkpoint
            clean_timeline = run_checkpoint("ayahs", config, clean_timeline)
            _save_checkpoint(config, "clean_timeline.json", clean_timeline)

    # ── Checkpoint 3: Theme Selection ───────────────────────
    if start_stage <= 4:
        print("\n" + "=" * 60)
        print("  Theme Selection & Customization")
        print("=" * 60)
        if clean_timeline is None:
            clean_timeline = _load_checkpoint(config, "clean_timeline.json")

        from qvp.ui.auto_review import get_review_config
        review_mode, _ = get_review_config(config)

        if review_mode == "skip":
            print("  [SKIP] Theme selection skipped — using config theme")
            from qvp.visuals.frame_renderer import get_theme
            theme_name = config.get("visuals", {}).get("theme", "midnight-navy")
            theme = get_theme(theme_name)
        else:
            from qvp.ui.server import run_checkpoint
            theme = run_checkpoint("theme", config, clean_timeline)

    # ── Stage 4+5: Render & Compose ─────────────────────────
    render_mode = config.get("visuals", {}).get("render_mode", "disk")

    if start_stage <= 4 and render_mode == "pipe":
        # Pipe mode: render frames directly into FFmpeg (no disk I/O)
        print("\n" + "=" * 60)
        print("  Stage 4+5: Render & Compose (pipe mode)")
        print("=" * 60)
        compose_audio = processed_audio or processed_audio_path or config["input_audio"]
        if rakat_boundaries is None:
            rakat_boundaries = _load_checkpoint(config, "rakat_boundaries.json")
        from qvp.compose.assembler import compose_videos_pipe
        output_files = compose_videos_pipe(
            config, clean_timeline, theme, compose_audio, rakat_boundaries,
        )

    else:
        # Disk mode: save frames to disk, then compose
        if start_stage <= 4:
            print("\n" + "=" * 60)
            print("  Stage 4: Generating Visual Frames (30fps)")
            print("=" * 60)
            from qvp.visuals.frame_renderer import render_all_frames
            frame_dirs = render_all_frames(config, clean_timeline, theme)

        if start_stage <= 5:
            print("\n" + "=" * 60)
            print("  Stage 5: Composing Final Videos")
            print("=" * 60)
            if frame_dirs is None:
                print("  ERROR: Cannot resume Stage 5 -- frame data not available. Run from Stage 4.")
                sys.exit(1)
            compose_audio = processed_audio or processed_audio_path or config["input_audio"]
            if rakat_boundaries is None:
                rakat_boundaries = _load_checkpoint(config, "rakat_boundaries.json")
            from qvp.compose.assembler import compose_videos
            output_files = compose_videos(config, frame_dirs, compose_audio, rakat_boundaries)

        print("\n" + "=" * 60)
        print("  [OK] Pipeline Complete!")
        print("=" * 60)
        for f in output_files:
            print(f"  -> {f}")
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
