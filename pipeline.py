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

    render_mode = visuals.get("render_mode", "pipe") if isinstance(visuals, dict) else "pipe"
    if render_mode not in ("disk", "pipe"):
        print(f"WARNING: visuals.render_mode '{render_mode}' not recognized. Using 'pipe'.")

    review = config.get("review", {})
    if isinstance(review, dict):
        mode = review.get("mode", "always")
        if mode not in ("auto", "always", "skip", "block"):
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


def _save_json(config, filename, data):
    """Persist a JSON checkpoint file in the output directory."""
    output_dir = config.get("output", {}).get("directory", "output/")
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, filename)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    label = "items" if isinstance(data, list) else "keys"
    print(f"  Saved checkpoint: {path} ({len(data)} {label})")


def _audio_editor_enabled(config):
    """The interactive audio editor opens on every run when enabled.

    Gated by its own ``audio_effects.interactive`` flag (set true by the web UI,
    independent of ``review.mode`` which governs the segment/ayah checkpoints).
    The CLI leaves it off by default so headless runs don't block on a browser.
    """
    return bool(config.get("audio_effects", {}).get("interactive", False))


def run_audio_editor(config, segments, raw_audio):
    """Checkpoint 1.5 — interactive audio editor (replaces the Audacity step).

    Presents every attached recording for individual effect tuning with live
    preview, then applies the chosen params to the pipeline config so the
    downstream Stage 1.5 render uses them. Resumable via ``audio_effects.json``.
    """
    from qvp.audio.effects_chain import resolve_effects_config
    from qvp.ui.pipeline_bridge import run_checkpoint

    recordings = config.get("input_audios") or [config.get("input_audio")]
    recordings = [r for r in recordings if r]
    primary = config.get("input_audio") or (recordings[0] if recordings else None)

    rec_meta = []
    for path in recordings:
        meta = {"path": path, "name": os.path.basename(path), "primary": path == primary}
        if path == primary and raw_audio is not None:
            meta["duration_ms"] = len(raw_audio)
        rec_meta.append(meta)

    silence_regions = [
        {"start_ms": s["start_ms"], "end_ms": s["end_ms"]}
        for s in (segments or []) if s.get("type") == "silence"
    ]

    data = {
        "recordings": rec_meta,
        "primary": primary,
        "effects": resolve_effects_config(config),
        "silence_regions": silence_regions,
    }

    result = run_checkpoint("audio_editor", config, data) or {}

    # Apply the user's tuned params back into the config.
    edited = result.get("effects")
    if edited is not None:
        config.setdefault("audio_effects", {})["universal"] = edited
        # A tuned single profile supersedes any reciter override for this run.
        config["audio_effects"].pop("reciter", None)
    noise_region = result.get("noise_region")
    if noise_region:
        config.setdefault("audio_effects", {})["noise_region"] = noise_region
    per_recording = result.get("per_recording")
    if per_recording:
        config["audio_effects"]["per_recording"] = per_recording

    # Persist for --stage resume.
    _save_json(config, "audio_effects.json", {
        "effects": config.get("audio_effects", {}).get("universal", {}),
        "noise_region": config.get("audio_effects", {}).get("noise_region"),
        "per_recording": config.get("audio_effects", {}).get("per_recording"),
    })
    return config


def _assign_rakat_to_ayahs(ayah_timelines, rakat_boundaries):
    """Tag each ayah with its rakat number by matching timestamps against
    the detected rakat boundaries.

    Mutates ayah dicts in-place, adding a ``rakat`` int field.

    An ayah falls in rakat N if its midpoint lies within the N-th boundary.
    Ayahs that predate the first Fatiha (e.g. intro takbeer) or fall in a
    gap are assigned to the nearest adjacent rakat so no ayah is orphaned.
    """
    if not ayah_timelines or not rakat_boundaries:
        return

    sorted_bounds = sorted(rakat_boundaries, key=lambda b: b["start_ms"])

    def rakat_for_ms(ms):
        # Within a boundary?
        for b in sorted_bounds:
            if b["start_ms"] <= ms <= b["end_ms"]:
                return b["rakat"]
        # Before the first rakat starts: attach to rakat 1
        if ms < sorted_bounds[0]["start_ms"]:
            return sorted_bounds[0]["rakat"]
        # After the last rakat ends: attach to the final rakat
        if ms > sorted_bounds[-1]["end_ms"]:
            return sorted_bounds[-1]["rakat"]
        # Gap between two boundaries: pick the nearer one
        for i, b in enumerate(sorted_bounds[:-1]):
            nxt = sorted_bounds[i + 1]
            if b["end_ms"] < ms < nxt["start_ms"]:
                gap_mid = (b["end_ms"] + nxt["start_ms"]) / 2
                return b["rakat"] if ms <= gap_mid else nxt["rakat"]
        return sorted_bounds[0]["rakat"]  # fallback

    for ayah in ayah_timelines:
        midpoint = (ayah["start_ms"] + ayah["end_ms"]) / 2
        ayah["rakat"] = rakat_for_ms(midpoint)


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

    # ── Checkpoint 1.5: Interactive Audio Editor ────────────
    if start_stage <= 1 and _audio_editor_enabled(config):
        print("\n  [PAUSE] Awaiting audio editing (Checkpoint 1.5)...")
        config = run_audio_editor(config, segments, raw_audio)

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
        _save_json(config, "rakat_boundaries.json", rakat_boundaries)

        # ── Checkpoint 1: Review ────────────────────────────
        from qvp.ui.auto_review import get_review_config, should_auto_approve_segments
        review_mode, review_threshold = get_review_config(config)

        if review_mode == "skip":
            print("\n  [SKIP] Segment review skipped (review.mode: skip)")
        elif review_mode == "auto" and should_auto_approve_segments(classified, review_threshold):
            print("\n  [AUTO] All segments confident — auto-approved (Checkpoint 1)")
        else:
            print("\n  [PAUSE] Awaiting segment review (Checkpoint 1)...")
            from qvp.ui.pipeline_bridge import run_checkpoint
            classified = run_checkpoint("segments", config, classified, rakat_boundaries)
            _save_json(config, "classified_segments.json", classified)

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
        _save_json(config, "clean_timeline.json", clean_timeline)

        # ── Checkpoint 2: Review ────────────────────────────
        from qvp.ui.auto_review import get_review_config, should_auto_approve_ayahs
        review_mode, review_threshold = get_review_config(config)

        if review_mode == "skip":
            print("\n  [SKIP] Ayah review skipped (review.mode: skip)")
        elif review_mode == "auto" and should_auto_approve_ayahs(clean_timeline, review_threshold):
            print("\n  [AUTO] All ayahs confident — auto-approved (Checkpoint 2)")
        else:
            print("\n  [PAUSE] Awaiting ayah review (Checkpoint 2)...")
            from qvp.ui.pipeline_bridge import run_checkpoint
            clean_timeline = run_checkpoint("ayahs", config, clean_timeline)
            _save_json(config, "clean_timeline.json", clean_timeline)

        # Tag every ayah with its rakat number so the frame renderer can
        # split frames into per-rakat-set directories.  Done AFTER the
        # checkpoint so the tag survives the UI round-trip even if the
        # client strips the field.
        if rakat_boundaries is None:
            # Resuming at Stage 3 — reload from checkpoint written in Stage 2.
            rakat_boundaries = _load_checkpoint(config, "rakat_boundaries.json")
        _assign_rakat_to_ayahs(clean_timeline.get("ayahs", []), rakat_boundaries)

    # ── Theme Selection ───────────────────────────────────
    if start_stage <= 4:
        print("\n" + "=" * 60)
        print("  Theme Selection & Customization")
        print("=" * 60)
        if clean_timeline is None:
            clean_timeline = _load_checkpoint(config, "clean_timeline.json")

        from qvp.visuals.frame_renderer import load_theme, find_theme
        theme_name = config.get("visuals", {}).get("theme", "midnight-navy")
        theme = load_theme(find_theme(theme_name))
        print(f"  Using theme: {theme_name}")

    # ── Stage 4+5: Render & Compose ─────────────────────────
    render_mode = config.get("visuals", {}).get("render_mode", "pipe")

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
            if rakat_boundaries is None:
                rakat_boundaries = _load_checkpoint(config, "rakat_boundaries.json")
            from qvp.visuals.frame_renderer import render_all_frames
            frame_dirs = render_all_frames(
                config, clean_timeline, theme, rakat_boundaries=rakat_boundaries,
            )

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


def run_pipeline_v2(config, start_stage=1):
    """Transcript-first pipeline: transcribe full audio, detect structure,
    match ayahs per-rakat.  Far more accurate for Taraweeh recordings than
    the segment-first ``run_pipeline`` because it avoids fragmenting
    recitation across breath pauses.

    Stage layout:
        1  – Audio Effects (noise reduction, EQ, compression, etc.)
        2  – Full-Audio Transcription (faster-whisper, one pass)
        3  – Structure Detection + Per-Rakat Ayah Matching
        4  – Frame Rendering
        5  – Video Composition
    """
    import json

    # Cross-stage state
    processed_audio = None
    processed_audio_path = None
    word_stream = None
    rakat_boundaries = None
    clean_timeline = None
    theme = None
    frame_dirs = None

    # ── Stage 1: Audio Effects ─────────────────────────────────
    if start_stage <= 1:
        print("\n" + "=" * 60)
        print("  Stage 1.1: Audio Effects Processing")
        print("=" * 60)
        from pydub import AudioSegment
        audio_path = config["input_audio"]
        print(f"  Loading audio: {audio_path}")
        raw_audio = AudioSegment.from_file(audio_path)
        print(f"  Duration: {len(raw_audio) / 1000:.1f}s ({len(raw_audio)}ms)")

        # Lightweight silence scan for noise profile only (not for segmentation)
        from qvp.audio.silence import detect_silence
        segments = detect_silence(config, audio=raw_audio)

        # Checkpoint 1.5: interactive audio editor (replaces the Audacity step)
        if _audio_editor_enabled(config):
            print("\n  [PAUSE] Awaiting audio editing (Checkpoint 1.5)...")
            config = run_audio_editor(config, segments, raw_audio)

        from qvp.audio.effects_chain import apply_effects
        processed_audio, processed_audio_path = apply_effects(
            config, segments, audio=raw_audio,
        )
        del raw_audio, segments  # free memory

    # ── Stage 2: Full-Audio Transcription ──────────────────────
    if start_stage <= 2:
        print("\n" + "=" * 60)
        print("  Stage 2.1: Full-Audio Transcription (Whisper)")
        print("=" * 60)
        from qvp.transcribe.full_transcriber import transcribe_full
        word_stream = transcribe_full(config)
        print(f"  -> {len(word_stream)} words in stream")

    # ── Stages 2.5 + 3: Structure + Per-Rakat Ayah Matching ────
    if start_stage <= 3:
        if word_stream is None:
            word_stream = _load_checkpoint(config, "word_stream.json")

        # Phase 2: detect Fatiha, takbeer clusters, rakat windows
        print("\n" + "=" * 60)
        print("  Stage 2.5: Structural Detection (Fatiha / Takbeer / Movement)")
        print("=" * 60)
        from qvp.transcribe.structural_detector import detect_structure
        structure = detect_structure(word_stream, config)
        print(f"  -> {structure.n_rakats} rakats detected, "
              f"{len(structure.movement_zones)} movement zones")

        # Phase 3: per-rakat surah identification + ayah matching
        print("\n" + "=" * 60)
        print("  Stage 3.0: Per-Rakat Ayah Matching")
        print("=" * 60)
        from qvp.transcribe.rakat_ayah_matcher import match_all_rakats
        # Convert dataclass windows to dicts for the matcher
        rakat_dicts = [rw.to_dict() for rw in structure.rakat_windows]
        ayah_boundaries, rakat_boundaries = match_all_rakats(
            rakat_dicts, config,
        )
        _save_json(config, "rakat_boundaries.json", rakat_boundaries)
        _save_json(config, "ayah_boundaries.json", ayah_boundaries)
        print(f"  -> {len(ayah_boundaries)} ayahs matched across "
              f"{len(rakat_boundaries)} rakats")

        # ── DTW word alignment + visual timeline ───────────────
        from qvp.transcribe.word_aligner import align_words
        from qvp.transcribe.mistake_tracker import build_visual_timeline
        from qvp.quran.api import get_english, get_surah_name
        import pyquran as pq

        ayah_timelines = []
        for ab in ayah_boundaries:
            surah = ab["surah"]
            ayah_num = ab["ayah"]
            whisper_words = ab.get("words", [])
            canonical_words = pq.quran.get_verse(surah, ayah_num).split()

            aligned = align_words(whisper_words, canonical_words)
            aligned_dicts = [aw.to_dict() for aw in aligned]

            timeline = build_visual_timeline(
                aligned_dicts, whisper_words, surah, ayah_num,
            )
            timeline["surah"] = surah
            timeline["ayah"] = ayah_num
            timeline["start_ms"] = ab["start_ms"]
            timeline["end_ms"] = ab["end_ms"]
            timeline["confidence"] = ab.get("confidence", 0.0)
            timeline["rakat"] = ab.get("rakat")
            timeline["duration_s"] = round(
                (ab["end_ms"] - ab["start_ms"]) / 1000, 1,
            )
            timeline["surah_name"] = get_surah_name(surah)
            timeline["english"] = get_english(surah, ayah_num)
            ayah_timelines.append(timeline)

        clean_timeline = {"ayahs": ayah_timelines}
        _save_json(config, "clean_timeline.json", clean_timeline)

        # ── Checkpoints: Review ────────────────────────────────
        from qvp.ui.auto_review import get_review_config, should_auto_approve_ayahs
        review_mode, review_threshold = get_review_config(config)

        if review_mode == "skip":
            print("\n  [SKIP] Ayah review skipped (review.mode: skip)")
        elif review_mode == "auto" and should_auto_approve_ayahs(clean_timeline, review_threshold):
            print("\n  [AUTO] All ayahs confident — auto-approved")
        else:
            print("\n  [PAUSE] Awaiting ayah review...")
            from qvp.ui.pipeline_bridge import run_checkpoint
            clean_timeline = run_checkpoint("ayahs", config, clean_timeline)

        # Re-tag rakat after checkpoint roundtrip (field may have been stripped)
        if rakat_boundaries:
            _assign_rakat_to_ayahs(clean_timeline.get("ayahs", []), rakat_boundaries)

    # ── Checkpoint: Theme Selection ────────────────────────────
    if start_stage <= 4:
        print("\n" + "=" * 60)
        print("  Theme Selection & Customization")
        print("=" * 60)
        if clean_timeline is None:
            clean_timeline = _load_checkpoint(config, "clean_timeline.json")
        if rakat_boundaries is None:
            rakat_boundaries = _load_checkpoint(config, "rakat_boundaries.json")

        from qvp.visuals.frame_renderer import load_theme, find_theme
        theme_name = config.get("visuals", {}).get("theme", "midnight-navy")
        theme = load_theme(find_theme(theme_name))
        print(f"  Using theme: {theme_name}")

    # ── Stage 4+5: Render & Compose ────────────────────────────
    render_mode = config.get("visuals", {}).get("render_mode", "pipe")

    if start_stage <= 4 and render_mode == "pipe":
        print("\n" + "=" * 60)
        print("  Stage 4+5: Render & Compose (pipe mode)")
        print("=" * 60)
        compose_audio = processed_audio_path or config["input_audio"]
        if rakat_boundaries is None:
            rakat_boundaries = _load_checkpoint(config, "rakat_boundaries.json")
        from qvp.compose.assembler import compose_videos_pipe
        output_files = compose_videos_pipe(
            config, clean_timeline, theme, compose_audio, rakat_boundaries,
        )
    else:
        if start_stage <= 4:
            print("\n" + "=" * 60)
            print("  Stage 4: Generating Visual Frames (30fps)")
            print("=" * 60)
            if rakat_boundaries is None:
                rakat_boundaries = _load_checkpoint(config, "rakat_boundaries.json")
            from qvp.visuals.frame_renderer import render_all_frames
            frame_dirs = render_all_frames(
                config, clean_timeline, theme, rakat_boundaries=rakat_boundaries,
            )

        if start_stage <= 5:
            print("\n" + "=" * 60)
            print("  Stage 5: Composing Final Videos")
            print("=" * 60)
            if frame_dirs is None:
                # Discover frame directories from disk for Stage 5 resume.
                frame_dirs = _discover_frame_dirs(config, rakat_boundaries)
                if not frame_dirs:
                    print("  ERROR: Cannot resume Stage 5 -- no frame directories found. Run from Stage 4.")
                    sys.exit(1)
            compose_audio = processed_audio_path or config["input_audio"]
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


def _discover_frame_dirs(config, rakat_boundaries=None):
    """Discover rendered frame directories on disk for Stage 5 resume.

    Scans ``output/frames/`` for ``rakat_NN-NN`` directories that
    contain ``.jpg`` files, sorted by label.
    """
    from pathlib import Path
    output_dir = config.get("output", {}).get("directory", "output/")
    frames_base = Path(output_dir) / "frames"
    if not frames_base.is_dir():
        return []

    # Load rakat_boundaries to know which directories to expect.
    if rakat_boundaries is None:
        try:
            rakat_boundaries = _load_checkpoint(config, "rakat_boundaries.json")
        except SystemExit:
            rakat_boundaries = None

    # Build expected labels from rakat_boundaries.
    expected_labels = set()
    if rakat_boundaries:
        rakat_per_video = config.get("rakat_per_video", 2)
        rakat_nums = sorted(set(b["rakat"] for b in rakat_boundaries))
        for i in range(0, len(rakat_nums), rakat_per_video):
            chunk = rakat_nums[i:i + rakat_per_video]
            label = f"rakat_{chunk[0]:02d}-{chunk[-1]:02d}"
            expected_labels.add(label)

    # Scan disk for frame directories.
    dirs = []
    for d in sorted(frames_base.iterdir()):
        if d.is_dir() and d.name.startswith("rakat_"):
            jpgs = list(d.glob("*.jpg"))
            if jpgs:
                # If we have expectations, only include matching dirs.
                if expected_labels and d.name not in expected_labels:
                    continue
                dirs.append(str(d))

    if dirs:
        print(f"  Discovered {len(dirs)} frame directories from disk:")
        for d in dirs:
            print(f"    {Path(d).name}")

    return dirs


def main():
    parser = argparse.ArgumentParser(description="Quran Video Pipeline")
    parser.add_argument("--config", default="config.yaml", help="Path to config file")
    parser.add_argument("--stage", type=int, default=1, help="Start from specific stage (1-5)")
    parser.add_argument("--theme-editor", action="store_true", help="Open theme editor only")
    args = parser.parse_args()

    config = load_config(args.config)

    if args.theme_editor:
        print("Theme editor is now part of the web UI. Run `python -m qvp` and "
              "open the Theme checkpoint.")
        sys.exit(1)

    # Dispatch: v2 (transcript-first) is the default; v1 (segment-first) via config
    pipeline_mode = config.get("pipeline_mode", "v2")
    if pipeline_mode == "v1":
        print("  Pipeline mode: v1 (segment-first)")
        run_pipeline(config, start_stage=args.stage)
    else:
        print("  Pipeline mode: v2 (transcript-first)")
        run_pipeline_v2(config, start_stage=args.stage)


if __name__ == "__main__":
    main()
