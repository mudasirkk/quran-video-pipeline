# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Quran Video Pipeline (QVP) converts raw Taraweeh/Qiyam prayer audio recordings into polished videos with word-by-word highlighted Quran text. 100% local processing, no cloud APIs.

## Commands

```bash
# Setup
cp config.example.yaml config.yaml
pip install -r requirements.txt

# Run pipeline
python pipeline.py                        # Full pipeline
python pipeline.py --stage 2              # Resume from stage N (1-5)
python pipeline.py --theme-editor         # Theme editor only
python pipeline.py --config other.yaml    # Custom config

# Tests
pytest tests/                             # All tests
pytest tests/test_silence.py -v           # Single file
pytest tests/test_ayah_detector.py::test_detect_basic -v  # Single test
```

## Architecture

The pipeline is 5 stages, orchestrated by `pipeline.py`. Each stage reads its predecessor's JSON checkpoint from the output directory, making the pipeline resumable from any stage via `--stage N`.

```
Stage 1   qvp/audio/silence.py        -> segments.json
          [Checkpoint 1.5: interactive audio editor — waveform, live effect
           tuning, A/B preview; replaces the manual Audacity step. Gated by
           audio_effects.interactive. -> audio_effects.json]
Stage 1.5 qvp/audio/effects_chain.py  -> processed audio file
Stage 2   qvp/transcribe/whisper_runner.py (or whisperx_runner.py)
          qvp/transcribe/rakat_detector.py -> classified_segments.json, rakat_boundaries.json
          [Checkpoint 1: browser review of segment classifications]
Stage 3a  qvp/transcribe/ayah_detector.py  -> ayah_boundaries.json
Stage 3b  qvp/transcribe/word_aligner.py   -> DTW word alignment
Stage 3c  qvp/transcribe/mistake_tracker.py -> clean_timeline.json
          [Checkpoint 2: browser review of ayah boundaries]
Stage 4   qvp/visuals/frame_renderer.py -> frame_dirs/ (30fps JPEG frames)
          [Checkpoint 3: theme customization with live preview]
Stage 5   qvp/compose/assembler.py     -> output/*.mp4 (one per rakat set)
```

**Key packages:**
- `qvp/audio/` - Silence detection, audio effects chain (pedalboard, noisereduce, pyloudnorm; effects include noise reduction, highpass, bass/treble shelves, compressor, parametric EQ, reverb, limiter, peak-normalize, LUFS loudness), waveform peaks for the editor (`peaks.py`)
- `qvp/transcribe/` - Whisper transcription, rakat detection, ayah fuzzy matching (constraint-propagated against PyQuran's 6,236 verses), DTW word alignment, mistake-resilient visual tracking
- `qvp/quran/` - Quran text API/cache, Arabic normalization, verse index, word-level database
- `qvp/visuals/` - Frame rendering (Pillow), Arabic text shaping (arabic-reshaper + python-bidi), word highlight glow sweep, transitions. 8 built-in theme YAMLs in `qvp/visuals/themes/`
- `qvp/compose/` - FFmpeg video encoding (disk mode: frames-to-video, pipe mode: direct render-to-ffmpeg)
- `qvp/ui/` - Flask server (React SPA via CDN + Babel, SSE) for the interactive audio editor (Checkpoint 1.5: wavesurfer waveform, Web Audio live preview, `/api/audio/{peaks,raw,preview}`) + 3 review checkpoints + live theme editor. Auto-review logic bypasses checkpoints when confidence exceeds threshold
- `installer/` - Windows installer (Inno Setup) and Tkinter GUI launcher with setup/project wizards

**Data flow pattern:** Each stage produces JSON checkpoint files saved to the output directory. Cross-stage data is passed via Python objects when running sequentially, or loaded from checkpoints when resuming. All config is driven by `config.yaml` (see `config.example.yaml` for all options).

**Two Whisper backends:** `faster-whisper` (default, per-segment transcription) and `whisperx` (optional, full-audio + wav2vec2 word alignment). Selected via `whisper.backend` in config.

**Review modes:** `always` (browser checkpoint), `auto` (skip if confidence above threshold), `skip` (no review). Controlled by `review.mode` in config.

## Checkpoint System

All stages save JSON checkpoints via `_save_checkpoint()` in `pipeline.py`. Checkpoints are also re-saved after browser review modifies data. This ensures `--stage N` resume always works. Key checkpoints: `segments.json`, `classified_segments.json`, `rakat_boundaries.json`, `clean_timeline.json`.

## Conventions

- Dataclasses for structured data throughout (Segment, ClassifiedSegment, AlignedWord, WordEvent, etc.)
- Arabic text normalization via `qvp/quran/text_utils.py::normalize_arabic` - used pervasively for fuzzy matching
- Confidence scores on all detection results (segments, ayahs) drive auto-review decisions
- Audio effects support universal defaults + per-reciter profile overrides in config
- Lazy imports in `pipeline.py` to avoid loading heavy ML models until needed

## Orchestration
**Any task greater than 3 steps require a To-Do list added to `orchestration/TODO.md` and a plan that is approved by the user. Trivial tasks (3 steps or less) can be done automatically**
- `orchestration/TODO.md` — Active to-do items (remove when completed)
- `orchestration/LEARNING.md` — AI agent learnings from user feedback (keep concise, remove stale entries)
