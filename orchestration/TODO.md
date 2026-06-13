# Active TODO Items — Transparent Ayah Overlay Rebuild

## Launch-readiness plan — APPROVED 2026-06-13 (goal: paid launch directly)
Plan: `docs/launch-readiness-plan.html`. Decisions: direct paid launch (no public
soft launch) · pedalboard GPL fine server-side · Gate 1 bar as proposed · CLI
flags only (delete config.yaml, add --model) · user starts Gate 2 licensing now.

## Milestone A — make the output correct (IN PROGRESS)
Audit report: `docs/app-audit-report.html`. Parallel agents on disjoint files.
- [ ] A1 Render: wrap/auto-fit long ayahs; display tashkeel text (render.py, corpus.py)
- [ ] A2 Encode: per-container audio codec (webm→libopus); ffmpeg stderr in errors;
      cumulative frame-count drift fix (encode.py)
- [ ] A3 Pipeline: transcript-cache invalidation (source hash + model); clear stale
      worker output; surface audio-cut failures; clean CLI errors for empty/missing
      inputs; `--model` flag + delete config.example.yaml (pipeline.py, cli.py,
      full_transcriber.py)
- [ ] A4 Wire translations into run_render, fail-soft offline (pipeline.py)
- [ ] A6 Aligner: confidence counts only true matches; clamp negative-duration
      spans (aligner.py)
- [ ] A7 Tests: iter_run_frames sync, cli.main dispatch/errors, word_stream schema
      contract
- [ ] Integrate: full pytest + ruff green, commit + push

## Milestone B (trimmed, after Gate 1) — platform pre-work
- [ ] Packaging: build-system + deps + `qvp` entry point; declare `requests`; lock file
- [ ] Harden: HTTPS + schema-validated Quran fetch (validate before caching)
- [ ] Delete dead code: `qvp/quran/verse_index.py`; wire or defer `dhikr.py` labels
- [ ] Adopt `logging` with module loggers (feeds Phase 4 SSE)

## Gate 2 — commercial licensing (USER, in flight)
- [ ] Tarteel + IJyad HF model-card licenses for commercial hosted use
- [ ] Sahih International translation rights (or pick clearly-licensed alternative)
- [ ] Tanzil attribution NOTICE

Plan: `docs/prayer-overlay-redesign-plan.html` (approved).
Building on branch `claude/overlay-rebuild`. The legacy 5-stage / themed /
multi-checkpoint pipeline has been removed; the codebase is now just the
`qvp/overlay/` pipeline plus the reused transcription + Quran-data layers.

## CI — GitHub Actions  ✅ done
- [x] `.github/workflows/ci.yml`: ruff lint + format check, pytest on py3.11/3.12
- [x] `pyproject.toml` ruff config (F/E/W/I/UP/B/SIM/C90) + pytest config
- [x] `requirements-ci.txt` lean test deps; brought code into lint compliance

## Cleanup — remove superseded legacy code  ✅ done
- [x] Extract `model_loader.py` from `whisper_runner.py`; delete the rest
- [x] Remove legacy detectors (structural/rakat/ayah/matcher), DTW aligner,
      mistake tracker, whisperx runner, per-segment whisper runner
- [x] Remove `qvp/visuals/` (themes), `qvp/compose/`, `qvp/ui/` (Flask
      checkpoints + theme editor), `qvp/audio/` (unused effects chain)
- [x] Remove legacy `pipeline.py`, `qvp/__main__.py`
- [x] Remove stale docs + superseded plan; trim `requirements.txt` / config
- [x] Remove tests for deleted modules

## Phase 0 — Alpha overlay spike (prove the output format)
- [x] `qvp/overlay/render.py` — RGBA transparent frame renderer for one ayah
- [x] `qvp/overlay/encode.py` — ffmpeg alpha encoder command builder (ProRes 4444 / VP9)
- [ ] End-to-end: render a known ayah → `overlay.mov`, verify it keys over footage

## Phase 1 — Accuracy core: corpus-wide local alignment (make-or-break)
- [x] `qvp/overlay/corpus.py` — flat 77k-word Quran corpus index, (surah,ayah,idx) tagged
- [x] `qvp/overlay/dhikr.py` — dhikr lexicon (takbeer/tasbeeh/tashahhud/salam) matcher
- [x] `qvp/overlay/aligner.py` — anchor-seeded Smith–Waterman → labeled ayah spans
- [x] Drop non-recitation automatically (anything not aligned to contiguous Quran)
- [ ] Validate against 3–5 real Taraweeh recordings (needs sample audio + Whisper)

## Phase 2 — End-to-end montage (headless)
- [x] `qvp/overlay/spans.py` — AyahSpan / RecitationRun dataclasses + cuts.json EDL
- [x] `qvp/overlay/pipeline.py` — ingest → transcribe → align → render → montage
- [x] `qvp/overlay/cli.py` — single `qvp overlay <audio>` command
- [ ] Merge spans into runs, cut audio + overlay together, concat

## Phase 3 — Single review screen  ✅ done
- [x] `qvp/overlay/review.py` — one Flask page: span timeline + editable table
      + per-span audio playback; edit surah:ayah / boundaries / drop
- [x] Submit persists spans.json and re-derives runs.json + cuts.json
- [x] Confidence-gated auto-skip (`needs_review`); CLI `python -m qvp.overlay.review`
- [x] `drop` flag on AyahSpan; merge excludes dropped spans
- [x] Pipeline split into `run_detect` / `run_render` (review fits between)
- [x] Wire review into the CLI: `qvp overlay <audio> --review`
      (detect → browser review → render) via `serve_until_finish`

## Phase 4 — Paid hosted platform  (plan: docs/phase4-paid-platform-plan.html)
Decisions: Stripe billing · serverless GPU (recommended) · FastAPI + React (recommended)
- [ ] 4a: wrap `run_overlay` as a serverless GPU function (detect + render split)
- [ ] 4b: FastAPI — auth, presigned uploads, job CRUD, SSE progress, Postgres + quota
- [ ] 4c: Stripe Checkout/Portal/webhooks + plan gating (+ Stripe Tax)
- [ ] 4d: React frontend (auth, upload, review screen port, downloads, billing)
- [ ] 4e: hardening (rate limits, abuse guards, retention, observability)

## Phase 5 — Polish
- [ ] Opt-in word-by-word glow (reuse DTW path)
- [ ] WebM + green-matte fallback exports; translation/transliteration toggles

## Open milestone (blocks production)
- [ ] Validate detection accuracy on real Taraweeh audio (needs sample + Whisper deps)

## Audio cleanup / editor for the overlay pipeline (replaces Audacity)
Branch `claude/overlay-audio-editor`. Approved: interactive browser editor only
(no headless config default) + saveable named presets (local now, account-ready
for Phase 4). Cleaned audio is applied before transcription AND feeds the montage.
- [x] `qvp/audio/effects.py` — denoise/highpass/bass/treble/compressor/EQ/reverb/limiter/peak-normalize/loudness
- [x] `qvp/audio/effects_chain.py` — `process_audio()` + `clean_file(src,dst,cfg)` + `load_audio` + default config
- [x] `qvp/audio/peaks.py` — waveform peaks (audiowaveform binary + numpy/soundfile fallback)
- [x] `qvp/audio/presets.py` — named presets store (save/list/apply/delete); built-ins + per-account JSON
- [x] `qvp/audio/editor.py` — one Flask page (mirrors review.py): waveform + sliders + exact A/B preview + presets + Finish
- [x] Wire into `cli.py` (`--audio-edit` → editor → clean full file → run on cleaned audio)
- [x] requirements(+ci): numpy/pydub/pedalboard/noisereduce/pyloudnorm/soundfile
- [x] Tests (effects/peaks/presets/editor, 30) + ruff + full pytest (98) green

Remaining (needs the user's machine — browser/GPU/ffmpeg, not CI sandbox):
- [ ] End-to-end run on a real recording (`--audio-edit`) + verify cleaned audio in the montage
- [ ] Optional: install BBC `audiowaveform` binary (peaks fall back to numpy until then)
- [ ] Optional: vendor wavesurfer.js for fully-offline use (currently unpkg CDN)

