# Active TODO Items — Transparent Ayah Overlay Rebuild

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

## Phase 3 — Single review screen
- [ ] One Flask page: waveform + ayah-span timeline (wavesurfer.js), edit/drop
- [ ] Confidence-gated auto-skip

## Phase 4 — Free access
- [ ] Google Colab notebook (upload → run → download)
- [ ] Pluggable ASR-provider interface (local default; optional paid API)

## Phase 5 — Polish
- [ ] Opt-in word-by-word glow (reuse DTW path)
- [ ] WebM + green-matte fallback exports; translation/transliteration toggles
</content>
