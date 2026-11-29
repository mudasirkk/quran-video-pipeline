# Active TODO Items — Transparent Ayah Overlay Rebuild

## Style editor v2 — drag layout, bug fixes, redesign, guide  ✅ done (branch `feature/style-editor-v2`)
Audit (every option swept through /api/preview + visual check) found:
- Ayah marker brackets reversed: renders )١٠٢( instead of ﴿١٠٢﴾ enclosing the number
- Long ayahs: translation shrinks with the Arabic until unreadable (~10 px);
  translation size slider shrinks the Arabic; Arabic size slider barely moves
  long ayahs; "top"/"lower" squeeze text into 42% of the frame; 9:16 caps
  Arabic at 4 lines so text fills ~1/3 of a tall canvas
- My image / My video with no file yet → red error instead of a prompt
- Deleting a built-in preset silently does nothing; preset needs a separate
  "Apply"; dropdown doesn't reflect the current style
- Font upload always becomes the Arabic font; outline colour / panel /
  glow-colour controls shown while their feature is off; fade + slow zoom
  can't be previewed; Finish says "rendering" when it may not
- Stock videos ignore the canvas orientation; key form shown even when a key
  is already set in the environment

Plan:
- [x] 1. Layout model: each text element (surah header, ayah number, Arabic,
      translations) is a box {x, y, w, h} on the canvas; text auto-fits inside
      its box, so no ayah length can make elements overlap. Old styles keep
      working (position preset → default boxes). Per-element size/colour/
      align/panel. Saved in style.json, used by the real render.
- [x] 2. Renderer: per-element fit (Arabic and translation sized
      independently, translation never below a legible minimum), fixed
      ayah marker (plus the round ۝ medallion as an option), tall-canvas
      line limits
- [x] 3. Editor rewrite (patterns from Canva/CapCut/Kapwing): canvas-first;
      click to select an element → drag to move, handles to resize, snapping
      to centre lines and other boxes, arrow-key nudge; contextual inspector
      shows only the selected element's settings; left rail tabs
      (Templates · Background · Text · Effects); templates apply on click
      with thumbnails; undo/redo; reset; 9:16 safe-zone overlay; preview any
      ayah incl. "longest in this recording" with overflow warnings; play
      button to preview fades; elements composited client-side so dragging
      is instant
- [x] 4. Fix every audit bug above
- [x] 5. Animated guide: in-app guided tour (spotlight + animated cursor
      demonstrating select/drag/resize/templates/background/export),
      replayable from a ? button, shown on first open
- [x] 6. Tests: layout/fit unit tests, API tests, then a full manual
      run-through of every control in the browser; ruff + pytest; PR

## Visual customization  ✅ done (branch `feature/visual-styles`)
- [x] Style model + presets, translations (any edition), font catalog,
      HarfBuzz/FreeType text engine, styled renderer, backgrounds + ffmpeg
      composite, stock search, browser style editor, CLI/batch wiring, tests
- [x] Stock search verified live with a Pixabay key (image + video search,
      download, credits); searches cached 24 h per Pixabay's terms
- [ ] Pexels untested live (Pexels paused new API keys)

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
- [x] Validated on a real 85-min Taraweeh recording (Region-2.wav): 0 missed ayahs
- [ ] Validate on 2–4 more recordings (different reciters / rooms)

## Phase 2 — End-to-end montage (headless)
- [x] `qvp/overlay/spans.py` — AyahSpan / RecitationRun dataclasses + cuts.json EDL
- [x] `qvp/overlay/pipeline.py` — ingest → transcribe → align → render → montage
- [x] `qvp/overlay/cli.py` — single `qvp overlay <audio>` command
- [x] Merge spans into runs, cut audio + overlay together, concat
      (audio export was silently failing on .m4a — fixed; frames on one global clock)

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

## Real-audio fixes (from the Region-2 validation run)
- [x] Pause-chunked transcription (long-form pass skipped 10-20 s stretches)
- [x] Rakats from any Fatiha ayah (silent Basmala) incl. Fatiha-only rakats
- [x] Flag du'a quotations / one-word collisions as `drop` (review can restore)
- [x] Uthmani text with diacritics, wrapped + auto-shrunk ayahs, wrapped translation
- [x] Translations were never passed to the encoder — wired
- [x] Montage audio loudness-normalized to -16 LUFS by default (two-pass ffmpeg
      loudnorm; `--loudness`, `--no-normalize`)
- [x] Quiet recordings amplified to speech level before Whisper (`level_for_asr`)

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

