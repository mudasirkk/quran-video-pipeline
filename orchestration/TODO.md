# Active TODO Items — Transparent Ayah Overlay Rebuild

## Visual customization (PLAN — awaiting approval)
Branch `feature/visual-styles`. User choices: browser style editor + named
presets; stock backgrounds = generated built-ins **and** Pexels/Pixabay search
(API key); background → MP4 (H.264), no background → transparent overlay as
today; extras: layout/aspect, text styling, surah/ayah labels, multiple
translations. Transparent stays the default, so the "true alpha only"
convention becomes "transparent by default, background opt-in".

Design: Python renders only the text layer (RGBA, as now); ffmpeg composites
it over the background in one filter graph (image / looped video / generated
clip, scaled-to-cover, dim, blur, slow zoom). Fast, and the alpha path is
untouched.

1. [ ] `qvp/overlay/style.py` — `Style` dataclass (JSON): canvas/aspect
       (16:9, 9:16, 1:1, 4:5), position (center / lower third / top),
       Arabic font/size/color, outline/shadow/glow, text panel (color,
       opacity, radius), labels (surah header, ayah marker ۝ / ﴿٢٥٥﴾ /
       "2:255" / off), translations list, background spec, fade. Load/save;
       `RenderOptions` derives from it (old options keep working).
2. [ ] Translations — `qvp/quran/translations.py`: list alquran.cloud
       editions (cached), fetch + cache any edition, `get_translation(ed,
       s, a)`; 1–2 translations + optional transliteration; RTL
       translations (Urdu, Persian) shaped like the Arabic.
3. [ ] Fonts — `qvp/overlay/fonts.py`: catalog of OFL fonts downloaded on
       demand (Amiri, Amiri Quran, Scheherazade New, Noto Naskh, Noto Kufi,
       Reem Kufi, Lateef, Noto Nastaliq Urdu, Inter, Noto Sans/Serif) +
       custom TTF/OTF by path or upload.
4. [ ] Renderer — positions, panel, outline/glow, header + ayah marker,
       stacked translations, any aspect ratio; layer caching kept.
5. [ ] Backgrounds — `qvp/overlay/backgrounds.py`: solid, gradient,
       user image/video, generated built-ins (night sky, drifting gradient,
       geometric Islamic pattern, soft light) pre-rendered once as seamless
       loops into a cache; ffmpeg filter graph + H.264 MP4 in `encode.py`.
6. [ ] Stock search — `qvp/overlay/stock.py`: Pexels + Pixabay photo/video
       search with `PEXELS_API_KEY` / `PIXABAY_API_KEY`; download to
       `backgrounds/` with a license/attribution sidecar.
7. [ ] Style presets — named styles store (mirrors `qvp/audio/presets.py`)
       + built-ins (Transparent overlay, Night sky, Masjid gold, Reels 9:16).
8. [ ] Style editor — `qvp/overlay/style_editor.py` Flask page (like the
       audio editor): controls + live server-rendered preview of a real
       ayah from the run over the chosen background, font/background
       upload, stock search, presets, Finish → `style.json`.
9. [ ] CLI — `--style FILE`, `--style-preset NAME`, `--style-edit`,
       shortcuts `--background`, `--translation ed[,ed]`, `--aspect`,
       `--font`; `.mp4` output when a background is set; batch support.
10. [ ] Tests (style round-trip, translations, fonts, renderer layouts,
       ffmpeg command, presets, editor endpoints, stock client mocked) +
       ruff; real render of Region-2 in two styles; docs (CLAUDE.md).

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

