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
- [x] End-to-end: render a known ayah → `overlay.mov`, verify it keys over footage
      (2026-12-02: ProRes 4444 over test footage, only the text area changes)

## Phase 1 — Accuracy core: corpus-wide local alignment (make-or-break)
- [x] `qvp/overlay/corpus.py` — flat 77k-word Quran corpus index, (surah,ayah,idx) tagged
- [x] `qvp/overlay/dhikr.py` — dhikr lexicon (takbeer/tasbeeh/tashahhud/salam) matcher
- [x] `qvp/overlay/aligner.py` — anchor-seeded Smith–Waterman → labeled ayah spans
- [x] Drop non-recitation automatically (anything not aligned to contiguous Quran)
- [x] Validated on a real 85-min Taraweeh recording (Region-2.wav): 0 missed ayahs
- [x] Validate on 2–4 more recordings (different reciters / rooms). Done:
      a second 88-min night (51:1–57:29 + Al-Ikhlas, 504 ayahs, every one found
      after the fixes below) and a 6-min Sura Mulk video (67:1–30, all found)
      + 21 masjid recordings, 9 reciters, Nights 17–20 (shared Drive folder).
      Nights 17/19/20: one continuous passage each, every Fatiha found, and the
      reciters' passages join up across files. Night 17 checked against the
      hand-made edits: 60/60 sampled ayahs match. Browser vs desktop on the
      88-min night: same 499 ayahs, starts 100 ms apart (median).
      Browser: Sura Mulk all 30 ayahs; hard Night 18 clip 44 of the desktop's 46.
      Night 18 (quiet, garbled transcription): rakat openings now recovered
      (Fatiha + first ayahs) where enough words survive; many ayahs stay
      flagged low confidence for review. BrAyyub 18 part 1's Fatiha is too
      garbled to recover.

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

## Phase 4 — Web app: free on your device, paid in the cloud  (revised 2026-11-29, AWAITING APPROVAL)
Supersedes docs/phase4-paid-platform-plan.html (to be rewritten once approved).
Measured on Region-2 (85 min recording → 48:38 montage, RTX 2060 / 12 threads):
- Transcription (whisper-base-ar-quran) runs 20× realtime on CPU alone → GPU optional
- Render + encode is the real cost: 25–34 min per night; ProRes 4444 = 66 GB,
  MP4 with background = 0.6–1.5 GB
Model (no local app; everything on the website):
- Free, "on this device": the browser does the heavy work. Transcription runs
  in a Web Worker (Tarteel model as ONNX, WebGPU or WASM); only the words go to
  the server, which aligns them (same Python) and renders the text layers (the
  style editor's existing per-element PNGs). The browser composites the layers
  and encodes MP4 / WebM with WebCodecs, plus the editor pack. The recording
  never leaves the device; server cost per night is a fraction of a cent.
  Best on desktop Chrome / Edge; the tab stays open while it works.
- Paid "Cloud": upload once, close the tab, get an email. Fast parallel render,
  phones / tablets / old laptops, a whole Ramadan as a batch, full audio
  cleanup, storage + share links, teams. Credits per recording-hour + Ramadan
  pass + annual; merchant of record (Paddle or Stripe Managed Payments).
- Engine stays MIT/public; website, browser engine, cloud and billing in a private repo.
Target: paid MVP live before Ramadan 2027 (~8 Feb); beta with masjid teams in January.

- [x] 4a Spike (make-or-break): GO. Region-2 (85 min) in Chrome on this PC:
      - Transcription (WASM/CPU): 16.0 min (fp32, 8 threads), 14.1 min (q8, 4 threads,
        100 MB model). All 152 ayahs, same 212 spans / 44-45 runs as Python,
        timings within 0.1 s median. WebGPU was slower (2.7x vs 3.6x on a sample).
      - Needed: ONNX export with decoder cross-attentions; CTranslate2's default
        alignment heads (layers 3-5); repair each clip's last-word end (broken in
        transformers.js) and shift word times -0.24 s
      - Video (WebCodecs H.264 + mediabunny): full 48.6-min MP4 over the geometric
        background in 4.1 min (12x realtime; Python took 25 min), 961 MB at 2.5 Mbps,
        audio in sync (0 ms). Transparent VP9 WebM works (alpha_mode=1), 3x realtime
      - Open: loudness normalisation in the browser, streaming audio decode
        (whole file is held in memory), resume after a reload, Safari / Firefox,
        a real low-end laptop, batching short clips for more speed
- [x] 4b Render speed-up. Measured: drawing frames is not the cost (956 fps);
      the encoders are. Transparent WebM: realtime VP9, 0.76x -> 4.07x realtime
      (5.4x faster, same look). MP4 over a background: x264 veryfast, 3.06x ->
      3.84x, SSIM 0.994. ProRes 4444 stays ~1.5x (one encoder already uses all
      cores; 4 side by side was no faster). Montage can be encoded in parts with
      the background carried across joins (`encode_part` / `join_parts`,
      frame-identical to one pass) so a cloud render can spread over machines.
      Fixed: `--webm` with audio never worked (AAC in WebM) -> Opus
- [ ] 4c Outputs for editors: "editor pack" (transparent PNG per ayah + timeline
      file for Premiere / Resolve / Final Cut + SRT), MP4, WebM alpha
- [ ] 4d+4e Free flow on the website (started 2026-12-02, user: "start building").
      Private code in C:\Users\mudas\Documents\qvp-web (separate repo, no remote yet;
      the engine repo is public). Plain ES modules, no build step (static hosting).
  - [ ] M1 Local end-to-end, no accounts:
    - [x] Engine: style editor works under a URL prefix (relative URLs) and can
          send the page back to the project after saving
    - [x] Server (qvp-web/server): projects on disk; words → align; spans/runs;
          per-ayah layer PNG + timeline; background clip; style editor mounted per
          project; model files; COOP/COEP headers
    - [x] Browser: pick recording → streaming decode to 16 kHz (mediabunny, no
          whole-file buffer) → chunk → worker transcription with progress/ETA
    - [x] Browser: results (surahs, ayahs, rakats) → style → render MP4 over the
          background or transparent WebM, audio cut + loudness to -16 LUFS, written
          straight to a file the user picks
    - [x] Test on Region-2 (85 min m4a, Chrome, this PC): 152/152 ayahs, 212 spans,
          timings within 0.12 s median; transcription 16.5 min, video 5 min (10.6x
          realtime, 950 MB, -16.1 LUFS, peak -1.4 dB, length within 13 ms); style
          editor round-trip works. Runs: 52 vs Python's 44 (clip-end fix applied after
          the run; extra splits are 0.4-0.6 s breaths at the 400 ms merge limit)
  - [x] M2 Review page in the browser (audio played from the local file), editor pack
    - [x] Review: play each ayah from the local file, correct the number, nudge
          start/end (hear the edge), leave out / put back, "needs a look" filter;
          saving re-cuts the parts and redraws the layers (cache keyed on style +
          spans). Tested on Region-2 in Chrome
    - [x] Editor pack (engine `editor_pack.py`, CLI `--editor-pack`, website
          button): PNG per ayah, SRT (cut + original timing), FCP7 XML for
          Premiere / Resolve, FCPXML for Final Cut, cuts.json. 46 MB / 9 s for
          Region-2. Not yet opened in a real Premiere / Resolve / Final Cut
    - [x] Found in testing: a transformers.js word with a 13 s end turned 1:6
          inside out. Engine now cuts such word ends and the overlap tidy-up
          never inverts a span (Python results unchanged)
  - [x] M3 Resume after reload, unsupported-browser checks, low-end speed
    - [x] Words checkpointed every minute; after a reload choose the same file
          (name + size checked) and it carries on (tested: resumed at 4:08, no
          duplicate or out-of-order words at the join)
    - [x] Capability check: WebAssembly, WebCodecs encode/decode, file saving,
          an H.264 or VP9 encoder at the output size; notes for phones, 2-core
          machines, low memory, Safari (one thread), Firefox (less tested)
    - [x] Transparent WebM verified (alpha_mode=1, real alpha channel)
    - [x] Low-end stand-in: 1 thread is 1.6x slower than 4 on a 5600X
          (7 min in 136 s); a 2-core laptop needs about the recording's length
    - [ ] Not tested here: real Safari / Firefox, a real low-end laptop
  - [ ] M4 Accounts + hosting. Built and tested locally (qvp-web, 2026-12-02);
        only deploying is left, which needs the user's accounts:
    - [x] Projects owned by the signed-in account or this browser (signed
          cookie); Supabase sign-in (email link, Google), device projects move
          to the account; "Your recordings"
    - [x] Project store: disk or R2 (S3) synced to a per-container cache
    - [x] deploy/: Modal API app, Cloudflare Pages proxy + headers, model
          upload to R2, .env.example, step-by-step README
    - [ ] Deploy (Supabase, Cloudflare R2 + Pages, Modal, Squarespace CNAME)
- [x] 4f Cloud engine (code + local tests): multipart upload straight to R2,
      job on a Modal T4 (transcribe) with the render in parallel pieces on CPU
      machines, status page, e-mail (Resend), render-only redo after review,
      daily cleanup (30 / 90 days). Browser-tested end to end with a local
      runner (7-min recording: 29 s). Not run on Modal yet
- [x] 4g Billing (code + tests): ledger (SQLite / Supabase Postgres), holds
      settled to the real length, first cloud recording free, passes, monthly
      cap, Paddle checkout + signed webhook. Prices are placeholders: the
      user sets them and the Paddle price ids
- [ ] 4h Beta + launch: done: deletion, retention, credits / terms / privacy /
      refund pages (DRAFTS), Sentry (optional), /healthz, budget-alert notes.
      Left: legal review, licences (see qvp-web docs/licences.md: Saheeh
      International permission), beta with masjid teams
Before public launch:
- [x] Validate detection on more recordings: 24 recordings, 9+ reciters
- [ ] Licences for a paid service: translation editions, Tarteel models, fonts,
      ffmpeg build in the installer, Pixabay terms
Domain: the user owns one at Squarespace. Plan: app.<domain> as a CNAME at
Squarespace → Cloudflare Pages (no nameserver move); downloads via signed R2
links. Moving nameservers to Cloudflare only if needed later (copy existing
website + email records first).
Hosting ($0 to start): site on Cloudflare Pages; API on a Modal web endpoint
(or Render free); sign-in + database on Supabase (or Neon + separate auth);
files on R2 (spans/cuts JSON too, keeps the DB tiny). Measured: API needs
~110 MB RAM, aligning a night takes 0.5 s, a text-layer render 0.1 s.
Not Render's free Postgres (deleted after 30 days) or Oracle Always Free
(halved to 2 cores, idle instances reclaimed).
Accounts the user creates (Claude can't): auth provider, Modal,
Cloudflare R2, Postgres host, Paddle or Stripe

## Phase 5 — Polish
- [x] Opt-in word-by-word highlight (style `word_highlight` + colour; editor:
      Effects tab). The aligner keeps each word's time (heard, or placed between
      heard neighbours); each ayah is drawn twice (normal + lit) and a frame
      dims the other words and lights the current one inside its box. Engine
      and browser renders both; tested on real recordings
- [x] Green-matte fallback: built-in style "Green screen (for editing apps)" (MP4 on
      #00b140, crisp edges); transparent WebM works (audio fixed); translation /
      transliteration toggles already in the style editor

## Real-audio fixes (from the Region-2 validation run)
- [x] Pause-chunked transcription (long-form pass skipped 10-20 s stretches)
- [x] Rakats from any Fatiha ayah (silent Basmala) incl. Fatiha-only rakats
- [x] Flag du'a quotations / one-word collisions as `drop` (review can restore)
- [x] Uthmani text with diacritics, wrapped + auto-shrunk ayahs, wrapped translation
- [x] Translations were never passed to the encoder — wired
- [x] Montage audio loudness-normalized to -16 LUFS by default (two-pass ffmpeg
      loudnorm; `--loudness`, `--no-normalize`)
- [x] Quiet recordings amplified to speech level before Whisper (`level_for_asr`)
- [x] Second night: ayahs Whisper never transcribed (silence, or swallowed by
      one stretched word) are filled between their neighbours at confidence 0
      (`aligner._fill_missed_ayahs`); a refrain heard once goes to the right
      ayah (Al-Qamar 54:37/39, Ar-Rahman's repeated ayah); confidence counts
      only heard words; a long passage going back in the mushaf over a minute
      after the rakat's recitation is du'a (`montage.QUOTE_LATE_MS`, 37:180-182)
- [x] Drive recordings: pause chunks padded into each other made clips longer
      than the audio and faster-whisper crashed (12/21 files) — padding capped
- [x] Near-miss words count in alignment (rapidfuzz, similarity >= 0.6); local
      alignments start/end on exact words and need one exact word per ayah
- [x] Any gap between found ayahs of one passage (also into the next surah) is
      filled by aligning its heard words end to end against just the missing
      ayahs; refused across ruku/sujood (long silence, prayer dhikr, slow pace)
- [x] Browser Whisper stretches words over silence: refrains and a Fatiha
      that stops at 1:6 are handled
- [x] Rakat openings: a garbled Al-Fatiha and the ayahs before the first found
      one are recovered by aligning the heard words (`aligner._open_rakats`)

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

