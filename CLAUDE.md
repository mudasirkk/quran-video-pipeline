# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Quran Video Pipeline (QVP) turns a raw prayer recording (Taraweeh, Qiyam, or
regular salah) into a **true-alpha overlay video** containing **only the
recited portions** — ayah-by-ayah follow-along text on a transparent
background, ready to drop over real footage. Non-recitation (ruku, sujood,
takbeer, tashahhud, quiet rakahs, silence) is removed automatically. 100%
local, free by default.

See `docs/prayer-overlay-redesign-plan.html` for the full design and roadmap.

## Commands

```bash
# Setup
pip install -r requirements.txt
# (first run downloads the Whisper model; fonts via fonts/download_fonts.sh)

# Produce an overlay (the whole product)
python -m qvp.overlay.cli prayer.m4a -o overlay.mov     # ProRes 4444 alpha
python -m qvp.overlay.cli prayer.m4a --webm             # VP9 alpha
python -m qvp.overlay.cli prayer.m4a --no-translation
python -m qvp.overlay.cli prayer.m4a --loudness -14     # montage audio LUFS (default -16; --no-normalize keeps source level)
python -m qvp.overlay.cli prayer.m4a --audio-edit       # clean up audio in browser first (replaces Audacity)
python -m qvp.overlay.cli --word-stream output/word_stream.json --no-encode  # re-run detection only

# Visual styles (fonts, translations, layout, backgrounds) — background → .mp4
python -m qvp.overlay.cli prayer.m4a --style-edit                 # browser style editor, live preview
python -m qvp.overlay.cli prayer.m4a --style-preset "Night sky"   # or --style style.json
python -m qvp.overlay.cli prayer.m4a --background builtin:geometric --translation en.sahih,ur.jalandhry --aspect 9:16
python -m qvp.overlay.cli --list-styles                            # presets, built-in backgrounds, fonts

# Batch: 2+ recordings (or a folder) → one overlay each, sequential,
# isolated in output/<slug>/, streamed as each finalizes (qvp/overlay/batch.py)
python -m qvp.overlay.cli night1.m4a night2.m4a --out-dir output
python -m qvp.overlay.cli recordings/ --webm

# Tests
pytest tests/                                  # all
pytest tests/test_overlay_aligner.py -v        # the accuracy core
```

## Architecture

One linear pipeline lives in `qvp/overlay/`:

```
transcribe → align to Quran corpus → merge recitation runs → render RGBA → encode montage (alpha, or over a background)
```

| Step | Module | Output |
|---|---|---|
| Transcribe full audio (Whisper) | `qvp/transcribe/full_transcriber.py` (subprocess worker + `model_loader.py`; `chunking.py` cuts the audio at pauses into ≤20 s clips decoded in batch) | `word_stream.json` |
| **Locate recitation** (accuracy core) | `qvp/overlay/aligner.py` + `corpus.py` + `dhikr.py` | `AyahSpan`s |
| Merge spans → runs, derive rakats, cut audio | `qvp/overlay/montage.py` | `RecitationRun`s, `cuts.json` |
| Render text layer | `qvp/overlay/render.py` (HarfBuzz/FreeType via `textshape.py`; styled by `style.py`) | RGBA frames (piped) |
| Encode video | `qvp/overlay/encode.py` (+ `backgrounds.py` ffmpeg composite) | `overlay.mov` / `.webm`, or `.mp4` with a background |
| Orchestrate + CLI | `qvp/overlay/pipeline.py`, `cli.py` | `spans.json`, `runs.json`, `cuts.json`, overlay |
| Batch many recordings | `qvp/overlay/batch.py` | one overlay per recording under `output/<slug>/` |

**Batch mode:** passing 2+ recordings (or a folder) to the CLI runs them through
`run_overlay` **sequentially**, each in its own `output/<slug>/` subdir so the
fixed checkpoint filenames never collide. `run_batch` takes `on_item_start` /
`on_item_done` callbacks so results stream as each overlay finalizes; one bad
recording is marked `error` and the batch continues. The corpus is `lru_cache`d,
so it loads once and is reused across the whole batch.

**Data model** (`qvp/overlay/spans.py`): `Word` → `AyahSpan` → `RecitationRun`,
all JSON-serializable; `build_edl` emits the `cuts.json` edit-decision list.

**The accuracy core** is the key idea. The whole Quran is flattened into one
~77k-word sequence (`corpus.py`); the transcript is aligned to it with
anchor-seeded, recursive Smith–Waterman local alignment (`aligner.py`). A
reciter recites a *contiguous* slice, so this robustly identifies which ayahs
were recited and where. Recursion handles multiple corpus regions per
time-segment (e.g. Al-Fatiha + a surah in one rakat). Anything that doesn't
align to contiguous Quran (`dhikr.py` labels takbeer/tasbeeh/tashahhud) is
dropped — that *is* the skip-non-recitation behaviour.

**Supporting layers (reused):**
- `qvp/transcribe/` — full-audio Whisper transcription. Runs in a subprocess
  (`_transcribe_worker.py`) because CTranslate2's CUDA destructor can crash on
  cleanup; the worker writes `word_stream.json` before the model is freed.
- `qvp/quran/` — Quran text (`pyquran`), Arabic normalization
  (`text_utils.normalize_arabic`, used pervasively for matching), English
  translations and word DB (`api.py`, `word_db.py`).
- `qvp/audio/` — optional audio cleanup that replaces the Audacity step. An
  interactive single-page browser editor (`editor.py`, mirrors `review.py`) with
  a waveform, effect sliders (denoise/highpass/bass/treble/compressor/EQ/reverb/
  limiter/normalize/loudness via pedalboard + noisereduce + pyloudnorm), exact
  server-rendered A/B preview, and saveable named presets (`presets.py`,
  account-ready). `cli.py --audio-edit` runs it, then cleans the full file
  before transcription so the cleaned audio also feeds the montage.

**Visual styles:** a `Style` (`style.py`, JSON) describes aspect (16:9 / 9:16 /
1:1 / 4:5), text position, fonts, colours, outline/shadow/glow, a panel,
surah header / ayah marker, translations (any alquran.cloud edition via
`qvp/quran/translations.py`, plus transliteration) and a background
(`none` = transparent overlay, colour, gradient, image, looping video, or a
generated built-in from `backgrounds.py`). Python renders only the text
layer; ffmpeg composites it over the background in one filter graph.
Fonts: `fonts.py` catalog of OFL fonts downloaded on demand + custom
TTF/OTF; non-Latin translation lines get a matching Noto font. Stock media:
`stock.py` (Pexels / Pixabay, needs `PEXELS_API_KEY` / `PIXABAY_API_KEY`).
Named styles: `style_presets.py` (`~/.qvp/style_presets.json`).

**Layout = elements.** The text layer is made of elements — `header`,
`number` (2:255 label), `arabic`, and `tr:<edition>` per translation (or one
`translations` group). `layout_mode="auto"` stacks them at `position`
(long ayahs shrink; translations never below a legible floor).
`layout_mode="custom"` gives each element a box (`Style.elements[key]`,
canvas fractions) and the text shrinks to fit its box, so no ayah can push
one element into another. Per-element size/colour/align overrides work in
both modes. Ayah marker: `label` / `inline` ﴿٢٥٥﴾ / `medallion` ۝ / `none`.

**Style editor** (`style_editor.py` + `editor_static/`, `--style-edit`):
canvas-first single-page app. Each element is rendered server-side as its
own PNG (`/api/render`, same renderer as the encode) and composited in the
browser, so drag / resize / snap / arrow-nudge are instant; the first drag
converts auto → custom using boxes from the longest sample ayah
(`custom_layout`). `/api/check` reports elements that overflow on any
sample. Templates, background (built-in, upload, stock), text, effects and
canvas tabs; undo/redo; animated guided tour (`tour.js`, first open + `?`).
The chosen style is saved as `<out-dir>/style.json`.

**Output is a trimmed montage:** the overlay's length equals total recitation
time; `cuts.json` lists the original-timeline in/out of each kept run so you
can re-trim your own footage to match.

## Conventions

- Dataclasses for structured data (`Word`, `AyahSpan`, `RecitationRun`).
- Arabic normalization via `qvp/quran/text_utils.py::normalize_arabic`.
- Confidence scores on spans (matched/canonical words) drive review flagging.
- Lazy imports for heavy deps (Whisper, pydub, ffmpeg) so the core imports cheap.
- Transparent by default: frames are RGBA, transparent except text; a
  background is opt-in (style) and switches the output to `.mp4`.
- Text goes through `textshape.py` (HarfBuzz + FreeType masks), never
  Pillow's `draw.text` — Pillow here has no libraqm.

## Tech stack

faster-whisper (Tarteel models) · pyquran · Pillow + uharfbuzz + freetype-py
(`qvp/overlay/textshape.py`: real OpenType shaping for any font and
script; display text is Uthmani from the local alquran.cloud cache via
`arabic_text.py`) · ffmpeg (ProRes 4444 / VP9 alpha, H.264 with
backgrounds) · pydub. Free by default;
runs locally on Mac/GPU/CPU or on a free Colab GPU. No cloud APIs required.

## Status / roadmap

Built: accuracy core, alpha render + encode, montage, CLI, review screen
(Phases 0–3), visual styles (fonts, translations, layouts, backgrounds,
style editor + presets). Validated end-to-end on a real 85-min Taraweeh recording
(11 rakats, Al-Baqarah 2:1–2:141 + Al-Fil): every recited ayah found; du'a
quotations of Quran flagged `drop` by `montage.flag_quotations`; rakats
numbered from each Al-Fatiha (`montage.starts_rakat`, Basmala optional).
Also checked on a second night (51:1–57:29, 504 ayahs) and a Sura Mulk video:
ayahs Whisper missed inside a passage are filled at confidence 0
(`aligner._fill_missed_ayahs`), so the review screen flags them.
Phase 5 polish built (green-screen style, opt-in word-by-word highlight).
Not yet: the hosted platform is built (private qvp-web repo) but not deployed
(needs the owner's accounts). See `orchestration/TODO.md`.

## Orchestration
**Any task greater than 3 steps requires a To-Do list in `orchestration/TODO.md`
and a plan approved by the user. Trivial tasks (≤3 steps) can be done automatically.**
- `orchestration/TODO.md` — active to-do items (remove when completed)
- `orchestration/LEARNING.md` — AI agent learnings from user feedback (keep concise)
