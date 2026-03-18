# Claude Code — Build Instructions for QVP

## What This Project Is

A Python pipeline that turns raw Taraweeh prayer recordings into polished videos with word-by-word highlighted Quran text. Read the full architecture in `docs/` before building.

## Key Docs (READ THESE FIRST)

1. `docs/pipeline-v3-complete.md` — **Master architecture**: word-level highlighting, mistake tracking, theme UI, repo structure, data flow
2. `docs/pipeline-v2-models-and-effects.md` — **Models & audio effects**: all model choices (Tarteel Whisper, faster-whisper), audio effects chain (pedalboard, noisereduce), per-reciter profiles, cost analysis
3. `docs/taraweeh-pipeline-architecture.md` — **Original v1 pipeline**: stage-by-stage breakdown, segment classification, ayah detection algorithm
4. `docs/word-highlight-mockup.html` — **Visual reference**: interactive mockup of the glow sweep word highlighting
5. `docs/ayah-mockups.html` — **Visual comparison**: Approach A (screenshot) vs Approach B (custom rendered — chosen)

## Architecture Decisions (Already Made)

These are locked in — do not re-ask or redesign:

| Decision | Choice |
|----------|--------|
| Al-Fatiha | Full word-by-word highlight every rakat |
| Bismillah between surahs | Decorative "Now entering Surah X" transition card |
| Ameen after Al-Fatiha | Brief decorative "Ameen" card (keep audio) |
| Resolution | 1920x1080 (16:9 landscape) |
| Surah detection | Auto-detect, manual override in config |
| Congregation noise | Keep Ameen audio, suppress other noise |
| Skipped word | Glow sweep jumps forward, skipped word goes dim→passed |
| Skipped ayah | Skip visual entirely (don't show unrecited ayahs) |
| Reciter mistakes/repeats | Visual holds position (forward-only cursor), never jumps backward |
| Highlight style | Underline glow sweep (golden underline sweeps across active word) |
| Review checkpoints | Block and wait (pipeline pauses, browser opens) |
| Target GPU | NVIDIA 6-8 GB VRAM (base model default) |
| Batch mode | One recording at a time |
| Theme UI | Appears at start (pick preset) AND after ayah detection (live preview) |
| Audio effects | Per-reciter profiles with universal defaults, using pedalboard + noisereduce |

## Build Order

Build and test each stage independently before integrating:

### Stage 1: `qvp/audio/silence.py`
- Use pydub to load audio and detect silence
- Output: list of segments with (start_ms, end_ms, type, duration)
- See `docs/taraweeh-pipeline-architecture.md` Stage 1

### Stage 1.5: `qvp/audio/effects.py` + `qvp/audio/effects_chain.py` + `qvp/audio/normalize.py`
- Build the effects engine using pedalboard + noisereduce + pyloudnorm
- Per-reciter override system: load universal defaults, deep-merge reciter profile
- Special handling: preserve congregation "Ameen" (detect and protect from noise reduction)
- See `docs/pipeline-v2-models-and-effects.md` Section 3

### Stage 2: `qvp/transcribe/whisper_runner.py` + `qvp/transcribe/rakat_detector.py`
- Use faster-whisper with tarteel-ai/whisper-base-ar-quran
- Transcribe each audio segment with word_timestamps=True
- Classify: recitation / takbeer / tashahhud / silence / ameen
- Detect rakat boundaries (Al-Fatiha detection is the key signal)
- See `docs/taraweeh-pipeline-architecture.md` Stage 2

### Stage 3: `qvp/transcribe/ayah_detector.py` + `qvp/transcribe/word_aligner.py` + `qvp/transcribe/mistake_tracker.py`
- Ayah detection: fuzzy match Whisper text against PyQuran DB (constraint propagation algorithm from quran-ai-transcriping project)
- Word alignment: DTW to align Whisper word timestamps to canonical Quran words
- Mistake tracker: forward-only cursor, log repeats/skips, never backward visual movement
- See `docs/pipeline-v3-complete.md` Sections 1, 2, 8

### Stage 4: `qvp/visuals/frame_renderer.py` + `qvp/visuals/word_highlight.py` + `qvp/visuals/transitions.py` + `qvp/visuals/layout.py`
- Render 1920x1080 frames at 30fps using Pillow
- Arabic text: Amiri font, proper reshaping with arabic-reshaper + python-bidi
- Word states: upcoming (dim), active (gold + glow underline sweep), passed (medium + faded underline)
- Transitions: dissolve between ayahs, fade-to-black between surahs/rakats
- Special frames: Bismillah card, Ameen card, rakat label
- See `docs/pipeline-v3-complete.md` Sections 1, 3, 4 and `docs/word-highlight-mockup.html`

### Stage 5: `qvp/compose/assembler.py` + `qvp/compose/ffmpeg_runner.py`
- Concatenate trimmed audio segments with crossfade
- Combine frame sequence + audio via ffmpeg
- Output one .mp4 per 2-rakat set
- See `docs/pipeline-v3-complete.md` Section 7

### UI: `qvp/ui/server.py` + templates
- Flask server for review checkpoints and theme customization
- Checkpoint 1: segment classification review (waveform + audio players + toggles)
- Checkpoint 2: ayah boundary review (audio player + word timeline + confidence indicators)
- Theme picker: preset selection + custom color picker + live preview
- See `docs/pipeline-v3-complete.md` Section 4

### Quran Data: `qvp/quran/api.py` + `qvp/quran/cache.py` + `qvp/quran/word_db.py`
- Fetch from Al Quran Cloud API, cache as local JSON
- Word-level database from tanzil.net or quranwords.net
- Provide lookup: get_ayah_words(surah, ayah) → list of canonical words with diacritics

## Theme System

8 preset themes in `qvp/visuals/themes/` as YAML files. See `docs/pipeline-v3-complete.md` Section 4 for the full theme schema and preset descriptions.

## Testing

Write tests in `tests/` for each stage. Use `tests/fixtures/` for sample audio and expected outputs. Run with `pytest`.

## Key Libraries

| Library | Purpose | Import |
|---------|---------|--------|
| faster-whisper | Speech recognition | `from faster_whisper import WhisperModel` |
| pedalboard | Audio effects | `from pedalboard import Compressor, Reverb, ...` |
| noisereduce | Noise removal | `import noisereduce as nr` |
| pyloudnorm | Loudness normalization | `import pyloudnorm as pyln` |
| pydub | Audio I/O | `from pydub import AudioSegment` |
| Pillow | Frame rendering | `from PIL import Image, ImageDraw, ImageFont` |
| arabic-reshaper | Arabic shaping | `import arabic_reshaper` |
| python-bidi | RTL text | `from bidi.algorithm import get_display` |
| pyquran | Quran text DB | `import pyquran` |
| python-Levenshtein | Fuzzy matching | `import Levenshtein` |
| dtw-python | Word alignment | `from dtw import dtw` |
| flask | Review UI | `from flask import Flask` |
