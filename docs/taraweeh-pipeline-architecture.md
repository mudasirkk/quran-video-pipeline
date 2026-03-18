# Taraweeh Video Pipeline — Architecture Design

## Overview

A Python pipeline that takes a raw Taraweeh prayer recording (single audio file, 10 rakat) and produces 5 polished videos (one per 2-rakat set), each containing:

- Continuous Quran recitation with silence/non-recitation parts removed
- Ayah-by-ayah visual slides synced to the audio
- Clean transitions between ayahs

---

## Pipeline Stages

```
┌─────────────┐    ┌──────────────┐    ┌───────────────┐    ┌──────────────┐    ┌─────────────┐
│  1. INGEST   │───▶│ 2. CLASSIFY  │───▶│ 3. DETECT     │───▶│ 4. GENERATE  │───▶│ 5. COMPOSE  │
│  & SILENCE   │    │  SEGMENTS    │    │  AYAH BOUNDS  │    │  VISUALS     │    │  FINAL VIDEO│
│  DETECTION   │    │              │    │               │    │              │    │             │
└─────────────┘    └──────────────┘    └───────────────┘    └──────────────┘    └─────────────┘
     Audio              Audio             Timestamps           Images              Video
     ▼                  ▼                 ▼                    ▼                   ▼
  Split into         Label each        Match text to        Render ayah        Combine audio
  segments by        segment:          Quran DB to          frames as          + images into
  silence gaps       recitation vs     identify which       16:9 PNG/JPGs      timed video
                     non-recitation    ayah is being        with Arabic +
                                       recited              translation
```

---

## Stage 1: Ingest & Silence Detection

**Purpose:** Split the raw audio into segments separated by silence.

**Library:** `pydub` (or `ffmpeg` directly via `subprocess`)

**Logic:**
1. Load the full audio file
2. Detect silence using energy-based thresholds
3. Split into segments with metadata: `(start_ms, end_ms, is_silence, duration)`
4. Configurable parameters:
   - `min_silence_duration`: 800ms (shorter pauses within ayahs are NOT gaps)
   - `silence_threshold`: -40 dBFS (adjustable based on recording quality)

**Output:** `segments.json`
```json
[
  {"id": 0, "start_ms": 0, "end_ms": 15200, "type": "audio", "duration_ms": 15200},
  {"id": 1, "start_ms": 15200, "end_ms": 18500, "type": "silence", "duration_ms": 3300},
  {"id": 2, "start_ms": 18500, "end_ms": 45600, "type": "audio", "duration_ms": 27100},
  ...
]
```

**Key decisions:**
- Silence threshold needs tuning per recording (background noise, mic quality)
- The pipeline should generate a waveform visualization with detected silences highlighted for manual review

---

## Stage 2: Classify Segments

**Purpose:** Label each audio segment as "recitation", "takbeer", "tashahhud", "dua", "rukoo/sujood silence", etc.

**Approach: Whisper + Heuristics**

1. Run OpenAI Whisper (or `faster-whisper`) on each audio segment to get Arabic text
2. Use heuristic classification:
   - **Takbeer**: detected text matches "الله أكبر" (very short, <2s)
   - **Tashahhud**: detected text matches known tashahhud phrases
   - **Recitation**: text matches Quran verses (cross-reference with Quran database)
   - **Long silence**: segments already marked as silence >3s (rukoo/sujood)
   - **Dua**: Arabic text that doesn't match Quran or known prayer phrases

3. Generate a classification report for human review

**Output:** `classified_segments.json`
```json
[
  {"id": 0, "start_ms": 0, "end_ms": 1200, "type": "takbeer", "text": "الله أكبر", "keep": false},
  {"id": 1, "start_ms": 1200, "end_ms": 3000, "type": "silence", "keep": false},
  {"id": 2, "start_ms": 3000, "end_ms": 62000, "type": "recitation", "text": "بسم الله...", "keep": true, "rakat": 1},
  ...
]
```

**Semi-automatic workflow:**
1. Pipeline auto-classifies and marks `keep: true/false`
2. Generates an HTML review page where you can listen to each segment, see its classification, and override
3. You confirm/correct, then the pipeline continues

---

## Stage 3: Detect Ayah Boundaries

**Purpose:** Within recitation segments, identify where each ayah starts and ends.

**Approach: Whisper transcription + Quran text matching**

1. **Transcribe** all recitation segments with Whisper using word-level timestamps (`word_timestamps=True`)
2. **Fuzzy match** the transcribed text against the known Quran text database
   - Use the Al Quran Cloud API (`quran-uthmani` edition) or a local JSON file from `risan/quran-json`
   - Algorithm: sliding window fuzzy string matching (Levenshtein distance or similar)
   - Whisper's Arabic transcription won't be perfect — fuzzy matching handles this
3. **Identify ayah transitions** by finding where the matched text crosses an ayah boundary
4. **Map timestamps** from Whisper's word-level output to ayah boundaries

**Output:** `ayah_timeline.json`
```json
{
  "rakat_set": 1,
  "surah": "Al-Baqarah",
  "surah_number": 2,
  "ayahs": [
    {"surah": 2, "ayah": 1, "start_ms": 3000, "end_ms": 8500, "confidence": 0.92},
    {"surah": 2, "ayah": 2, "start_ms": 8500, "end_ms": 15200, "confidence": 0.88},
    {"surah": 2, "ayah": 3, "start_ms": 15200, "end_ms": 24000, "confidence": 0.95},
    ...
  ]
}
```

**Semi-automatic workflow:**
1. Pipeline detects ayah boundaries with confidence scores
2. Low-confidence boundaries (<0.7) are flagged for manual review
3. HTML review page lets you listen to the audio around each boundary and adjust timestamps
4. You confirm, pipeline continues

**Fallback for difficult cases:**
- If the reciter reads multiple ayahs without pausing, Whisper + text matching still works because it matches on text content, not silence
- If Whisper badly mistranscribes, you can manually specify surah:ayah ranges and just mark timestamps

---

## Stage 4: Generate Visual Frames

**Purpose:** Create one image per ayah for the video overlay.

**Approach: Custom rendered (Approach B from mockups)**

**Data source:** Al Quran Cloud API
- Arabic (Uthmani script): `http://api.alquran.cloud/v1/surah/{num}/quran-uthmani`
- English translation: `http://api.alquran.cloud/v1/surah/{num}/en.sahih`
- Cache locally as JSON files so you only fetch once per surah

**Rendering:** Python `Pillow` (PIL) or HTML-to-image via `playwright`

**Template design (16:9, 1920x1080):**
```
┌──────────────────────────────────────────────────────┐
│                  SURAH AL-BAQARAH                    │  ← surah name, small caps
│                     Ayah 2                           │  ← ayah number
│  ─────────────────────────────────────────────────   │  ← ornamental divider
│                                                      │
│     ذَٰلِكَ ٱلْكِتَـٰبُ لَا رَيْبَ ۛ فِيهِ          │  ← Arabic text (Amiri font, gold)
│          ۛ هُدًى لِّلْمُتَّقِينَ                      │
│                                                      │
│  This is the Book, there is no doubt in it,          │  ← English translation (lighter)
│  a guidance to the Godwary.                          │
│                                                      │
│  ─────────────────────────────────────────────────   │  ← ornamental divider
│  ▓▓▓▓▓▓▓▓▓▓▓░░░░░░░░░░░░░░░░░░░░░░  2/286          │  ← progress bar
└──────────────────────────────────────────────────────┘
     Dark blue/navy background with subtle geometric pattern
```

**Font choices:**
- Arabic: **Amiri** (open source, beautiful Naskh style with full tashkeel support)
- English: **Inter** or **Lato** (clean, readable sans-serif)

**Output:** `frames/` directory
```
frames/002_002_al-baqarah_ayah_001.png
frames/002_002_al-baqarah_ayah_002.png
frames/002_002_al-baqarah_ayah_003.png
...
```

---

## Stage 5: Compose Final Video

**Purpose:** Combine the trimmed audio with the ayah frames into the final video files.

**Library:** `ffmpeg` via `subprocess`

**Process for each 2-rakat set:**

1. **Concatenate kept audio segments** (recitation only) into a continuous audio track
   - Apply short crossfade (50-100ms) between segments to avoid harsh cuts
2. **Build image sequence** with timing from `ayah_timeline.json`
   - Each ayah frame is shown for the duration of that ayah
   - Fade transition between frames (300ms dissolve)
3. **FFmpeg command** to combine:
   ```bash
   ffmpeg -f concat -i image_list.txt -i audio_track.m4a \
     -c:v libx264 -vb 4000k -c:a aac -ab 192k \
     -vf "fps=30" -pix_fmt yuv420p \
     output_rakat_1-2.mp4
   ```

**Output:** 5 video files
```
output/taraweeh_rakat_01-02.mp4
output/taraweeh_rakat_03-04.mp4
output/taraweeh_rakat_05-06.mp4
output/taraweeh_rakat_07-08.mp4
output/taraweeh_rakat_09-10.mp4
```

---

## Project Structure

```
taraweeh-pipeline/
├── pipeline.py              # Main orchestrator — runs all stages
├── config.yaml              # User configuration (paths, thresholds, surah info)
├── stages/
│   ├── __init__.py
│   ├── silence_detect.py    # Stage 1: silence detection & splitting
│   ├── classify.py          # Stage 2: segment classification
│   ├── ayah_detect.py       # Stage 3: ayah boundary detection
│   ├── frame_gen.py         # Stage 4: visual frame generation
│   └── compose.py           # Stage 5: final video composition
├── quran_data/
│   ├── fetch_quran.py       # Download & cache Quran text from API
│   └── cache/               # Cached surah JSON files
├── review/
│   ├── review_server.py     # Local web server for semi-automatic review
│   └── templates/           # HTML templates for review pages
├── fonts/
│   └── Amiri-Regular.ttf    # Arabic font
├── assets/
│   └── background.png       # Frame background template
├── requirements.txt
└── README.md
```

---

## Config File (config.yaml)

```yaml
# Input
input_audio: "taraweeh_night_15.m4a"
prayer_type: "taraweeh"
rakat_count: 10
rakat_per_video: 2

# Silence detection
silence_threshold_dbfs: -40
min_silence_duration_ms: 800
min_segment_duration_ms: 500

# Whisper
whisper_model: "large-v3"    # best Arabic accuracy
whisper_language: "ar"

# Quran data
surahs_recited:              # Optional: if you know what was recited
  - {surah: 2, start_ayah: 1, end_ayah: 20}
  - {surah: 2, start_ayah: 21, end_ayah: 40}

# Visual
resolution: [1920, 1080]
background_color: "#050d1a"
arabic_font: "fonts/Amiri-Regular.ttf"
arabic_font_size: 72
arabic_color: "#e8d5a3"
english_font_size: 32
english_color: "#8899bb"
show_translation: true
show_transliteration: false
fade_duration_ms: 300

# Output
output_dir: "output/"
video_codec: "libx264"
video_bitrate: "4000k"
audio_codec: "aac"
audio_bitrate: "192k"
```

---

## Dependencies

```
# requirements.txt
openai-whisper       # or faster-whisper for GPU acceleration
pydub                # audio processing & silence detection
Pillow               # image generation for frames
requests             # API calls to Al Quran Cloud
python-Levenshtein   # fuzzy text matching for ayah detection
pyyaml               # config file parsing
flask                # local review server
ffmpeg-python        # ffmpeg wrapper (optional, can use subprocess)
numpy                # audio analysis
arabic-reshaper      # proper Arabic text shaping for Pillow
python-bidi          # bidirectional text support for Arabic rendering
```

---

## Semi-Automatic Review Workflow

The pipeline pauses at two checkpoints for your review:

### Checkpoint 1: After Stage 2 (Segment Classification)
A local web page opens showing:
- Waveform of the full audio with colored regions (green = recitation, red = removed)
- Each segment listed with: audio player, detected text, classification, keep/remove toggle
- Rakat boundary markers (drag to adjust)
- "Confirm & Continue" button

### Checkpoint 2: After Stage 3 (Ayah Detection)
A local web page opens showing:
- For each rakat set: list of detected ayahs with timestamps
- Audio player that highlights the current ayah as it plays
- Confidence indicators (green/yellow/red)
- Ability to split, merge, or adjust ayah boundaries
- "Confirm & Continue" button

---

## Rakat Detection Strategy

Since Taraweeh follows a predictable structure, we can detect rakat boundaries by looking for the pattern:

```
[Takbeer] → [Al-Fatiha recitation] → [Surah recitation] → [Takbeer (rukoo)] →
[Silence (rukoo)] → [Tasmi'/Tahmid] → [Silence (sujood)] → [Takbeer] →
[Silence (sujood)] → [Takbeer] → ...repeat for rakat 2...
[Tashahhud] → [Salaam]
```

The **Al-Fatiha detection** is the strongest signal — every rakat starts with Al-Fatiha. Whisper + text matching will reliably catch this, giving us clear rakat boundaries.

---

## How It All Fits Together — End to End

```
You:  Place taraweeh_night_15.m4a in the input folder
      Run: python pipeline.py

Step 1: "Detecting silence..."           → segments.json
Step 2: "Classifying segments..."        → classified_segments.json
        ⏸ REVIEW: Opens browser with segment review page
        You verify/correct classifications, click "Confirm"

Step 3: "Detecting ayah boundaries..."   → ayah_timeline.json
        ⏸ REVIEW: Opens browser with ayah boundary review page
        You verify/correct boundaries, click "Confirm"

Step 4: "Generating visual frames..."    → frames/*.png
Step 5: "Composing final videos..."      → output/*.mp4

Done!  5 videos ready in output/
```

---

## Future Enhancements

- **Batch mode**: Process multiple nights with a single config
- **Template themes**: Multiple visual styles (dark, light, parchment, etc.)
- **Auto-surah detection**: Identify which surahs were recited without manual input
- **YouTube upload integration**: Auto-upload with chapters and description
- **Quranplayer.com screenshot mode**: Fallback visual option using Playwright
- **Reciter voice profiles**: Train custom Whisper adapter for specific imam's voice
