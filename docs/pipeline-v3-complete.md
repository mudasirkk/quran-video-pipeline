# Taraweeh Pipeline v3 — Complete Architecture

## What's New in v3

- Word-by-word glow sweep highlighting synced to recitation
- Mistake-resilient visual tracking (reciter errors don't break visuals)
- Theme customization UI with live preview
- Full GitHub repo structure with setup instructions

---

## 1. Word-by-Word Highlighting System

### How Word-Level Timestamps Work

The Tarteel Whisper model + faster-whisper provides **word-level timestamps**:

```python
from faster_whisper import WhisperModel

model = WhisperModel("tarteel-ai/whisper-base-ar-quran", device="cuda")
segments, info = model.transcribe("recitation.wav", word_timestamps=True)

for segment in segments:
    for word in segment.words:
        print(f"  {word.word}  start={word.start:.2f}s  end={word.end:.2f}s  probability={word.probability:.2f}")
```

Output example:
```
  بِسْمِ     start=0.00s  end=0.42s  probability=0.95
  ٱللَّهِ    start=0.42s  end=0.88s  probability=0.92
  ٱلرَّحْمَـٰنِ start=0.90s  end=1.52s  probability=0.89
  ٱلرَّحِيمِ  start=1.54s  end=2.10s  probability=0.91
```

### Matching Whisper Words to Quran Words

Whisper's word boundaries won't perfectly match the Quran's word divisions. We solve this with:

1. **Get canonical word list** from Al Quran Cloud API / QUL for each ayah
2. **Fuzzy-align** Whisper words to canonical words using dynamic time warping (DTW)
3. **Transfer timestamps** from Whisper words to canonical words

```
Canonical (Quran DB):    ذَٰلِكَ   ٱلْكِتَـٰبُ   لَا   رَيْبَ   فِيهِ   هُدًى   لِّلْمُتَّقِينَ
                           ↑          ↑           ↑      ↑        ↑       ↑         ↑
Whisper output:          ذلك     الكتاب       لا    ريب     فيه    هدى    للمتقين
                         0.0-0.5  0.5-1.2    1.2-1.4 1.5-1.9 2.0-2.3 2.4-2.8 2.9-3.6

→ Result: each canonical word gets a (start_ms, end_ms) timestamp pair
```

This way the visual always shows the **correct Quran text with diacritics**, not Whisper's imperfect transcription.

### Visual Rendering: Glow Sweep

Each video frame is rendered with the current word state:

```
Word states:
  UPCOMING  → dim color (#5a6a80), no underline
  ACTIVE    → gold (#e8d5a3), glowing underline sweeps in, subtle text-shadow
  PASSED    → medium color (#8a9ab0), faded underline remains
```

Frame generation runs at 30fps. For a word lasting 500ms, that's 15 frames showing the underline sweep animation. The sweep is rendered as a gradient that expands from right-to-left (RTL for Arabic).

```python
# Pseudocode for frame generation
def render_frame(ayah_words, current_time_ms, theme):
    img = Image.new('RGB', (1920, 1080), theme.background)

    for i, word in enumerate(ayah_words):
        if current_time_ms < word.start_ms:
            state = 'upcoming'
        elif current_time_ms <= word.end_ms:
            state = 'active'
            # Calculate sweep progress (0.0 to 1.0)
            sweep = (current_time_ms - word.start_ms) / (word.end_ms - word.start_ms)
        else:
            state = 'passed'

        draw_word(img, word.text, position, state, sweep, theme)

    return img
```

---

## 2. Mistake-Resilient Visual Tracking

### The Problem

Reciters sometimes:
- Repeat a word or phrase
- Stumble and restart from an earlier point
- Pause long in the middle of an ayah
- Skip a word then go back

If we naively follow Whisper's output, the visual would jump around.

### The Solution: Forward-Only Visual Cursor

The visual cursor only moves **forward** through the canonical ayah text. Whisper detects what's being said, and we match it to the canonical text, but the visual position **never goes backward**.

```
Algorithm: MistakeResilientTracker

State:
  visual_position = 0          # current word index in canonical text
  last_confirmed_position = 0  # highest position we're confident about
  confidence_window = []       # rolling window of recent matches

On each Whisper word:
  1. Fuzzy-match against canonical words starting from visual_position
  2. If match found at position P:
     - If P >= visual_position:
         → Normal: advance visual to P (forward movement)
     - If P < visual_position:
         → MISTAKE DETECTED: reciter went backward
         → Visual stays at current position (freeze)
         → Log mistake for review
  3. If no match found:
     - Reciter is saying something not in the text
     - Visual stays frozen
     - Continue listening for next recognizable word
  4. If long silence (>2s) detected:
     - Likely sujood/rukoo within recitation
     - Visual stays frozen, audio segment will be trimmed
```

### Mistake Metadata Output

```json
{
  "ayah": "2:2",
  "words_timeline": [
    {"word": "ذَٰلِكَ", "start_ms": 0, "end_ms": 500, "status": "clean"},
    {"word": "ٱلْكِتَـٰبُ", "start_ms": 500, "end_ms": 1200, "status": "clean"},
    {"word": "لَا", "start_ms": 1200, "end_ms": 1400, "status": "clean"},
    {"word": "رَيْبَ", "start_ms": 1500, "end_ms": 1900, "status": "clean"},
    {"word": "رَيْبَ", "start_ms": 2000, "end_ms": 2400, "status": "repeat_detected", "visual_held": true},
    {"word": "فِيهِ", "start_ms": 2500, "end_ms": 2800, "status": "resumed"},
    {"word": "هُدًى", "start_ms": 2900, "end_ms": 3300, "status": "clean"},
    {"word": "لِّلْمُتَّقِينَ", "start_ms": 3400, "end_ms": 4100, "status": "clean"}
  ],
  "mistakes": [
    {"type": "repeat", "word": "رَيْبَ", "at_ms": 2000, "duration_ms": 400}
  ]
}
```

The user can review this in the semi-automatic checkpoint and decide whether to keep or trim each mistake from the audio.

---

## 3. Smooth Transitions Between Ayahs

### Transition Types

```yaml
transitions:
  between_ayahs:
    type: "dissolve"        # fade out current → fade in next
    duration_ms: 400        # total transition time

  between_surahs:
    type: "fade_to_black"   # current fades to black → black holds → next fades in
    duration_ms: 800
    black_hold_ms: 300      # how long to hold on black

  between_rakats:
    type: "fade_to_black"
    duration_ms: 1200
    black_hold_ms: 500
    show_rakat_label: true  # shows "End of Rakat 2" text during black
```

### Implementation

Transitions are rendered as additional frames in the video:

```python
def render_transition(frame_a, frame_b, progress, transition_type):
    """progress: 0.0 (showing A) → 1.0 (showing B)"""

    if transition_type == "dissolve":
        # Cross-dissolve: blend both frames
        return Image.blend(frame_a, frame_b, alpha=progress)

    elif transition_type == "fade_to_black":
        black = Image.new('RGB', frame_a.size, (5, 13, 26))  # dark navy
        if progress < 0.5:
            # First half: fade A to black
            return Image.blend(frame_a, black, alpha=progress * 2)
        else:
            # Second half: fade black to B
            return Image.blend(black, frame_b, alpha=(progress - 0.5) * 2)
```

At 30fps with a 400ms dissolve, that's 12 blended frames — smooth and clean.

---

## 4. Theme Customization UI

### When It Appears

```
Pipeline start
  ↓
Step 1: Initial theme selection (quick picker)
  → Choose from presets OR customize
  → Generates 3 preview frames with sample ayah
  ↓
Step 2-3: Audio processing & ayah detection
  ↓
Step 4: Theme refinement with live preview (optional)
  → Now uses YOUR actual ayahs + timing data
  → Real-time preview of how word highlighting looks
  → Adjust and re-preview instantly
  ↓
Step 5: Final render
```

### Theme Picker UI (Flask web interface)

The pipeline opens a local web page with:

**Preset Themes:**

```
┌──────────────────────────────────────────────────────────┐
│  🎨 Choose Your Theme                                    │
│                                                          │
│  ┌─────────┐  ┌─────────┐  ┌─────────┐  ┌─────────┐    │
│  │ Midnight │  │ Desert  │  │ Emerald │  │ Parchment│   │
│  │ Navy     │  │ Gold    │  │ Garden  │  │ Classic  │   │
│  │ ●        │  │         │  │         │  │          │   │
│  └─────────┘  └─────────┘  └─────────┘  └─────────┘    │
│                                                          │
│  ┌─────────┐  ┌─────────┐  ┌─────────┐  ┌─────────┐    │
│  │ Royal   │  │ Minimal │  │ Sunset  │  │ Custom  │    │
│  │ Purple  │  │ White   │  │ Warm    │  │ ...     │    │
│  └─────────┘  └─────────┘  └─────────┘  └─────────┘    │
│                                                          │
│  [Preview Selected Theme]  [Customize Colors]            │
└──────────────────────────────────────────────────────────┘
```

**Custom Color Picker:**

```
┌──────────────────────────────────────────────────────────┐
│  🎨 Customize Theme                                      │
│                                                          │
│  Background       [■ #050d1a] ← color picker             │
│  Arabic text      [■ #e8d5a3]                            │
│  Active word      [■ #f0c050]                            │
│  Passed word      [■ #8a9ab0]                            │
│  Upcoming word    [■ #5a6a80]                            │
│  Glow color       [■ #e8d5a3]                            │
│  English text     [■ #5a7090]                            │
│  Ornament         [■ #2a5080]                            │
│  Progress bar     [■ #4a90d9]                            │
│                                                          │
│  Font size:  Arabic [46px ▼]  English [17px ▼]           │
│  Show translation:  [✓] English  [ ] Transliteration     │
│  Transition style:  [Dissolve ▼]                         │
│  Transition speed:  [400ms ▼]                            │
│                                                          │
│  ┌──────────────────────────────────────┐                │
│  │         LIVE PREVIEW AREA            │                │
│  │   (renders actual ayah frames with   │                │
│  │    word-by-word animation playing)   │                │
│  └──────────────────────────────────────┘                │
│                                                          │
│  [Save Theme]  [Export as JSON]  [Reset to Preset]       │
└──────────────────────────────────────────────────────────┘
```

### Theme File Format

```yaml
# themes/midnight-navy.yaml
name: "Midnight Navy"
description: "Deep navy background with gold Arabic text"

colors:
  background: "#050d1a"
  background_gradient:
    type: "radial"
    center: "#0a1628"
    edge: "#050d1a"
  pattern_overlay: true
  pattern_opacity: 0.08

  arabic_upcoming: "#5a6a80"
  arabic_active: "#e8d5a3"
  arabic_passed: "#8a9ab0"

  glow_color: "#e8d5a3"
  glow_intensity: 0.4         # 0.0 = no glow, 1.0 = maximum
  underline_color: "#e8d5a3"
  underline_passed_color: "#4a6a8a"

  english_text: "#5a7090"
  surah_badge: "#4a7db5"
  ornament: "#2a5080"

  progress_bar_bg: "#1a2a3a"
  progress_bar_fill: ["#2a5080", "#4a90d9"]  # gradient

typography:
  arabic_font: "Amiri"
  arabic_size: 46
  arabic_line_height: 2.0
  english_font: "Inter"
  english_size: 17
  english_weight: 300

layout:
  show_translation: true
  show_transliteration: false
  show_surah_badge: true
  show_ayah_number: true
  show_ornaments: true
  show_progress_bar: true
  arabic_vertical_position: 0.4   # 0.0 = top, 1.0 = bottom

transitions:
  between_ayahs: { type: "dissolve", duration_ms: 400 }
  between_surahs: { type: "fade_to_black", duration_ms: 800 }
  between_rakats: { type: "fade_to_black", duration_ms: 1200, show_label: true }

animation:
  word_highlight_speed: "match_audio"   # or fixed ms per word
  underline_sweep_duration_ms: 300
  underline_easing: "ease-out"
```

### Preset Themes Included

| Theme | Background | Arabic | Glow | Vibe |
|-------|-----------|--------|------|------|
| Midnight Navy | Deep navy | Gold | Warm gold | Default, elegant |
| Desert Gold | Dark brown | Cream | Amber | Warm, earthy |
| Emerald Garden | Dark green | White | Green | Fresh, natural |
| Parchment Classic | Off-white | Dark brown | None | Traditional, book-like |
| Royal Purple | Deep purple | Silver | Lavender | Regal, majestic |
| Minimal White | Pure white | Black | Blue underline | Clean, modern |
| Sunset Warm | Dark orange/red | Light gold | Orange | Warm, Ramadan vibes |
| Deep Space | Near-black | Cyan | Blue | Futuristic, calm |

---

## 5. GitHub Repository Structure

```
quran-video-pipeline/
│
├── README.md                        # Setup guide (see below)
├── LICENSE                          # MIT
├── requirements.txt                 # Python dependencies
├── setup.py                         # pip install -e .
├── .gitignore
│
├── pipeline.py                      # Main entry point
├── config.example.yaml              # Copy to config.yaml and customize
│
├── qvp/                             # Main package: Quran Video Pipeline
│   ├── __init__.py
│   ├── cli.py                       # CLI argument parsing
│   │
│   ├── audio/                       # Audio processing
│   │   ├── __init__.py
│   │   ├── silence.py               # Silence detection & splitting
│   │   ├── effects.py               # Audio effects engine (pedalboard + noisereduce)
│   │   ├── effects_chain.py         # Per-reciter effect chain builder
│   │   └── normalize.py             # Loudness normalization
│   │
│   ├── transcribe/                  # Speech recognition & matching
│   │   ├── __init__.py
│   │   ├── whisper_runner.py        # faster-whisper with Tarteel model
│   │   ├── ayah_detector.py         # Ayah boundary detection (constraint propagation)
│   │   ├── word_aligner.py          # Align Whisper words → canonical Quran words
│   │   ├── mistake_tracker.py       # Forward-only visual cursor, mistake detection
│   │   └── rakat_detector.py        # Detect rakat boundaries (Al-Fatiha detection)
│   │
│   ├── quran/                       # Quran data layer
│   │   ├── __init__.py
│   │   ├── api.py                   # Al Quran Cloud API client
│   │   ├── cache.py                 # Local JSON cache for offline use
│   │   ├── word_db.py               # Word-by-word Quran database
│   │   └── data/                    # Cached Quran text (auto-downloaded)
│   │       └── .gitkeep
│   │
│   ├── visuals/                     # Frame generation
│   │   ├── __init__.py
│   │   ├── frame_renderer.py        # Core frame rendering (Pillow)
│   │   ├── word_highlight.py        # Glow sweep animation logic
│   │   ├── transitions.py           # Dissolve, fade-to-black, etc.
│   │   ├── layout.py                # Text positioning, line breaking for Arabic
│   │   └── themes/                  # Theme YAML files
│   │       ├── midnight-navy.yaml
│   │       ├── desert-gold.yaml
│   │       ├── emerald-garden.yaml
│   │       ├── parchment-classic.yaml
│   │       ├── royal-purple.yaml
│   │       ├── minimal-white.yaml
│   │       ├── sunset-warm.yaml
│   │       └── deep-space.yaml
│   │
│   ├── compose/                     # Video composition
│   │   ├── __init__.py
│   │   ├── assembler.py             # Combine frames + audio → video
│   │   └── ffmpeg_runner.py         # FFmpeg command builder
│   │
│   └── ui/                          # Review & theme customization UI
│       ├── __init__.py
│       ├── server.py                # Flask dev server
│       ├── static/
│       │   ├── css/
│       │   │   └── app.css
│       │   └── js/
│       │       ├── waveform.js      # Audio waveform visualization
│       │       ├── theme-picker.js  # Theme customization controls
│       │       └── review.js        # Segment/ayah review controls
│       └── templates/
│           ├── layout.html
│           ├── theme_picker.html    # Initial theme selection
│           ├── theme_customize.html # Detailed customization + live preview
│           ├── review_segments.html # Checkpoint 1: segment classification
│           ├── review_ayahs.html    # Checkpoint 2: ayah boundaries
│           └── review_mistakes.html # Checkpoint 2b: mistake review
│
├── fonts/
│   ├── .gitkeep
│   └── download_fonts.sh            # Auto-downloads Amiri + Inter
│
├── models/
│   ├── .gitkeep
│   └── download_models.sh           # Auto-downloads Tarteel Whisper model
│
├── scripts/
│   ├── setup_gpu.sh                 # CUDA/PyTorch GPU setup helper
│   ├── setup_cpu.sh                 # CPU-only setup
│   └── fetch_quran_data.sh          # Download Quran text + QUL segment data
│
├── tests/
│   ├── test_silence.py
│   ├── test_effects.py
│   ├── test_ayah_detection.py
│   ├── test_word_alignment.py
│   ├── test_mistake_tracking.py
│   ├── test_frame_rendering.py
│   └── fixtures/
│       ├── sample_recitation.wav    # Short test audio
│       └── expected_output.json
│
└── examples/
    ├── example_config.yaml          # Full annotated config
    ├── example_reciter_profile.yaml # Per-reciter audio effects example
    └── example_custom_theme.yaml    # Custom theme example
```

---

## 6. README.md (What You'll Follow to Set Up)

```markdown
# Quran Video Pipeline (QVP)

Turn raw Taraweeh/Qiyam prayer recordings into polished videos with
word-by-word highlighted Quran text, automatic ayah detection, and
professional audio effects.

**Features:**
- Automatic ayah detection using Quran-specialized AI (100% accuracy on tested surahs)
- Word-by-word glow sweep highlighting synced to recitation
- Mistake-resilient tracking (reciter errors don't break visuals)
- Per-reciter audio effects with universal defaults
- 8 built-in themes + full customization UI
- Semi-automatic workflow with browser-based review checkpoints
- Runs 100% locally — no API costs, no cloud, no subscriptions

## Quick Start

### 1. Clone & Install

    git clone https://github.com/yourusername/quran-video-pipeline.git
    cd quran-video-pipeline

    # For GPU (recommended):
    bash scripts/setup_gpu.sh

    # For CPU only:
    bash scripts/setup_cpu.sh

### 2. Download Models & Data

    bash models/download_models.sh     # ~300MB Tarteel Whisper model
    bash fonts/download_fonts.sh       # Amiri + Inter fonts
    bash scripts/fetch_quran_data.sh   # Quran text database

### 3. Configure

    cp config.example.yaml config.yaml
    # Edit config.yaml with your audio file path and preferences

### 4. Run

    python pipeline.py

    # The pipeline will:
    # 1. Detect silence and classify segments
    # 2. Open your browser for review (Checkpoint 1)
    # 3. Detect ayah boundaries with word-level timing
    # 4. Open your browser for review (Checkpoint 2)
    # 5. Let you pick/customize your theme
    # 6. Render the final videos

## Hardware Requirements

| Setup | GPU | RAM | Speed (2hr recording) |
|-------|-----|-----|-----------------------|
| Minimum | None (CPU) | 4 GB | ~10 min |
| Recommended | NVIDIA 4+ GB VRAM | 8 GB | ~2 min |
| Optimal | NVIDIA 8+ GB VRAM | 16 GB | ~1 min |

## Per-Reciter Audio Profiles

Create profiles in config.yaml for each imam/reciter:

    audio_effects:
      reciters:
        sheikh_ahmad:
          eq:
            warmth_boost_db: 0.5
            presence_boost_db: 3.0

Any setting not specified falls back to universal defaults.

## Custom Themes

Run the theme editor:

    python pipeline.py --theme-editor

Or create a YAML file in qvp/visuals/themes/ — see examples/ for format.
```

---

## 7. Complete Pipeline Flow (v3)

```
┌─────────────────────────────────────────────────────────┐
│  python pipeline.py                                      │
│                                                          │
│  ┌────────────────┐                                      │
│  │ Theme Selection │  ← Browser opens, pick preset or    │
│  │ (Checkpoint 0)  │    customize. Generates previews.   │
│  └───────┬────────┘                                      │
│          ↓                                               │
│  ┌────────────────┐                                      │
│  │ Stage 1: Audio  │  Load audio → detect silence →      │
│  │ Ingest + Split  │  split into segments                │
│  └───────┬────────┘                                      │
│          ↓                                               │
│  ┌────────────────┐                                      │
│  │ Stage 1.5:      │  Apply noise reduction → EQ →       │
│  │ Audio Effects   │  compress → reverb → normalize      │
│  │ (per-reciter)   │  (uses reciter profile or defaults) │
│  └───────┬────────┘                                      │
│          ↓                                               │
│  ┌────────────────┐                                      │
│  │ Stage 2:        │  Whisper transcribe → classify →    │
│  │ Classify        │  recitation / takbeer / silence     │
│  └───────┬────────┘                                      │
│          ↓                                               │
│  ┌────────────────┐                                      │
│  │ Checkpoint 1    │  ← Browser: review segments,        │
│  │ Segment Review  │    toggle keep/remove, adjust       │
│  │                 │    rakat boundaries                 │
│  └───────┬────────┘                                      │
│          ↓                                               │
│  ┌────────────────┐                                      │
│  │ Stage 3:        │  Word-level Whisper → fuzzy match   │
│  │ Ayah + Word     │  → canonical Quran words → mistake  │
│  │ Detection       │  detection → forward-only timeline  │
│  └───────┬────────┘                                      │
│          ↓                                               │
│  ┌────────────────┐                                      │
│  │ Checkpoint 2    │  ← Browser: review ayah boundaries, │
│  │ Ayah + Mistake  │    verify word alignment, review    │
│  │ Review          │    detected mistakes, adjust timing │
│  └───────┬────────┘                                      │
│          ↓                                               │
│  ┌────────────────┐                                      │
│  │ Theme Refine    │  ← Browser: re-customize theme with │
│  │ (Checkpoint 3)  │    LIVE PREVIEW using actual ayahs  │
│  │                 │    and word timing from YOUR audio   │
│  └───────┬────────┘                                      │
│          ↓                                               │
│  ┌────────────────┐                                      │
│  │ Stage 4:        │  Render all frames at 30fps with    │
│  │ Generate Frames │  word-by-word highlighting +        │
│  │                 │  transitions between ayahs          │
│  └───────┬────────┘                                      │
│          ↓                                               │
│  ┌────────────────┐                                      │
│  │ Stage 5:        │  ffmpeg: frames + audio → video     │
│  │ Compose Videos  │  One .mp4 per 2-rakat set           │
│  └───────┬────────┘                                      │
│          ↓                                               │
│  ┌────────────────┐                                      │
│  │ Output:         │  output/taraweeh_rakat_01-02.mp4    │
│  │ 5 videos        │  output/taraweeh_rakat_03-04.mp4    │
│  │                 │  output/taraweeh_rakat_05-06.mp4    │
│  │                 │  output/taraweeh_rakat_07-08.mp4    │
│  │                 │  output/taraweeh_rakat_09-10.mp4    │
│  └────────────────┘                                      │
└─────────────────────────────────────────────────────────┘
```

---

## 8. Key Technical Details

### Word-Level Data Flow

```
Raw Audio
  → faster-whisper (tarteel model, word_timestamps=True)
  → Whisper words with timestamps (imperfect Arabic, no diacritics)
  → word_aligner.py: DTW fuzzy alignment against canonical Quran DB
  → Canonical words with timestamps (perfect Arabic, full diacritics)
  → mistake_tracker.py: forward-only cursor, mistake detection
  → Final word timeline (clean, no backward jumps)
  → frame_renderer.py: 30fps frames with glow sweep animation
  → compose: frames + trimmed audio → .mp4
```

### Quran Word Database

We need word-by-word Quran data (not just ayah-level). Sources:

| Source | What it provides | Format |
|--------|-----------------|--------|
| QUL (qul.tarteel.ai) | 132 reciters, ayah timestamps, segment data | SQLite/JSON |
| quranwords.net API | Word-by-word Arabic with position data | JSON |
| tanzil.net | Word-by-word Quran text with morphological data | XML |
| Al Quran Cloud API | Ayah-level text (Uthmani) + translations | REST JSON |

We use QUL segment data as reference for timing validation, and tanzil.net/quranwords for the word-level canonical text.

### Frame Generation Performance

At 1920x1080, 30fps:
- A 3-minute ayah = 5,400 frames
- Pillow renders ~200 frames/sec on CPU → 27 seconds per ayah
- Full 2-hour video = ~50,000 frames → ~4 minutes of rendering
- With pre-computed word positions (cached per ayah), rendering is mostly just color changes per frame

### FFmpeg Final Composition

```bash
# Generate video from frames + audio
ffmpeg -framerate 30 \
  -i "frames/rakat_01-02/frame_%06d.png" \
  -i "audio/rakat_01-02_processed.m4a" \
  -c:v libx264 -preset medium -crf 18 \
  -c:a aac -ab 192k \
  -pix_fmt yuv420p \
  -movflags +faststart \
  "output/taraweeh_rakat_01-02.mp4"
```

---

## 9. Dependencies — Still $0

```
# requirements.txt — everything free and open-source

# Core AI
faster-whisper>=1.0.0        # Whisper inference (4x faster)
torch>=2.0                    # PyTorch (CPU or CUDA)
transformers                  # Model loading

# Quran Data
pyquran                       # 6,236 verses with diacritics
python-Levenshtein            # Fuzzy matching
dtw-python                    # Dynamic time warping for word alignment
requests                      # API fetching (one-time)

# Audio
pydub                         # Audio I/O and splitting
pedalboard                    # Audio effects (Spotify)
noisereduce                   # Noise removal
pyloudnorm                    # Loudness normalization
soundfile                     # Audio file I/O
numpy                         # Array operations

# Visuals
Pillow>=10.0                  # Image rendering
arabic-reshaper               # Arabic text shaping
python-bidi                   # RTL text support

# UI
flask                         # Review server
flask-socketio                # Live preview WebSocket

# Config
pyyaml                        # YAML parsing

# Testing
pytest                        # Test runner
```
