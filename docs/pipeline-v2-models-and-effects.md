# Taraweeh Pipeline v2 — Models, Audio Effects & Cost Optimization

## Cost Summary: $0

Every component in this pipeline is free and open-source. No API keys, no subscriptions, no cloud costs. Everything runs locally on your machine.

---

## 1. Quran-Specific Resources from Tarteel (QUL)

### What QUL Provides (qul.tarteel.ai)

The Quranic Universal Library is a treasure trove for this project. Key resources:

**Recitations & Segments Data**
- 132 reciters with high-quality audio files
- Detailed timestamp data for ayah-by-ayah and surah-by-surah segmentation
- Available in SQLite or JSON format
- This data can be used as a **reference database** for matching your imam's recitation against known ayah boundaries

**How we use it in the pipeline:**
- Download segment timing data for known reciters as a reference corpus
- Use the timing patterns to improve our ayah boundary detection (e.g., expected ayah durations help validate Whisper's output)
- If the imam recites a well-known surah, we can cross-reference against known segment timings

**Mushaf Layouts**
- 19 complete layouts of Quran pages
- Can be used as an alternative visual approach (show the actual mushaf page instead of rendered text)

---

## 2. Speech Recognition — Zero Cost

### Primary: tarteel-ai/whisper-base-ar-quran (FREE, local)

A fine-tuned Whisper model specifically for Quran recitation.

| Metric | Value |
|--------|-------|
| Base model | openai/whisper-base |
| Fine-tuned on | Quranic recitation audio |
| Word Error Rate | 5.75% |
| Model size | ~290 MB |
| Speed | ~1 sec per minute of audio |
| GPU required | No (CUDA optional, speeds up significantly) |
| Cost | Free |

**Why this over generic Whisper:**
- Generic Whisper large-v3 has ~15-20% WER on Quranic Arabic
- This Quran-specific fine-tune drops that to 5.75%
- It's the **base** size (smallest useful), so it's fast even on CPU
- Tarteel also has a **tiny** variant for even faster processing

### Available Tarteel Whisper Models (all free):

| Model | Size | Speed | WER | Use case |
|-------|------|-------|-----|----------|
| `tarteel-ai/whisper-tiny-ar-quran` | ~150 MB | Fastest | ~8-10% | Quick preview/draft |
| `tarteel-ai/whisper-base-ar-quran` | ~290 MB | Fast | 5.75% | **Recommended default** |
| `IJyad/whisper-large-v3-Tarteel` | ~3 GB | Slow | ~3-4% | Maximum accuracy |

### Ayah Detection: quran-ai-transcribing approach (FREE, local)

The `sayedmahmoud266/quran-ai-transcriping` project demonstrates **100% ayah detection** using:

1. **Silence-based chunking** — split audio at natural pauses
2. **Whisper transcription** — using tarteel-ai/whisper-base-ar-quran
3. **Constraint propagation** — analyzes across chunks to identify the correct surah
4. **Fuzzy matching** with Levenshtein distance against PyQuran database (6,236 verses)
5. **Backward gap filling** — detects and fills missing verses
6. **Forward consecutive matching** — handles repeated phrases (tested on Surah Ar-Rahman which has 31 repetitions)

Validated: 100% on Surah Al-Qadr (6/6 ayahs) and Surah Ar-Rahman (78/78 ayahs).

**We will adapt this algorithm** into our pipeline's Stage 3 (Ayah Boundary Detection).

### Other Useful Models:

| Model | Purpose | Cost |
|-------|---------|------|
| `Nuwaisir/Quran_speech_recognizer` | Identifies position in Quran from recitation | Free |
| `TBOGamer22/wav2vec2-quran-phonetics` | Phonetic transcription of Quranic recitation | Free |

### Runtime: faster-whisper (FREE, local)

Instead of the original OpenAI Whisper Python package, use **faster-whisper**:
- 4x faster than openai/whisper for the same accuracy
- Uses less memory (4.7 GB vs 11.3 GB VRAM for large model)
- Supports 8-bit quantization for even more speed on CPU
- No FFmpeg dependency (uses PyAV internally)
- Drop-in compatible with Tarteel's fine-tuned models

---

## 3. Audio Effects System — Per-Reciter with Universal Defaults

### Architecture: Effect Chains

```
┌──────────────────────────────────────────────────────┐
│                  AUDIO EFFECTS ENGINE                 │
│                                                       │
│  Universal Chain (applied to all)                     │
│  ┌─────────┐ ┌────────┐ ┌──────────┐ ┌───────────┐  │
│  │ Noise   │→│ High   │→│Compressor│→│ Normalize │  │
│  │ Reduce  │ │ Pass   │ │          │ │           │  │
│  └─────────┘ └────────┘ └──────────┘ └───────────┘  │
│                                                       │
│  Per-Reciter Override (optional)                      │
│  ┌─────────┐ ┌────────┐ ┌──────────┐ ┌───────────┐  │
│  │ Custom  │→│ Custom │→│ Custom   │→│ Custom    │  │
│  │ EQ      │ │ Reverb │ │ Compress │ │ Gain      │  │
│  └─────────┘ └────────┘ └──────────┘ └───────────┘  │
│                                                       │
│  If no per-reciter config → use universal chain       │
└──────────────────────────────────────────────────────┘
```

### Libraries (all FREE and open-source):

**Spotify Pedalboard** — Primary effects engine
- Studio-quality audio effects in Python
- Built-in: Compressor, Gain, Limiter, NoiseGate, Chorus, Delay, Reverb, Convolution, Distortion, Phaser, HighpassFilter, LowpassFilter, LadderFilter, PeakFilter, Clipping
- Can load any VST3 plugin for extended effects
- Very fast (C++ backend, Python API)
- License: GPLv3

**noisereduce** — Noise removal
- Spectral gating algorithm for denoising
- Two modes: stationary noise (constant hum/fan) and non-stationary (variable background)
- Can use a "noise sample" from a silent portion of the recording for best results
- License: MIT

**pyloudnorm** — Loudness normalization
- EBU R128 loudness normalization
- Ensures consistent volume across different recordings/reciters
- License: MIT

### Universal Default Effects Chain

```python
# Universal effects applied to ALL audio
universal_chain = {
    "noise_reduction": {
        "enabled": True,
        "method": "noisereduce",        # spectral gating
        "stationary": True,             # for constant background noise
        "prop_decrease": 0.8,           # how aggressively to remove noise
    },
    "highpass_filter": {
        "enabled": True,
        "cutoff_hz": 80,                # remove low rumble below 80Hz
    },
    "compressor": {
        "enabled": True,
        "threshold_db": -20,            # start compressing at -20dB
        "ratio": 3.0,                   # 3:1 compression ratio
        "attack_ms": 10,
        "release_ms": 100,
    },
    "eq": {
        "enabled": True,
        "presence_boost_hz": 3000,      # boost clarity of recitation
        "presence_boost_db": 2.0,
        "warmth_boost_hz": 250,         # add warmth to voice
        "warmth_boost_db": 1.5,
    },
    "reverb": {
        "enabled": True,
        "room_size": 0.3,              # subtle masjid-like reverb
        "wet_level": 0.15,             # keep it subtle
        "dry_level": 0.85,
    },
    "limiter": {
        "enabled": True,
        "threshold_db": -1.0,          # prevent clipping
    },
    "loudness_normalization": {
        "enabled": True,
        "target_lufs": -16,            # YouTube/streaming standard
    }
}
```

### Per-Reciter Override Config

```yaml
# config.yaml — per-reciter audio profiles

audio_effects:
  # Universal defaults (applied when no reciter profile matches)
  universal:
    noise_reduction:
      enabled: true
      prop_decrease: 0.8
    highpass_filter:
      cutoff_hz: 80
    compressor:
      threshold_db: -20
      ratio: 3.0
    eq:
      presence_boost_db: 2.0
      warmth_boost_db: 1.5
    reverb:
      room_size: 0.3
      wet_level: 0.15
    limiter:
      threshold_db: -1.0
    loudness:
      target_lufs: -16

  # Per-reciter overrides (only specify what differs from universal)
  reciters:
    sheikh_ahmad:
      # Deep voice — less warmth boost, more presence
      eq:
        warmth_boost_db: 0.5
        presence_boost_db: 3.0
      reverb:
        room_size: 0.4
        wet_level: 0.2

    sheikh_omar:
      # Bright voice — needs more warmth, less presence
      eq:
        warmth_boost_db: 3.0
        presence_boost_db: 1.0
      # Recorded in noisy environment
      noise_reduction:
        prop_decrease: 0.95

    sheikh_khalid:
      # Good recording quality — minimal processing
      noise_reduction:
        enabled: false
      compressor:
        ratio: 2.0
      reverb:
        wet_level: 0.1
```

### How Per-Reciter Selection Works

```
1. User specifies reciter name in config (or "universal")
2. Pipeline loads universal defaults
3. If reciter profile exists → deep-merge overrides on top of universal
4. If no profile → universal defaults used as-is
5. Effects chain is built and applied to all audio for that reciter
```

---

## 4. Updated Pipeline Stages

### New Stage 1.5: Audio Effects Processing

Inserted between silence detection and classification:

```
Stage 1: Silence Detection
    ↓
Stage 1.5: Audio Effects (NEW)
    ├── Load reciter profile (or universal defaults)
    ├── Apply noise reduction (noisereduce)
    ├── Apply EQ, compression, reverb (pedalboard)
    ├── Apply loudness normalization (pyloudnorm)
    └── Save processed audio (preserving original)
    ↓
Stage 2: Classify Segments (now works on cleaner audio)
    ↓
...rest of pipeline
```

**Why apply effects BEFORE classification:**
- Cleaner audio = better Whisper transcription accuracy
- Noise reduction before Whisper dramatically improves WER
- The processed audio is also what goes into the final video

---

## 5. Updated Dependencies (ALL FREE)

```
# requirements.txt — Total cost: $0

# Speech Recognition (local, no API)
faster-whisper            # 4x faster Whisper inference
transformers              # for loading Tarteel fine-tuned models
torch                     # PyTorch backend (CPU or CUDA)

# Quran Text & Matching
pyquran                   # 6,236 verses with diacritics
python-Levenshtein        # fuzzy text matching
requests                  # one-time fetch from Al Quran Cloud API

# Audio Processing & Effects
pydub                     # audio loading, splitting, format conversion
pedalboard                # Spotify's audio effects (reverb, EQ, etc.)
noisereduce               # spectral gating noise removal
pyloudnorm                # EBU R128 loudness normalization
numpy                     # audio array operations
soundfile                 # audio file I/O

# Visual Generation
Pillow                    # image rendering
arabic-reshaper           # proper Arabic text shaping
python-bidi               # bidirectional text for Arabic

# Pipeline
pyyaml                    # config files
flask                     # review server UI

# Optional
librosa                   # advanced audio analysis (spectrograms, etc.)
```

---

## 6. Cost Comparison: Our Approach vs. Paid Alternatives

| Component | Paid Option | Cost | Our Free Alternative |
|-----------|-------------|------|---------------------|
| Speech Recognition | OpenAI Whisper API | $0.006/min | faster-whisper + tarteel model (local) |
| Speech Recognition | Google Cloud STT | $0.009/min | faster-whisper + tarteel model (local) |
| Speech Recognition | AssemblyAI | $0.01/min | faster-whisper + tarteel model (local) |
| Audio Effects | iZotope RX | $399 license | Pedalboard + noisereduce (free) |
| Audio Effects | Adobe Podcast | $22.99/mo | Pedalboard + noisereduce (free) |
| Quran Text | Custom database | Time to build | QUL + Al Quran Cloud API (free) |
| Quran Audio Data | Manual segmentation | Hours of work | QUL segment data (free, 132 reciters) |
| Video Rendering | Adobe Premiere | $22.99/mo | ffmpeg (free) |

**For a typical Taraweeh recording (~2 hours):**
- Paid APIs: ~$0.72-$1.20 per recording just for transcription
- Our pipeline: $0.00

---

## 7. Hardware Requirements

### Minimum (CPU-only):
- Any modern CPU (4+ cores recommended)
- 4 GB RAM
- ~2 GB disk for models
- Processing time: ~5-10 min for 2-hour recording

### Recommended (with GPU):
- NVIDIA GPU with 4+ GB VRAM (GTX 1660 or better)
- 8 GB RAM
- Processing time: ~1-2 min for 2-hour recording

### No GPU? No problem:
- faster-whisper with INT8 quantization runs well on CPU
- The tiny Tarteel model is fast enough on any modern laptop
- Audio effects (pedalboard) are CPU-native and very fast

---

## 8. Key Architectural Decisions

### Why faster-whisper over original Whisper:
- 4x speed improvement, same accuracy
- Lower memory usage (critical for CPU-only machines)
- Built-in INT8 quantization
- No system FFmpeg dependency

### Why tarteel-ai/whisper-base-ar-quran over generic Whisper:
- 5.75% WER vs ~15-20% WER on Quran
- Trained specifically on recitation audio (tajweed, elongations, etc.)
- Smaller model = faster processing
- Free and open-source on HuggingFace

### Why Pedalboard over raw ffmpeg audio filters:
- Python-native API (easier to configure per-reciter)
- Studio-quality algorithms (same ones used in Spotify's production pipeline)
- Can load VST3 plugins if you want to use professional plugins later
- Much easier to build a config-driven effects chain

### Why noisereduce over Pedalboard's NoiseGate:
- NoiseGate just silences quiet parts (lossy)
- noisereduce does spectral subtraction (removes noise while preserving signal)
- Much better results for masjid recordings with AC hum, fan noise, etc.

### Why the quran-ai-transcribing algorithm:
- Proven 100% ayah detection on tested surahs
- Handles edge cases (repeated phrases, long surahs)
- Uses the same Tarteel Whisper model we're already loading
- Open-source, we can adapt and improve it
