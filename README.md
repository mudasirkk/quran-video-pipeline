# Quran Video Pipeline (QVP)

Turn raw Taraweeh/Qiyam prayer recordings into polished videos with word-by-word highlighted Quran text, automatic ayah detection, and professional audio effects.

## Features

- **Automatic ayah detection** using Quran-specialized AI (Tarteel Whisper, 5.75% WER)
- **Word-by-word glow sweep** highlighting synced to recitation
- **Mistake-resilient tracking** — reciter errors don't break visuals
- **Per-reciter audio effects** with universal defaults (noise reduction, EQ, reverb, compression)
- **8 built-in themes** + full customization UI with live preview
- **Semi-automatic workflow** with browser-based review checkpoints
- **100% local** — no API costs, no cloud, no subscriptions

## Quick Start

```bash
git clone https://github.com/yourusername/quran-video-pipeline.git
cd quran-video-pipeline

# GPU setup (recommended, NVIDIA 6+ GB VRAM):
bash scripts/setup_gpu.sh

# OR CPU-only setup:
bash scripts/setup_cpu.sh

# Configure:
cp config.example.yaml config.yaml
# Edit config.yaml with your audio file path

# Run:
source .venv/bin/activate
python pipeline.py
```

## How It Works

1. **Silence Detection** — Splits audio by silence gaps
2. **Audio Effects** — Noise reduction, EQ, compression, reverb (per-reciter profiles)
3. **Segment Classification** — Whisper identifies recitation vs. takbeer vs. silence
4. **Review Checkpoint 1** — Browser opens, you verify/correct segment classifications
5. **Ayah + Word Detection** — Word-level timestamps fuzzy-matched against Quran database
6. **Review Checkpoint 2** — Verify ayah boundaries and word alignment
7. **Theme Selection** — Pick from 8 presets or customize with live preview
8. **Frame Generation** — 30fps frames with word-by-word glow sweep animation
9. **Video Composition** — ffmpeg combines frames + audio into final videos

Output: one video per 2-rakat set.

## Hardware

| Setup | GPU | RAM | Speed (2hr recording) |
|-------|-----|-----|-----------------------|
| Minimum | None (CPU) | 4 GB | ~10 min |
| Recommended | NVIDIA 6+ GB VRAM | 8 GB | ~2 min |

## License

MIT
