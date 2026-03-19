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

## Download & Install (Windows)

No programming experience needed. Follow these steps to go from zero to generating videos.

### Step 1: Download the installer

1. Go to the [Releases page](https://github.com/mudasirkk/quran-video-pipeline/releases)
2. Under the latest release, find **Assets** and click **`QVP_Setup_v1.0.0.exe`** to download it
3. The installer is small (~35 MB) — the heavy AI models are downloaded later

### Step 2: Run the installer

1. Double-click **`QVP_Setup_v1.0.0.exe`**
2. Windows SmartScreen may show "Windows protected your PC" — click **More info** then **Run anyway** (the app is unsigned but open-source)
3. Click through the installer:
   - **Welcome** — click Next
   - **License Agreement** — read the MIT license, click "I accept", then Next
   - **Select Destination** — leave the default (`%LOCALAPPDATA%\QVP`) or choose another folder, then Next
   - **Select Additional Tasks** — check "Create a desktop shortcut" if you want one, then Next
   - **Install** — wait for the progress bar to finish
   - **Finish** — leave "Launch Quran Video Pipeline" checked and click Finish
4. No admin/administrator privileges are needed

### Step 3: First-run setup wizard

The app opens automatically after install. On the first launch you'll see a setup wizard:

1. **Welcome screen** — shows how much disk space is needed (~400 MB for CPU, ~1.5 GB for GPU). Click **Next**
2. **GPU Detection** — the app checks for an NVIDIA GPU automatically
   - If you have an NVIDIA GPU with 4+ GB VRAM: select **GPU acceleration (faster, recommended)**
   - If you don't have an NVIDIA GPU or are unsure: select **CPU only (slower, works on any computer)**
   - Click **Next**
3. **Download & Install** — the app downloads and installs everything it needs:
   - PyTorch (AI framework)
   - FFmpeg (video processing)
   - Whisper speech recognition model (~290 MB)
   - Quran text database
   - This step takes 5-15 minutes depending on your internet speed. You can watch the log for progress
4. **Setup Complete** — click **Get Started**

> **Note:** You need an internet connection for the first-run setup. After that, QVP works entirely offline.

### Step 4: Create your first video project

From the main window, click **+ New Video Project** to start the project wizard:

1. **Audio File** — click Browse and select your Taraweeh/Qiyam recording (supports m4a, mp3, wav, flac, ogg, aac, wma, opus, webm)
2. **Prayer Details** — choose prayer type (Taraweeh/Qiyam/Tahajjud), rakat count, and how many rakats per video
3. **Surah Detection** — leave on "Auto-detect" (the AI figures out which surahs were recited) or specify manually
4. **Audio Effects** — leave "Use recommended defaults" checked unless you want to tweak noise reduction, reverb, etc.
5. **Theme** — pick a visual theme for your video (8 presets available)
6. **Output & Summary** — review your settings, choose video quality, and click **Start Processing**

### Step 5: Processing & review

The pipeline runs automatically. During processing:

- **Progress bars** show overall and per-stage progress
- **Review checkpoints** open in your browser — you verify the AI's work:
  - Checkpoint 1: verify segment classifications (recitation vs. takbeer vs. silence)
  - Checkpoint 2: verify ayah boundaries and word alignment
  - Checkpoint 3: finalize theme customization
- After each checkpoint, click Submit in the browser and the pipeline continues
- When complete, click **Open Output** to see your finished videos

### Disk space requirements

| Component | Size |
|-----------|------|
| Installer | ~35 MB |
| First-run setup (CPU mode) | ~400 MB |
| First-run setup (GPU mode) | ~1.5 GB |
| Per project output | varies (~500 MB for a 2hr recording) |
| **Total (GPU)** | **~2.5 GB + project output** |

## Developer Setup

If you prefer running from source (Linux/macOS/Windows):

```bash
git clone https://github.com/mudasirkk/quran-video-pipeline.git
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

### Building the installer from source

Requires Python 3.12+ and [Inno Setup 6](https://jrsoftware.org/issetup.php) on Windows:

```bash
python installer/build.py
```

The installer is output to `installer/build_output/dist/QVP_Setup_v1.0.0.exe`.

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
