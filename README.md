# Quran Video Pipeline (QVP)

Turn a raw prayer recording (Taraweeh, Qiyam, or regular salah) into a
**transparent ayah overlay** you can drop over your own video — ayah-by-ayah
follow-along text that includes **only the recited portions**. Ruku, sujood,
takbeer, tashahhud, quiet rakahs, and silence are removed automatically.

- **True alpha output** — ProRes 4444 `.mov` or VP9 `.webm`. No green screen,
  no chroma-keying; the text just floats over your footage.
- **Recitation-only montage** — the overlay's length equals total recitation
  time. A `cuts.json` edit-decision list lets you re-trim your own footage to match.
- **Accurate ayah detection** — the transcript is aligned against the whole
  Quran as one sequence (local alignment), so it reliably identifies *which*
  ayahs were recited and where.
- **Free & local** — runs on a Mac, an NVIDIA GPU, plain CPU, or a free Google
  Colab GPU. No cloud APIs required.

> Status: the detection + alpha-render core is built and tested. The single
> browser review screen and the Colab notebook are in progress — see
> `orchestration/TODO.md` and `docs/prayer-overlay-redesign-plan.html`.

## Install

```bash
git clone https://github.com/mudasirkk/quran-video-pipeline.git
cd quran-video-pipeline
pip install -r requirements.txt

bash fonts/download_fonts.sh    # Arabic font (Amiri) for rendering
```

You also need **ffmpeg** on your PATH (for alpha encoding and audio cutting).
The first transcription run downloads the Whisper model automatically.

## Use

```bash
# The whole product, one command:
python -m qvp.overlay.cli prayer.m4a -o overlay.mov

# Options
python -m qvp.overlay.cli prayer.m4a --webm            # VP9 alpha instead of ProRes
python -m qvp.overlay.cli prayer.m4a --no-translation  # Arabic only
python -m qvp.overlay.cli prayer.m4a --no-encode       # detection only (no ffmpeg)

# Batch: several recordings (or a whole folder) — one overlay each,
# reported as it finalizes. Each lands in its own output/<name>/ subfolder.
python -m qvp.overlay.cli night1.m4a night2.m4a night3.m4a
python -m qvp.overlay.cli recordings/ --webm
```

Outputs land in `output/` (batch runs nest each recording under `output/<name>/`):

| File | What it is |
|---|---|
| `overlay.mov` (or `.webm`) | the transparent ayah overlay |
| `spans.json` | every detected ayah with timing + confidence |
| `runs.json` | recitation runs (rakat-labelled) the montage cuts on |
| `cuts.json` | edit-decision list to re-trim your own footage |
| `word_stream.json` | cached Whisper output (re-runs skip transcription) |

Drop `overlay.mov` onto a track above your video in any editor (CapCut,
Premiere, DaVinci, Final Cut) — the alpha channel keys it automatically.

## How it works

```
prayer audio
  → Whisper transcription (full audio, word timestamps)
  → align transcript to the Quran corpus  → which ayahs, where (drops non-recitation)
  → merge into recitation runs, cut audio  → trimmed montage + cuts.json
  → render transparent RGBA frames         → ayah text, no background
  → encode alpha video (ProRes 4444 / VP9) → overlay.mov
```

The accuracy core treats the whole Quran as one ~77k-word sequence and finds
the recited passage inside it with local sequence alignment — robust to ASR
errors, and anything that doesn't match contiguous Quran (dhikr, silence) is
simply left out.

## Hardware

| Setup | Speed (90-min recording) | Cost |
|---|---|---|
| NVIDIA GPU (6 GB+) | ~2–5 min | free |
| Apple Silicon Mac | a few minutes | free |
| CPU only | ~10–25 min | free |
| Google Colab (free T4) | a few minutes, no install | free |

For best accuracy on a GPU/Colab, pass
`--model IJyad/whisper-large-v3-Tarteel` to the CLI (the default is the
lighter `tarteel-ai/whisper-base-ar-quran`; a HuggingFace repo id or a local
CTranslate2 model directory both work).

## Development

```bash
pytest tests/                            # all tests
pytest tests/test_overlay_aligner.py -v  # the accuracy core
```

The codebase is small: the pipeline lives in `qvp/overlay/`, with
`qvp/transcribe/` (Whisper) and `qvp/quran/` (corpus text + normalization) as
supporting layers. See `CLAUDE.md` for the module map.

## License

MIT
