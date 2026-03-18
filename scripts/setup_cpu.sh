#!/bin/bash
# ============================================================
# QVP Setup — CPU Only (no GPU required)
# ============================================================
set -e

echo "=== Quran Video Pipeline — CPU Setup ==="
echo ""

python3 --version || { echo "ERROR: Python 3 is required. Install from https://python.org"; exit 1; }

echo "→ Creating virtual environment..."
python3 -m venv .venv
source .venv/bin/activate

echo "→ Installing PyTorch (CPU only)..."
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu

echo "→ Installing dependencies..."
pip install -r requirements.txt

echo "→ Downloading Whisper model and fonts..."
bash models/download_models.sh
bash fonts/download_fonts.sh
bash scripts/fetch_quran_data.sh

if [ ! -f config.yaml ]; then
  cp config.example.yaml config.yaml
  echo "→ Created config.yaml — edit with your audio file path."
fi

echo ""
echo "=== Setup complete! ==="
echo "Note: Running on CPU. Processing a 2-hour recording may take ~10 minutes."
echo "For faster processing, run setup_gpu.sh on a machine with an NVIDIA GPU."
