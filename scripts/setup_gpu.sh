#!/bin/bash
# ============================================================
# QVP Setup — GPU (NVIDIA, 6-8 GB VRAM recommended)
# ============================================================
set -e

echo "=== Quran Video Pipeline — GPU Setup ==="
echo ""

# Check Python version
python3 --version || { echo "ERROR: Python 3 is required. Install from https://python.org"; exit 1; }

# Create virtual environment
echo "→ Creating virtual environment..."
python3 -m venv .venv
source .venv/bin/activate

# Install PyTorch with CUDA
echo "→ Installing PyTorch with CUDA support..."
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121

# Install all dependencies
echo "→ Installing dependencies..."
pip install -r requirements.txt

# Download models and data
echo "→ Downloading Whisper model and fonts..."
bash models/download_models.sh
bash fonts/download_fonts.sh
bash scripts/fetch_quran_data.sh

# Copy example config
if [ ! -f config.yaml ]; then
  cp config.example.yaml config.yaml
  echo "→ Created config.yaml from config.example.yaml"
  echo "  Edit config.yaml with your audio file path before running."
fi

# Verify GPU
echo ""
echo "→ Checking GPU..."
python3 -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}'); print(f'GPU: {torch.cuda.get_device_name(0)}' if torch.cuda.is_available() else 'No GPU detected — will use CPU')"

echo ""
echo "=== Setup complete! ==="
echo ""
echo "Next steps:"
echo "  1. Edit config.yaml with your audio file path"
echo "  2. Run: source .venv/bin/activate"
echo "  3. Run: python pipeline.py"
