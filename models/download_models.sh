#!/bin/bash
# Download the Tarteel Quran Whisper model for faster-whisper
set -e

echo "→ Downloading tarteel-ai/whisper-base-ar-quran (~290MB)..."
python3 -c "
from faster_whisper import WhisperModel
print('Downloading and converting model...')
model = WhisperModel('tarteel-ai/whisper-base-ar-quran', device='cpu', compute_type='int8')
print('Model downloaded and ready.')
"
echo "→ Model cached in HuggingFace cache directory."
