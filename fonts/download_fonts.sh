#!/bin/bash
# Download open-source fonts for Quran text rendering
set -e
cd "$(dirname "$0")"

echo "→ Downloading Amiri font (Arabic Naskh)..."
curl -L -o Amiri-Regular.ttf "https://raw.githubusercontent.com/google/fonts/main/ofl/amiri/Amiri-Regular.ttf" 2>/dev/null || \
  wget -q -O Amiri-Regular.ttf "https://raw.githubusercontent.com/google/fonts/main/ofl/amiri/Amiri-Regular.ttf"

curl -L -o Amiri-Bold.ttf "https://raw.githubusercontent.com/google/fonts/main/ofl/amiri/Amiri-Bold.ttf" 2>/dev/null || \
  wget -q -O Amiri-Bold.ttf "https://raw.githubusercontent.com/google/fonts/main/ofl/amiri/Amiri-Bold.ttf"

echo "→ Downloading Inter font (English text)..."
curl -L -o Inter.zip "https://github.com/rsms/inter/releases/download/v4.1/Inter-4.1.zip" 2>/dev/null || \
  wget -q -O Inter.zip "https://github.com/rsms/inter/releases/download/v4.1/Inter-4.1.zip"

if command -v unzip &> /dev/null; then
  unzip -q -o Inter.zip "extras/ttf/Inter-Light.ttf" "extras/ttf/Inter-Regular.ttf" -d _tmp 2>/dev/null || true
  mv _tmp/extras/ttf/Inter-Light.ttf ./Inter-Light.ttf 2>/dev/null || true
  mv _tmp/extras/ttf/Inter-Regular.ttf ./Inter-Regular.ttf 2>/dev/null || true
  rm -rf _tmp Inter.zip
fi

echo "→ Fonts downloaded."
ls -la *.ttf 2>/dev/null || echo "WARNING: Some fonts may not have downloaded. Check manually."
