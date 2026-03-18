#!/bin/bash
# Download open-source fonts for Quran text rendering
set -e
cd "$(dirname "$0")"

echo "→ Downloading Amiri font (Arabic Naskh)..."
curl -L -o Amiri-Regular.ttf "https://github.com/aliftype/amiri/raw/main/Amiri-Regular.ttf" 2>/dev/null || \
  wget -q -O Amiri-Regular.ttf "https://github.com/aliftype/amiri/raw/main/Amiri-Regular.ttf"

curl -L -o Amiri-Bold.ttf "https://github.com/aliftype/amiri/raw/main/Amiri-Bold.ttf" 2>/dev/null || \
  wget -q -O Amiri-Bold.ttf "https://github.com/aliftype/amiri/raw/main/Amiri-Bold.ttf"

echo "→ Downloading Inter font (English text)..."
curl -L -o Inter.zip "https://github.com/rsms/inter/releases/download/v4.0/Inter-4.0.zip" 2>/dev/null || \
  wget -q -O Inter.zip "https://github.com/rsms/inter/releases/download/v4.0/Inter-4.0.zip"

if command -v unzip &> /dev/null; then
  unzip -q -o Inter.zip "*.ttf" -d . 2>/dev/null || true
  # Move the static TTFs we need
  find . -name "Inter-Regular.ttf" -exec mv {} ./Inter-Regular.ttf \; 2>/dev/null || true
  find . -name "Inter-Light.ttf" -exec mv {} ./Inter-Light.ttf \; 2>/dev/null || true
  rm -f Inter.zip
  rm -rf Inter* InterVariable* 2>/dev/null || true
fi

echo "→ Fonts downloaded."
ls -la *.ttf 2>/dev/null || echo "WARNING: Some fonts may not have downloaded. Check manually."
