#!/bin/bash
# Fetch Quran text data from Al Quran Cloud API and cache locally
set -e

echo "→ Fetching Quran text (Uthmani + English translation)..."
python3 -c "
import requests, json, os

cache_dir = 'qvp/quran/data'
os.makedirs(cache_dir, exist_ok=True)

# Fetch all 114 surahs — Uthmani script (Arabic with diacritics)
print('  Fetching Arabic (Uthmani)...')
r = requests.get('http://api.alquran.cloud/v1/quran/quran-uthmani')
if r.status_code == 200:
    with open(f'{cache_dir}/quran-uthmani.json', 'w', encoding='utf-8') as f:
        json.dump(r.json(), f, ensure_ascii=False, indent=2)
    print('  ✓ Arabic text cached')
else:
    print(f'  ✗ Failed to fetch Arabic text: {r.status_code}')

# Fetch English translation (Sahih International)
print('  Fetching English (Sahih International)...')
r = requests.get('http://api.alquran.cloud/v1/quran/en.sahih')
if r.status_code == 200:
    with open(f'{cache_dir}/en-sahih.json', 'w', encoding='utf-8') as f:
        json.dump(r.json(), f, ensure_ascii=False, indent=2)
    print('  ✓ English translation cached')
else:
    print(f'  ✗ Failed to fetch English: {r.status_code}')

print('→ Quran data cached in qvp/quran/data/')
"
