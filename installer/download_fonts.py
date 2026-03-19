"""
Download Fonts for QVP Installer

Downloads Amiri and Inter font families from GitHub releases
and places them into the staging fonts directory.

Skips downloads if font files already exist (supports --skip-download mode).
"""

from __future__ import annotations

import io
import json
import os
import sys
import urllib.request
import zipfile

# Paths relative to this script's directory
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BUILD_OUTPUT = os.path.join(SCRIPT_DIR, "..", "build_output")
STAGING_DIR = os.path.join(BUILD_OUTPUT, "staging")
FONTS_DIR = os.path.join(STAGING_DIR, "app", "fonts")

# GitHub release URLs
AMIRI_API_URL = "https://api.github.com/repos/aliftype/amiri/releases/latest"
INTER_API_URL = "https://api.github.com/repos/rsms/inter/releases/latest"

# Font files we want to extract
AMIRI_FONTS = ["Amiri-Regular.ttf", "Amiri-Bold.ttf"]
INTER_FONTS = ["Inter-Regular.ttf", "Inter-Light.ttf"]
# Fallback: Inter may ship as .otf in some releases
INTER_FONTS_OTF = ["Inter-Regular.otf", "Inter-Light.otf"]


def _download(url: str, desc: str) -> bytes:
    """Download a URL and return its content as bytes."""
    print(f"  Downloading {desc}...")
    print(f"    URL: {url}")
    req = urllib.request.Request(url, headers={
        "User-Agent": "QVP-Installer/1.0",
        "Accept": "application/octet-stream",
    })
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = resp.read()
    size_mb = len(data) / (1024 * 1024)
    print(f"    Downloaded {size_mb:.1f} MB")
    return data


def _get_release_zip_url(api_url: str, desc: str) -> str:
    """Get the download URL of the zip asset from a GitHub release."""
    print(f"  Fetching latest {desc} release info...")
    req = urllib.request.Request(api_url, headers={
        "User-Agent": "QVP-Installer/1.0",
        "Accept": "application/vnd.github.v3+json",
    })
    with urllib.request.urlopen(req, timeout=30) as resp:
        release = json.loads(resp.read().decode("utf-8"))

    tag = release.get("tag_name", "unknown")
    print(f"    Latest release: {tag}")

    # Look for a zip asset
    assets = release.get("assets", [])
    zip_assets = [a for a in assets if a["name"].endswith(".zip")]

    if zip_assets:
        # Prefer the main distribution zip (usually the largest or first one)
        asset = zip_assets[0]
        print(f"    Asset: {asset['name']}")
        return asset["browser_download_url"]

    # Fallback: use the source zipball
    zipball = release.get("zipball_url")
    if zipball:
        print(f"    Using source zipball")
        return zipball

    raise RuntimeError(f"No zip asset found for {desc} release {tag}")


def _find_in_zip(zf: zipfile.ZipFile, target_names: list[str]) -> dict[str, str]:
    """
    Find files by name anywhere in a zip archive.

    Returns:
        Dict mapping target filename -> zip path where found.
    """
    result = {}
    target_set = {name.lower() for name in target_names}

    for zip_path in zf.namelist():
        basename = os.path.basename(zip_path).lower()
        if basename in target_set:
            # Map back to original case target name
            for target in target_names:
                if target.lower() == basename:
                    result[target] = zip_path
                    break

    return result


def _all_fonts_exist(target_dir: str, font_names: list[str]) -> bool:
    """Check whether all specified font files already exist in target_dir."""
    for name in font_names:
        if not os.path.isfile(os.path.join(target_dir, name)):
            return False
    return True


def download_amiri(target_dir: str) -> list[str]:
    """
    Download Amiri font files.

    Skips download if all Amiri fonts already exist in target_dir.

    Returns:
        List of paths to font files (downloaded or pre-existing).
    """
    print("\n[1/2] Amiri fonts...")

    # Check if fonts already exist
    if _all_fonts_exist(target_dir, AMIRI_FONTS):
        print("  All Amiri fonts already present, skipping download.")
        return [os.path.join(target_dir, f) for f in AMIRI_FONTS]

    print("  Downloading Amiri fonts from GitHub...")
    zip_url = _get_release_zip_url(AMIRI_API_URL, "Amiri")
    data = _download(zip_url, "Amiri release zip")

    os.makedirs(target_dir, exist_ok=True)
    saved = []

    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        found = _find_in_zip(zf, AMIRI_FONTS)

        for font_name in AMIRI_FONTS:
            if font_name in found:
                zip_path = found[font_name]
                dest = os.path.join(target_dir, font_name)
                with zf.open(zip_path) as src, open(dest, "wb") as dst:
                    dst.write(src.read())
                size_kb = os.path.getsize(dest) / 1024
                print(f"    Extracted {font_name} ({size_kb:.0f} KB)")
                saved.append(dest)
            else:
                print(f"    WARNING: {font_name} not found in release zip")

    return saved


def download_inter(target_dir: str) -> list[str]:
    """
    Download Inter font files.

    Skips download if all Inter fonts already exist in target_dir.

    Returns:
        List of paths to font files (downloaded or pre-existing).
    """
    print("\n[2/2] Inter fonts...")

    # Check if fonts already exist (either .ttf or .otf variants)
    if _all_fonts_exist(target_dir, INTER_FONTS):
        print("  All Inter fonts already present (.ttf), skipping download.")
        return [os.path.join(target_dir, f) for f in INTER_FONTS]

    if _all_fonts_exist(target_dir, INTER_FONTS_OTF):
        print("  All Inter fonts already present (.otf), skipping download.")
        return [os.path.join(target_dir, f) for f in INTER_FONTS_OTF]

    print("  Downloading Inter fonts from GitHub...")
    zip_url = _get_release_zip_url(INTER_API_URL, "Inter")
    data = _download(zip_url, "Inter release zip")

    os.makedirs(target_dir, exist_ok=True)
    saved = []

    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        # Try .ttf first, fall back to .otf
        found = _find_in_zip(zf, INTER_FONTS)

        # If we didn't find all TTFs, try OTF variants
        missing_ttf = [f for f in INTER_FONTS if f not in found]
        if missing_ttf:
            found_otf = _find_in_zip(zf, INTER_FONTS_OTF)
            found.update(found_otf)

        # Extract TTF versions first
        for font_name in INTER_FONTS:
            if font_name in found:
                zip_path = found[font_name]
                dest = os.path.join(target_dir, font_name)
                with zf.open(zip_path) as src, open(dest, "wb") as dst:
                    dst.write(src.read())
                size_kb = os.path.getsize(dest) / 1024
                print(f"    Extracted {font_name} ({size_kb:.0f} KB)")
                saved.append(dest)
            else:
                # Try OTF fallback
                otf_name = font_name.replace(".ttf", ".otf")
                if otf_name in found:
                    zip_path = found[otf_name]
                    dest = os.path.join(target_dir, otf_name)
                    with zf.open(zip_path) as src, open(dest, "wb") as dst:
                        dst.write(src.read())
                    size_kb = os.path.getsize(dest) / 1024
                    print(f"    Extracted {otf_name} (fallback, {size_kb:.0f} KB)")
                    saved.append(dest)
                else:
                    print(f"    WARNING: {font_name} not found (tried .ttf and .otf)")

    return saved


def download_fonts(target_dir: str | None = None) -> str:
    """
    Download all required fonts.

    Args:
        target_dir: Where to place font files. Defaults to
                    build_output/staging/app/fonts/.

    Returns:
        Path to the fonts directory.
    """
    if target_dir is None:
        target_dir = FONTS_DIR

    target_dir = os.path.abspath(target_dir)
    print(f"=== Downloading Fonts ===")
    print(f"Target: {target_dir}")

    amiri_files = download_amiri(target_dir)
    inter_files = download_inter(target_dir)

    all_files = amiri_files + inter_files
    print(f"\n=== Font download complete ===")
    print(f"  Total fonts: {len(all_files)}")
    for f in all_files:
        print(f"    {os.path.basename(f)}")

    if len(all_files) < 2:
        print("  WARNING: Expected at least 2 fonts, some may be missing")

    return target_dir


def main() -> None:
    """CLI entry point."""
    target = sys.argv[1] if len(sys.argv) > 1 else None
    download_fonts(target)


if __name__ == "__main__":
    main()
