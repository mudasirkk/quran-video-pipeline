"""
Vendor Pure-Python Packages for QVP Installer

Installs CustomTkinter and darkdetect into the staging vendor directory
using pip --target so they are bundled with the installer.  Cleans up
.dist-info directories afterwards (not needed at runtime).
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys

# Paths relative to this script's directory
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BUILD_OUTPUT = os.path.join(SCRIPT_DIR, "..", "build_output")
STAGING_DIR = os.path.join(BUILD_OUTPUT, "staging")
VENDOR_DIR = os.path.join(STAGING_DIR, "app", "vendor")

PACKAGES = ["customtkinter", "darkdetect", "packaging"]


def _cleanup_dist_info(target_dir: str) -> int:
    """
    Remove all .dist-info directories from the target directory.

    Returns:
        Number of directories removed.
    """
    removed = 0
    for name in os.listdir(target_dir):
        if name.endswith(".dist-info"):
            dist_info_path = os.path.join(target_dir, name)
            if os.path.isdir(dist_info_path):
                shutil.rmtree(dist_info_path)
                print(f"    Removed {name}/")
                removed += 1
    return removed


def vendor_packages(target_dir: str | None = None) -> str:
    """
    Install vendor packages into the target directory using pip.

    Args:
        target_dir: Where to install packages. Defaults to
                    build_output/staging/app/vendor/.

    Returns:
        Path to the vendor directory.
    """
    if target_dir is None:
        target_dir = VENDOR_DIR

    target_dir = os.path.abspath(target_dir)
    print(f"=== Vendoring Packages ===")
    print(f"Target: {target_dir}")
    print(f"Packages: {', '.join(PACKAGES)}")

    os.makedirs(target_dir, exist_ok=True)

    # Use pip install --target to install packages without dependencies
    # that would conflict with the embeddable Python
    cmd = [
        sys.executable, "-m", "pip", "install",
        "--target", target_dir,
        "--no-deps",
        "--upgrade",
    ] + PACKAGES

    print(f"\n  Running: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True)

    if result.returncode != 0:
        print(f"  ERROR: pip install failed (exit code {result.returncode})")
        if result.stdout:
            print(f"  stdout: {result.stdout}")
        if result.stderr:
            print(f"  stderr: {result.stderr}")
        raise RuntimeError(f"pip install failed: {result.stderr}")

    if result.stdout:
        for line in result.stdout.strip().splitlines():
            print(f"    {line}")

    # Clean up .dist-info directories (not needed at runtime)
    print("\n  Cleaning up .dist-info directories:")
    removed = _cleanup_dist_info(target_dir)
    if removed == 0:
        print("    No .dist-info directories found")
    else:
        print(f"    Removed {removed} .dist-info director{'y' if removed == 1 else 'ies'}")

    # Verify packages were installed
    print("\n  Verifying installed packages:")
    all_ok = True
    for pkg in PACKAGES:
        pkg_dir = os.path.join(target_dir, pkg)
        if os.path.isdir(pkg_dir):
            file_count = sum(
                len(files) for _, _, files in os.walk(pkg_dir)
            )
            print(f"    {pkg}: OK ({file_count} files)")
        else:
            # Some packages use different directory names (e.g., underscores)
            alt_name = pkg.replace("-", "_")
            alt_dir = os.path.join(target_dir, alt_name)
            if os.path.isdir(alt_dir):
                file_count = sum(
                    len(files) for _, _, files in os.walk(alt_dir)
                )
                print(f"    {pkg} (as {alt_name}): OK ({file_count} files)")
            else:
                print(f"    {pkg}: MISSING!")
                all_ok = False

    if not all_ok:
        raise RuntimeError("Some vendor packages were not installed correctly")

    print(f"\n=== Vendoring complete ===")
    return target_dir


def main() -> None:
    """CLI entry point."""
    target = sys.argv[1] if len(sys.argv) > 1 else None
    vendor_packages(target)


if __name__ == "__main__":
    main()
