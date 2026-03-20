"""
QVP Installer -- Master Build Script

Orchestrates the full build process for the Quran Video Pipeline
Windows installer:

  1. Create staging directory structure
  2. Download and prepare embedded Python (+ tkinter + get-pip.py)
  3. Vendor CustomTkinter and darkdetect
  4. Download bundled fonts (Amiri, Inter)
  5. Copy pipeline source code and launcher
  6. Write python312._pth file
  7. Run Inno Setup compiler (if available)

Usage:
    python installer/build.py
    python installer/build.py --skip-download   # reuse already-downloaded files
    python installer/build.py --skip-iscc        # skip Inno Setup compilation
    python installer/build.py --skip-download --skip-iscc
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time

# -- Paths -----------------------------------------------------------------

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
BUILD_OUTPUT = os.path.join(PROJECT_ROOT, "build_output")
STAGING_DIR = os.path.join(BUILD_OUTPUT, "staging")
DIST_DIR = os.path.join(BUILD_OUTPUT, "dist")

# Staging subdirectories
PYTHON_DIR = os.path.join(STAGING_DIR, "python")
APP_DIR = os.path.join(STAGING_DIR, "app")
LAUNCHER_DIR = os.path.join(APP_DIR, "launcher")
VENDOR_DIR = os.path.join(APP_DIR, "vendor")
PIPELINE_DIR = os.path.join(APP_DIR, "pipeline")
FONTS_DIR = os.path.join(APP_DIR, "fonts")
DATA_DIR = os.path.join(STAGING_DIR, "data")
PROJECTS_DIR = os.path.join(STAGING_DIR, "projects")
LOGS_DIR = os.path.join(STAGING_DIR, "logs")

# Helper scripts
PREPARE_PYTHON_SCRIPT = os.path.join(SCRIPT_DIR, "prepare_python.py")
VENDOR_PACKAGES_SCRIPT = os.path.join(SCRIPT_DIR, "vendor_packages.py")
DOWNLOAD_FONTS_SCRIPT = os.path.join(SCRIPT_DIR, "download_fonts.py")

# Inno Setup
INNO_ISS = os.path.join(SCRIPT_DIR, "qvp_setup.iss")
INNO_PATHS = [
    os.path.join(os.environ.get("LOCALAPPDATA", ""), "Programs", "Inno Setup 6", "ISCC.exe"),
    r"C:\Program Files (x86)\Inno Setup 6\ISCC.exe",
    r"C:\Program Files\Inno Setup 6\ISCC.exe",
]


def _banner(phase: int, total: int, title: str) -> None:
    """Print a phase banner."""
    print(f"\n{'=' * 60}")
    print(f"  Phase {phase}/{total}: {title}")
    print(f"{'=' * 60}")


def _run_helper(script: str, *args: str) -> None:
    """Run a helper Python script as a subprocess."""
    cmd = [sys.executable, script] + list(args)
    print(f"\n  Running: {' '.join(cmd)}")
    result = subprocess.run(cmd, cwd=PROJECT_ROOT)
    if result.returncode != 0:
        raise RuntimeError(
            f"Helper script failed with exit code {result.returncode}: {script}"
        )


def phase_create_staging() -> None:
    """Phase 1: Create the staging directory structure."""
    _banner(1, 7, "Create Staging Directory")

    if os.path.exists(STAGING_DIR):
        print(f"  Removing previous staging directory...")
        shutil.rmtree(STAGING_DIR)

    dirs = [
        PYTHON_DIR,
        LAUNCHER_DIR,
        VENDOR_DIR,
        PIPELINE_DIR,
        FONTS_DIR,
        DATA_DIR,
        PROJECTS_DIR,
        LOGS_DIR,
    ]

    for d in dirs:
        os.makedirs(d, exist_ok=True)
        rel = os.path.relpath(d, STAGING_DIR)
        print(f"  Created: {rel}/")

    # Also create dist/ for the final installer output
    os.makedirs(DIST_DIR, exist_ok=True)
    print(f"  Created: dist/  (installer output)")

    print(f"\n  Staging directory ready at: {STAGING_DIR}")


def phase_prepare_python(skip_download: bool = False) -> None:
    """Phase 2: Download and prepare embedded Python."""
    _banner(2, 7, "Prepare Embedded Python")

    if skip_download and os.path.isfile(os.path.join(PYTHON_DIR, "python.exe")):
        print("  --skip-download: Python embeddable already present, skipping.")
        return

    _run_helper(PREPARE_PYTHON_SCRIPT, PYTHON_DIR)


def phase_vendor_packages(skip_download: bool = False) -> None:
    """Phase 3: Vendor CustomTkinter and darkdetect."""
    _banner(3, 7, "Vendor Packages")

    if skip_download and os.path.isdir(os.path.join(VENDOR_DIR, "customtkinter")):
        print("  --skip-download: Vendor packages already present, skipping.")
        return

    _run_helper(VENDOR_PACKAGES_SCRIPT, VENDOR_DIR)


def phase_download_fonts(skip_download: bool = False) -> None:
    """Phase 4: Download Amiri and Inter fonts."""
    _banner(4, 7, "Download Fonts")

    if skip_download:
        # Check if at least one font already exists
        existing = [
            f for f in os.listdir(FONTS_DIR)
            if f.endswith((".ttf", ".otf"))
        ] if os.path.isdir(FONTS_DIR) else []
        if existing:
            print(f"  --skip-download: {len(existing)} font(s) already present, skipping.")
            return

    _run_helper(DOWNLOAD_FONTS_SCRIPT, FONTS_DIR)


def phase_copy_source() -> None:
    """Phase 5: Copy pipeline source code and launcher."""
    _banner(5, 7, "Copy Source Code")

    # Copy QVP pipeline source
    qvp_src = os.path.join(PROJECT_ROOT, "qvp")
    if os.path.isdir(qvp_src):
        print(f"  Copying pipeline source: qvp/ -> app/pipeline/qvp/")
        dest = os.path.join(PIPELINE_DIR, "qvp")
        if os.path.exists(dest):
            shutil.rmtree(dest)
        shutil.copytree(
            qvp_src, dest,
            ignore=shutil.ignore_patterns(
                "__pycache__", "*.pyc", ".pytest_cache", "data"
            ),
        )
        file_count = sum(len(files) for _, _, files in os.walk(dest))
        print(f"    Copied {file_count} files")
    else:
        print(f"  WARNING: qvp/ directory not found at {qvp_src}")

    pipeline_main_src = os.path.join(PROJECT_ROOT, "pipeline.py")
    if os.path.isfile(pipeline_main_src):
        shutil.copy2(pipeline_main_src, os.path.join(PIPELINE_DIR, "pipeline.py"))
        print(f"  Copied pipeline.py")
    else:
        print(f"  WARNING: pipeline.py not found at {pipeline_main_src}")

    example_config_src = os.path.join(PROJECT_ROOT, "config.example.yaml")
    if os.path.isfile(example_config_src):
        shutil.copy2(example_config_src, os.path.join(PIPELINE_DIR, "config.example.yaml"))
        print(f"  Copied config.example.yaml")
    else:
        print(f"  WARNING: config.example.yaml not found at {example_config_src}")

    # Copy launcher source (if it exists)
    launcher_src = os.path.join(PROJECT_ROOT, "installer", "launcher")
    if os.path.isdir(launcher_src):
        print(f"  Copying launcher source: installer/launcher/ -> app/launcher/")
        for item in os.listdir(launcher_src):
            src_path = os.path.join(launcher_src, item)
            dst_path = os.path.join(LAUNCHER_DIR, item)
            if os.path.isfile(src_path):
                shutil.copy2(src_path, dst_path)
                print(f"    Copied {item}")
            elif os.path.isdir(src_path):
                if os.path.exists(dst_path):
                    shutil.rmtree(dst_path)
                shutil.copytree(
                    src_path, dst_path,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
                )
                print(f"    Copied {item}/")
    else:
        print(f"  NOTE: No launcher source found at {launcher_src}")
        print(f"         Launcher directory will be empty until launcher code is added")

    # Copy requirements_runtime.txt for pip install at first run
    req_src = os.path.join(SCRIPT_DIR, "requirements_runtime.txt")
    if os.path.isfile(req_src):
        req_dest = os.path.join(APP_DIR, "requirements_runtime.txt")
        shutil.copy2(req_src, req_dest)
        print(f"  Copied requirements_runtime.txt")


def phase_write_pth() -> None:
    """Phase 6: Write the python312._pth file."""
    _banner(6, 7, "Write python312._pth")

    pth_content = """\
python312.zip
.
Lib
../app/vendor
../app/pipeline
../app/launcher
Lib/site-packages
import site
"""
    pth_path = os.path.join(PYTHON_DIR, "python312._pth")
    with open(pth_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(pth_content)
    print(f"  Written: {pth_path}")
    print(f"  Contents:")
    for line in pth_content.strip().splitlines():
        print(f"    {line}")


def phase_inno_setup() -> None:
    """Phase 7: Run Inno Setup compiler if available."""
    _banner(7, 7, "Inno Setup Compiler")

    if not os.path.isfile(INNO_ISS):
        print(f"  Inno Setup script not found: {INNO_ISS}")
        print(f"  Skipping installer compilation.")
        return

    iscc = None
    for path in INNO_PATHS:
        if os.path.isfile(path):
            iscc = path
            break

    if iscc is None:
        print(f"  Inno Setup compiler (ISCC.exe) not found.")
        print(f"  Checked:")
        for p in INNO_PATHS:
            print(f"    {p}")
        print(f"  Skipping installer compilation.")
        print(f"  Install Inno Setup 6 from https://jrsoftware.org/isinfo.php")
        return

    print(f"  Found ISCC.exe: {iscc}")
    print(f"  Compiling: {INNO_ISS}")

    result = subprocess.run(
        [iscc, INNO_ISS],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
    )

    if result.stdout:
        for line in result.stdout.strip().splitlines():
            print(f"    {line}")

    if result.returncode != 0:
        print(f"\n  ERROR: Inno Setup compilation failed (exit code {result.returncode})")
        if result.stderr:
            for line in result.stderr.strip().splitlines():
                print(f"    {line}")
        raise RuntimeError("Inno Setup compilation failed")

    print(f"\n  Installer compiled successfully!")


def build(skip_download: bool = False, skip_iscc: bool = False) -> None:
    """Run the full build process."""
    start = time.time()

    print("=" * 60)
    print("  QVP Installer Build")
    print("=" * 60)
    print(f"  Project root:  {PROJECT_ROOT}")
    print(f"  Build output:  {BUILD_OUTPUT}")
    print(f"  Staging dir:   {STAGING_DIR}")
    print(f"  Python:        {sys.executable}")
    if skip_download:
        print(f"  --skip-download: will reuse existing downloads")
    if skip_iscc:
        print(f"  --skip-iscc: will skip Inno Setup compilation")

    phase_create_staging()
    phase_prepare_python(skip_download=skip_download)
    phase_vendor_packages(skip_download=skip_download)
    phase_download_fonts(skip_download=skip_download)
    phase_copy_source()
    phase_write_pth()

    if skip_iscc:
        print(f"\n{'=' * 60}")
        print(f"  Phase 7/7: Inno Setup Compiler (SKIPPED)")
        print(f"{'=' * 60}")
        print(f"  --skip-iscc flag set, skipping Inno Setup compilation.")
    else:
        phase_inno_setup()

    elapsed = time.time() - start
    minutes = int(elapsed // 60)
    seconds = int(elapsed % 60)

    print(f"\n{'=' * 60}")
    print(f"  BUILD COMPLETE  ({minutes}m {seconds}s)")
    print(f"{'=' * 60}")
    print(f"\n  Staging directory: {STAGING_DIR}")
    print(f"  Directory layout:")

    # Print directory tree (top-level only)
    for item in sorted(os.listdir(STAGING_DIR)):
        item_path = os.path.join(STAGING_DIR, item)
        if os.path.isdir(item_path):
            sub_count = sum(len(files) for _, _, files in os.walk(item_path))
            print(f"    {item}/  ({sub_count} files)")
        else:
            print(f"    {item}")


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Build the QVP Windows installer."
    )
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Skip re-downloading files that already exist in staging.",
    )
    parser.add_argument(
        "--skip-iscc",
        action="store_true",
        help="Skip Inno Setup compilation step.",
    )
    args = parser.parse_args()

    try:
        build(
            skip_download=args.skip_download,
            skip_iscc=args.skip_iscc,
        )
    except Exception as exc:
        print(f"\n  BUILD FAILED: {exc}")
        sys.exit(1)


if __name__ == "__main__":
    main()
