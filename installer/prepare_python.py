"""
Prepare Python 3.12 Embeddable for Windows Installer

Downloads the Python 3.12.8 embeddable package, extracts it, then adds
tkinter support by copying tkinter files from the build machine's Python
installation. Also downloads get-pip.py.

Requirements:
    The build machine must have a full Python 3.12 installation with tkinter
    available (standard Windows installer includes it by default).

Usage:
    python installer/prepare_python.py [target_dir]
"""

from __future__ import annotations

import glob
import io
import os
import shutil
import sys
import urllib.request
import zipfile

# -- Configuration ---------------------------------------------------------

PYTHON_VERSION = "3.12.8"
EMBED_URL = (
    f"https://www.python.org/ftp/python/{PYTHON_VERSION}/"
    f"python-{PYTHON_VERSION}-embed-amd64.zip"
)
GET_PIP_URL = "https://bootstrap.pypa.io/get-pip.py"

PTH_CONTENT = """\
python312.zip
.
Lib
../app/vendor
../app/pipeline
../app/launcher
Lib/site-packages
import site
"""

# Paths relative to this script's directory
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BUILD_OUTPUT = os.path.join(SCRIPT_DIR, "..", "build_output")
STAGING_DIR = os.path.join(BUILD_OUTPUT, "staging")
PYTHON_DIR = os.path.join(STAGING_DIR, "python")


def _download(url: str, desc: str) -> bytes:
    """Download a URL and return its content as bytes."""
    print(f"  Downloading {desc}...")
    print(f"    URL: {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "QVP-Installer/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = resp.read()
    size_mb = len(data) / (1024 * 1024)
    print(f"    Downloaded {size_mb:.1f} MB")
    return data


def download_embeddable(target_dir: str) -> None:
    """Download and extract the Python embeddable package."""
    print("\n[1/4] Downloading Python embeddable package...")
    data = _download(EMBED_URL, f"Python {PYTHON_VERSION} embeddable")

    print("  Extracting...")
    os.makedirs(target_dir, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        zf.extractall(target_dir)

    count = len(os.listdir(target_dir))
    print(f"  Extracted {count} files to {target_dir}")


def download_get_pip(target_dir: str) -> None:
    """Download get-pip.py into the target directory."""
    print("\n[2/4] Downloading get-pip.py...")
    data = _download(GET_PIP_URL, "get-pip.py")

    dest = os.path.join(target_dir, "get-pip.py")
    with open(dest, "wb") as f:
        f.write(data)
    print(f"  Saved to {dest}")


def _find_build_python() -> str:
    """
    Locate the build machine's full Python 3.12 installation.

    Returns the sys.prefix of a suitable Python installation.
    Raises RuntimeError if no suitable installation is found.
    """
    # First, check if the current Python is 3.12 and has tkinter
    if sys.version_info[:2] == (3, 12):
        try:
            import tkinter  # noqa: F401
            print(f"  Build Python: {sys.executable}")
            print(f"  Python prefix: {sys.prefix}")
            return sys.prefix
        except ImportError:
            pass

    # Check common Windows installation paths for Python 3.12
    candidates = [
        os.path.join(os.environ.get("LOCALAPPDATA", ""), "Programs", "Python", "Python312"),
        r"C:\Python312",
        r"C:\Program Files\Python312",
        r"C:\Program Files (x86)\Python312",
        os.path.join(os.environ.get("LOCALAPPDATA", ""), "Programs", "Python", "Python314"),
        r"C:\Python314",
        r"C:\Program Files\Python314",
        r"C:\Program Files (x86)\Python314",
    ]

    for candidate in candidates:
        python_exe = os.path.join(candidate, "python.exe")
        tkinter_dir = os.path.join(candidate, "Lib", "tkinter")
        if os.path.isfile(python_exe) and os.path.isdir(tkinter_dir):
            print(f"  Found Python 3.12 at: {candidate}")
            return candidate

    raise RuntimeError(
        "Could not find a full Python 3.12 installation with tkinter on this machine.\n"
        "The build machine needs Python 3.12 installed with tkinter support.\n"
        "Install Python 3.12 from https://www.python.org/downloads/ with the\n"
        "default options (which include tkinter/Tcl/Tk).\n"
        f"Current Python: {sys.executable} ({sys.version})"
    )


def add_tkinter_support(target_dir: str) -> None:
    """
    Copy tkinter files from the build machine's Python installation.

    Copies:
      - DLLs/_tkinter.pyd -> target_dir/_tkinter.pyd
      - DLLs/tcl86t.dll   -> target_dir/tcl86t.dll
      - DLLs/tk86t.dll    -> target_dir/tk86t.dll
      - Lib/tkinter/      -> target_dir/Lib/tkinter/
      - tcl/              -> target_dir/Lib/tcl8.6/  (Tcl library files)
      - tcl/              -> target_dir/Lib/tk8.6/   (Tk library files)
    """
    print("\n[3/4] Adding tkinter support from build machine Python...")

    build_prefix = _find_build_python()
    extracted_count = 0

    # 1. Copy _tkinter.pyd
    pyd_src = os.path.join(build_prefix, "DLLs", "_tkinter.pyd")
    if os.path.isfile(pyd_src):
        shutil.copy2(pyd_src, os.path.join(target_dir, "_tkinter.pyd"))
        print(f"    Copied _tkinter.pyd")
        extracted_count += 1
    else:
        print(f"    WARNING: _tkinter.pyd not found at {pyd_src}")

    # 2. Copy tcl/tk DLLs
    for dll_name in ["tcl86t.dll", "tk86t.dll"]:
        dll_src = os.path.join(build_prefix, "DLLs", dll_name)
        if os.path.isfile(dll_src):
            shutil.copy2(dll_src, os.path.join(target_dir, dll_name))
            print(f"    Copied {dll_name}")
            extracted_count += 1
        else:
            print(f"    WARNING: {dll_name} not found at {dll_src}")

    # 3. Copy Lib/tkinter/ (the Python tkinter package)
    tkinter_src = os.path.join(build_prefix, "Lib", "tkinter")
    if os.path.isdir(tkinter_src):
        tkinter_dest = os.path.join(target_dir, "Lib", "tkinter")
        os.makedirs(os.path.dirname(tkinter_dest), exist_ok=True)
        if os.path.exists(tkinter_dest):
            shutil.rmtree(tkinter_dest)
        shutil.copytree(
            tkinter_src, tkinter_dest,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
        file_count = sum(len(files) for _, _, files in os.walk(tkinter_dest))
        print(f"    Copied Lib/tkinter/ ({file_count} files)")
        extracted_count += file_count
    else:
        print(f"    WARNING: tkinter package not found at {tkinter_src}")

    # 4. Copy tcl/tk library directories (tcl8.6/ and tk8.6/)
    #    These live under the tcl/ directory in the Python installation root
    tcl_root = os.path.join(build_prefix, "tcl")
    if os.path.isdir(tcl_root):
        for subdir in os.listdir(tcl_root):
            subdir_path = os.path.join(tcl_root, subdir)
            if os.path.isdir(subdir_path) and (
                subdir.startswith("tcl") or subdir.startswith("tk")
            ):
                dest = os.path.join(target_dir, "Lib", subdir)
                if os.path.exists(dest):
                    shutil.rmtree(dest)
                shutil.copytree(subdir_path, dest)
                file_count = sum(len(files) for _, _, files in os.walk(dest))
                print(f"    Copied {subdir}/ ({file_count} files)")
                extracted_count += file_count
    else:
        # Alternative: tcl/tk dirs might be alongside the DLLs
        # or in a lib/ subdirectory
        lib_dir = os.path.join(build_prefix, "lib")
        if os.path.isdir(lib_dir):
            for pattern in ["tcl*", "tk*"]:
                for match in glob.glob(os.path.join(lib_dir, pattern)):
                    if os.path.isdir(match):
                        basename = os.path.basename(match)
                        dest = os.path.join(target_dir, "Lib", basename)
                        if os.path.exists(dest):
                            shutil.rmtree(dest)
                        shutil.copytree(match, dest)
                        file_count = sum(
                            len(files) for _, _, files in os.walk(dest)
                        )
                        print(f"    Copied {basename}/ ({file_count} files)")
                        extracted_count += file_count

    # 5. Also copy zlib if present (sometimes needed by tkinter)
    for extra_dll in ["_zlib.pyd", "zlib.pyd"]:
        dll_src = os.path.join(build_prefix, "DLLs", extra_dll)
        if os.path.isfile(dll_src):
            dest = os.path.join(target_dir, extra_dll)
            if not os.path.exists(dest):
                shutil.copy2(dll_src, dest)
                print(f"    Copied {extra_dll}")
                extracted_count += 1

    print(f"  Total tkinter-related files copied: {extracted_count}")


def write_pth_file(target_dir: str) -> None:
    """Write the custom python312._pth file."""
    print("\n[4/4] Writing python312._pth file...")
    pth_path = os.path.join(target_dir, "python312._pth")
    with open(pth_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(PTH_CONTENT)
    print(f"  Written to {pth_path}")


def prepare_python(target_dir: str | None = None) -> str:
    """
    Full preparation: download, extract, add tkinter, write _pth.

    Args:
        target_dir: Where to place the Python installation.
                    Defaults to build_output/staging/python/.

    Returns:
        Path to the prepared Python directory.
    """
    if target_dir is None:
        target_dir = PYTHON_DIR

    target_dir = os.path.abspath(target_dir)
    print(f"=== Preparing Python {PYTHON_VERSION} Embeddable ===")
    print(f"Target: {target_dir}")

    # Clean previous build
    if os.path.exists(target_dir):
        print(f"  Removing previous build at {target_dir}")
        shutil.rmtree(target_dir)

    download_embeddable(target_dir)
    download_get_pip(target_dir)
    add_tkinter_support(target_dir)
    write_pth_file(target_dir)

    print(f"\n=== Python preparation complete ===")
    print(f"  Location: {target_dir}")
    print(f"  Files: {len(os.listdir(target_dir))}")
    return target_dir


def main() -> None:
    """CLI entry point."""
    target = sys.argv[1] if len(sys.argv) > 1 else None
    prepare_python(target)


if __name__ == "__main__":
    main()
