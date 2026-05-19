"""Entry point: `python -m qvp` starts the web server and opens the UI.

Bootstrap problem: the webapp imports Flask and PyYAML at module load, so if
the user is running a fresh Python interpreter (e.g. just installed 3.12 to
replace 3.14), those modules don't exist yet and we crash before the Setup
Screen can offer to install anything.

This module fixes that by installing the *minimum* server-side packages
ourselves, using only stdlib. Everything else (torch, faster_whisper,
pedalboard, …) is handled by the in-app setup flow.
"""
from __future__ import annotations

import importlib
import subprocess
import sys


# (import_name, pip_name). Keep this list tiny — it runs before the UI exists.
_BOOTSTRAP = [
    ("flask", "flask"),
    ("yaml", "pyyaml"),
    ("flask_socketio", "flask-socketio"),
]


def _bootstrap() -> None:
    missing: list[str] = []
    for import_name, pip_name in _BOOTSTRAP:
        try:
            importlib.import_module(import_name)
        except ImportError:
            missing.append(pip_name)

    if not missing:
        return

    print(f"[qvp] First-run bootstrap: installing {', '.join(missing)} …",
          flush=True)
    cmd = [sys.executable, "-m", "pip", "install", *missing]
    try:
        r = subprocess.run(cmd, check=False)
    except Exception as e:
        print(f"[qvp] pip launch failed: {e}", file=sys.stderr)
        sys.exit(2)

    if r.returncode != 0:
        print(
            "\n[qvp] Bootstrap install failed.\n"
            "      Run this manually and re-launch:\n"
            f"          {' '.join(cmd)}\n",
            file=sys.stderr,
        )
        sys.exit(r.returncode)

    # Invalidate caches so the fresh installs are importable this run.
    importlib.invalidate_caches()


def _ensure_ffmpeg_on_path() -> None:
    """Add ffmpeg's directory to PATH before any library imports pydub.

    pydub discovers ``ffprobe`` via ``shutil.which`` at **import time**.
    If ffmpeg was installed via WinGet, its ``bin/`` directory isn't on
    PATH by default — so pydub's cached lookup returns ``None`` and every
    ``AudioSegment.from_file()`` later fails with ``FileNotFoundError``.

    Running this before the webapp (and thus before pydub) is imported
    ensures the PATH is correct from the start.
    """
    import os
    import shutil
    if shutil.which("ffprobe"):
        return  # already on PATH — nothing to do

    # Search WinGet package dirs (most common Windows install method)
    if os.name == "nt":
        winget_pkgs = os.path.join(
            os.environ.get("LOCALAPPDATA", ""), "Microsoft", "WinGet", "Packages",
        )
        if os.path.isdir(winget_pkgs):
            for root, _dirs, files in os.walk(winget_pkgs):
                if "ffprobe.exe" in files:
                    os.environ["PATH"] = root + os.pathsep + os.environ.get("PATH", "")
                    print(f"[qvp] Added ffmpeg to PATH: {root}")
                    return

    # Search ffmpeg-downloader cache
    try:
        import ffmpeg_downloader as ffdl  # type: ignore
        p = getattr(ffdl, "ffmpeg_path", None)
        if p:
            bin_dir = str(os.path.dirname(str(p)))
            if bin_dir and os.path.isdir(bin_dir):
                os.environ["PATH"] = bin_dir + os.pathsep + os.environ.get("PATH", "")
                print(f"[qvp] Added ffmpeg to PATH: {bin_dir}")
    except Exception:
        pass


def main() -> None:
    _bootstrap()
    _ensure_ffmpeg_on_path()
    # Import only after bootstrap + PATH fix — webapp pulls in flask + yaml
    # at module load, and transitive deps (pydub) cache ffprobe at import time.
    from qvp.ui.webapp import run
    run()


if __name__ == "__main__":
    main()
