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


def main() -> None:
    _bootstrap()
    # Import only after bootstrap — webapp pulls in flask + yaml at module load.
    from qvp.ui.webapp import run
    run()


if __name__ == "__main__":
    main()
