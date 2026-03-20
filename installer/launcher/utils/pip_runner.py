#!/usr/bin/env python3
"""Pip subprocess runner with real-time progress parsing.

Runs ``pip install`` as a child process of a given embedded Python
executable and reports structured progress via callbacks.  Supports
cancellation through a ``threading.Event``.
"""

from __future__ import annotations

import logging
import os
import re
import subprocess
import threading
from pathlib import Path
from typing import Callable, Optional, Sequence, Union

logger = logging.getLogger("qvp.pip_runner")

# ---------------------------------------------------------------------------
# Types
# ---------------------------------------------------------------------------
ProgressCallback = Callable[[float], None]
"""(progress: 0.0 -- 1.0) called as pip output is parsed."""

LogCallback = Callable[[str], None]
"""(line: str) called for each line of pip output."""

# ---------------------------------------------------------------------------
# Regex patterns for pip output
# ---------------------------------------------------------------------------
# "Downloading some-package-1.0.tar.gz (123 kB)"
_RE_DOWNLOADING = re.compile(
    r"Downloading\s+\S*?([A-Za-z0-9_.-]+?)[-_]\d", re.IGNORECASE
)
# "Installing collected packages: a, b, c"
_RE_INSTALLING = re.compile(
    r"Installing collected packages:\s*(.+)", re.IGNORECASE
)
# "Successfully installed a-1.0 b-2.0"
_RE_INSTALLED = re.compile(
    r"Successfully installed\s+(.+)", re.IGNORECASE
)
# pip download-progress lines: "   ━━━━━━━━━━━━━╺━━━━━━━━━━━━━━ 35%"
_RE_PROGRESS_BAR = re.compile(r"(\d{1,3})%")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
class PipRunner:
    """Subprocess wrapper for running pip commands with progress parsing.

    Parameters
    ----------
    python_exe:
        Path to the Python interpreter to invoke pip with.

    Examples
    --------
    >>> runner = PipRunner("C:/QVP/python/python.exe")
    >>> runner.install_packages(["numpy", "pyyaml"])
    True
    """

    def __init__(self, python_exe: str) -> None:
        self.python_exe = str(python_exe)
        self.cancel_event = threading.Event()

    def install_pip(
        self,
        get_pip_path: str,
        progress_callback: Optional[ProgressCallback] = None,
    ) -> bool:
        """Run ``get-pip.py`` to bootstrap pip.

        Parameters
        ----------
        get_pip_path:
            Path to the ``get-pip.py`` script.
        progress_callback:
            ``(progress: 0.0--1.0)`` called as pip bootstraps.

        Returns
        -------
        bool
            ``True`` on success, ``False`` on failure.
        """
        get_pip = Path(get_pip_path).resolve()
        if not get_pip.is_file():
            logger.error("get-pip.py not found: %s", get_pip)
            return False

        cmd = [self.python_exe, str(get_pip), "--no-warn-script-location"]
        logger.info("Bootstrapping pip: %s", " ".join(cmd))

        if progress_callback:
            progress_callback(0.0)

        env = self._build_env()

        try:
            process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                env=env,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except (FileNotFoundError, OSError) as exc:
            logger.error("Failed to start get-pip.py: %s", exc)
            return False

        assert process.stdout is not None
        for line in process.stdout:
            stripped = line.rstrip("\n\r")
            if stripped:
                logger.debug("get-pip: %s", stripped)

            if self.cancel_event.is_set():
                process.kill()
                logger.warning("get-pip cancelled.")
                return False

        process.wait()

        if process.returncode != 0:
            logger.error("get-pip.py exited with code %d", process.returncode)
            return False

        if progress_callback:
            progress_callback(1.0)

        logger.info("pip bootstrapped successfully.")
        return True

    def install_packages(
        self,
        args: list[str],
        progress_callback: Optional[ProgressCallback] = None,
        log_callback: Optional[LogCallback] = None,
    ) -> bool:
        """Run ``pip install`` with the given arguments.

        Parameters
        ----------
        args:
            Arguments passed directly to ``pip install``.  This can include
            package names, ``--index-url``, version specifiers, etc.
        progress_callback:
            ``(progress: 0.0--1.0)`` called as pip proceeds.  Progress is
            estimated by parsing "Downloading" and percentage lines from
            pip output.
        log_callback:
            ``(line: str)`` called for each line of pip output.

        Returns
        -------
        bool
            ``True`` on success, ``False`` on failure.
        """
        cmd = [
            self.python_exe,
            "-m",
            "pip",
            "install",
            "--no-input",
            "--progress-bar=on",
        ] + list(args)

        return self._run_pip(cmd, progress_callback, log_callback)

    def install_requirements(
        self,
        req_file: str,
        progress_callback: Optional[ProgressCallback] = None,
        log_callback: Optional[LogCallback] = None,
    ) -> bool:
        """Run ``pip install -r <req_file>``.

        Parameters
        ----------
        req_file:
            Path to the ``requirements.txt`` file.
        progress_callback:
            ``(progress: 0.0--1.0)`` called as pip proceeds.
        log_callback:
            ``(line: str)`` called for each line of pip output.

        Returns
        -------
        bool
            ``True`` on success, ``False`` on failure.
        """
        req_path = Path(req_file).resolve()
        if not req_path.is_file():
            logger.error("Requirements file not found: %s", req_path)
            return False

        cmd = [
            self.python_exe,
            "-m",
            "pip",
            "install",
            "--no-input",
            "--progress-bar=on",
            "-r",
            str(req_path),
        ]

        return self._run_pip(cmd, progress_callback, log_callback)

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------
    @staticmethod
    def _build_env() -> dict[str, str]:
        """Build environment dict with ``PIP_NO_CACHE_DIR=1``."""
        env = os.environ.copy()
        env["PIP_NO_CACHE_DIR"] = "1"
        return env

    def _run_pip(
        self,
        cmd: list[str],
        progress_callback: Optional[ProgressCallback],
        log_callback: Optional[LogCallback],
    ) -> bool:
        """Execute a pip command and stream its output through the progress parser."""
        logger.info("Running: %s", " ".join(cmd))

        env = self._build_env()
        stderr_lines: list[str] = []
        current_package = ""

        # We track packages seen to estimate overall progress.
        packages_downloading: list[str] = []
        packages_installed: list[str] = []

        try:
            process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
                env=env,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except FileNotFoundError as exc:
            msg = f"Python executable not found: {cmd[0]} ({exc})"
            logger.error(msg)
            if log_callback:
                log_callback(msg)
            return False
        except OSError as exc:
            msg = f"Failed to start pip: {exc}"
            logger.error(msg)
            if log_callback:
                log_callback(msg)
            return False

        # Read stderr in a background thread so it doesn't block.
        def _drain_stderr() -> None:
            assert process.stderr is not None
            for line in process.stderr:
                stripped = line.rstrip("\n\r")
                if stripped:
                    stderr_lines.append(stripped)
                    logger.debug("pip stderr: %s", stripped)

        stderr_thread = threading.Thread(target=_drain_stderr, daemon=True)
        stderr_thread.start()

        # Parse stdout line by line.
        assert process.stdout is not None
        for raw_line in process.stdout:
            line = raw_line.rstrip("\n\r")
            if not line:
                continue

            logger.debug("pip: %s", line)
            if log_callback:
                log_callback(line)

            # Check for cancellation.
            if self.cancel_event.is_set():
                process.kill()
                logger.warning("pip install cancelled.")
                if log_callback:
                    log_callback("--- Installation cancelled ---")
                return False

            # --- Downloading ---
            m = _RE_DOWNLOADING.search(line)
            if m:
                current_package = m.group(1).replace("_", "-").lower()
                if current_package not in packages_downloading:
                    packages_downloading.append(current_package)
                continue

            # --- Progress bar percentage ---
            m = _RE_PROGRESS_BAR.search(line)
            if m and current_package and progress_callback:
                pct = int(m.group(1)) / 100.0
                # Estimate overall progress: downloading phase is ~70%.
                if packages_downloading:
                    pkg_idx = len(packages_downloading) - 1
                    base = pkg_idx / max(len(packages_downloading), 1) * 0.7
                    step = pct / max(len(packages_downloading), 1) * 0.7
                    progress_callback(min(base + step, 0.7))
                continue

            # --- Installing ---
            m = _RE_INSTALLING.search(line)
            if m:
                pkg_names = [p.strip() for p in m.group(1).split(",")]
                if progress_callback:
                    progress_callback(0.75)
                if pkg_names:
                    current_package = pkg_names[-1].lower()
                continue

            # --- Successfully installed ---
            m = _RE_INSTALLED.search(line)
            if m:
                installed = m.group(1).split()
                for spec in installed:
                    name = re.split(r"-\d", spec, maxsplit=1)[0].lower()
                    packages_installed.append(name)
                if progress_callback:
                    progress_callback(1.0)
                continue

        process.wait()
        stderr_thread.join(timeout=5)

        if process.returncode != 0:
            error_text = "\n".join(stderr_lines) if stderr_lines else "Unknown pip error"
            logger.error("pip exited with code %d:\n%s", process.returncode, error_text)
            if log_callback:
                log_callback(f"pip failed (exit code {process.returncode})")
                for err_line in stderr_lines:
                    log_callback(err_line)
            return False

        logger.info("pip install completed successfully.")
        return True


# ---------------------------------------------------------------------------
# Quick self-test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys

    logging.basicConfig(level=logging.DEBUG)

    if len(sys.argv) < 3:
        print("Usage: python pip_runner.py <python_exe> <package ...>")
        sys.exit(1)

    py = sys.argv[1]
    pkgs = sys.argv[2:]
    runner = PipRunner(py)

    def _progress(p: float) -> None:
        print(f"  Progress: {p:.0%}")

    def _log(line: str) -> None:
        print(f"  > {line}")

    ok = runner.install_packages(pkgs, progress_callback=_progress, log_callback=_log)
    if ok:
        print("Installation succeeded.")
    else:
        print("Installation failed.")
        sys.exit(1)
