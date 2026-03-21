#!/usr/bin/env python3
"""Quran Video Pipeline -- GUI Launcher.

Main entry point for the application.  Launched via::

    pythonw.exe qvp_launcher.pyw

Resolves the install directory, configures environment variables and
logging, then shows either the first-run SetupWizard or the MainWindow
depending on whether ``<install_dir>/data/.setup_complete`` exists.
"""

from __future__ import annotations

import logging
import os
import sys
import traceback
from pathlib import Path
from typing import NoReturn

# ---------------------------------------------------------------------------
# Resolve install directory
# ---------------------------------------------------------------------------
# Layout:  <install>/app/launcher/qvp_launcher.pyw
# So install dir = parent of parent of this script's directory.
SCRIPT_DIR = Path(__file__).resolve().parent
INSTALL_DIR = (SCRIPT_DIR / ".." / "..").resolve()

# ---------------------------------------------------------------------------
# Environment variables
# ---------------------------------------------------------------------------
os.environ["QVP_INSTALL_DIR"] = str(INSTALL_DIR)
os.environ["QVP_QURAN_DATA_DIR"] = str(INSTALL_DIR / "data" / "quran")
os.environ["QVP_FONTS_DIR"] = str(INSTALL_DIR / "app" / "fonts")
os.environ["HF_HOME"] = str(INSTALL_DIR / "data" / "models")

# ---------------------------------------------------------------------------
# DLL search path -- _tkinter.pyd needs tcl86t.dll / tk86t.dll from python/
# ---------------------------------------------------------------------------
_python_dir = INSTALL_DIR / "python"
if _python_dir.is_dir():
    os.add_dll_directory(str(_python_dir))
    os.environ["TCL_LIBRARY"] = str(_python_dir / "Lib" / "tcl8.6")
    os.environ["TK_LIBRARY"] = str(_python_dir / "Lib" / "tk8.6")

# ---------------------------------------------------------------------------
# Vendor path -- CustomTkinter and other vendored packages live here
# ---------------------------------------------------------------------------
_vendor_dir = INSTALL_DIR / "app" / "vendor"
if _vendor_dir.is_dir() and str(_vendor_dir) not in sys.path:
    sys.path.insert(0, str(_vendor_dir))

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
LOG_DIR = INSTALL_DIR / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)
LOG_FILE = LOG_DIR / "qvp.log"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s -- %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE, encoding="utf-8"),
        logging.StreamHandler(sys.stderr),
    ],
)
logger = logging.getLogger("qvp.launcher")

# ---------------------------------------------------------------------------
# CustomTkinter setup
# ---------------------------------------------------------------------------
try:
    import customtkinter  # noqa: E402
except Exception:
    logger.critical(
        "Failed to import customtkinter: %s", traceback.format_exc()
    )
    sys.exit(1)

customtkinter.set_appearance_mode("dark")

# Load saved theme from settings, falling back to "blue"
_saved_theme = "blue"
_settings_file = INSTALL_DIR / "data" / "settings.json"
if _settings_file.exists():
    try:
        import json as _json
        with open(_settings_file, "r", encoding="utf-8") as _fh:
            _saved_settings = _json.load(_fh)
        _saved_theme = _saved_settings.get("theme", "blue")
    except Exception:
        pass
try:
    customtkinter.set_default_color_theme(_saved_theme)
except Exception:
    logger.warning("Saved theme '%s' is invalid, falling back to 'blue'", _saved_theme)
    customtkinter.set_default_color_theme("blue")


# ---------------------------------------------------------------------------
# Uncaught exception handler
# ---------------------------------------------------------------------------
def _show_error_dialog(title: str, message: str) -> None:
    """Display a friendly error dialog using CustomTkinter."""
    try:
        dialog = customtkinter.CTk()
        dialog.title(title)
        dialog.geometry("520x320")
        dialog.resizable(False, False)

        frame = customtkinter.CTkFrame(dialog)
        frame.pack(fill="both", expand=True, padx=20, pady=20)

        heading = customtkinter.CTkLabel(
            frame,
            text=title,
            font=customtkinter.CTkFont(size=18, weight="bold"),
        )
        heading.pack(pady=(10, 5))

        text_box = customtkinter.CTkTextbox(frame, wrap="word", height=180)
        text_box.pack(fill="both", expand=True, padx=10, pady=5)
        text_box.insert("1.0", message)
        text_box.configure(state="disabled")

        close_btn = customtkinter.CTkButton(
            frame, text="Close", command=dialog.destroy
        )
        close_btn.pack(pady=(5, 10))

        dialog.mainloop()
    except Exception:
        # If even the dialog fails, fall back to stderr.
        print(f"FATAL -- {title}\n{message}", file=sys.stderr)


def _uncaught_exception_handler(
    exc_type: type[BaseException],
    exc_value: BaseException,
    exc_tb: object,
) -> None:
    """Global handler for uncaught exceptions."""
    if issubclass(exc_type, KeyboardInterrupt):
        sys.__excepthook__(exc_type, exc_value, exc_tb)
        return

    tb_text = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
    logger.critical("Uncaught exception:\n%s", tb_text)

    friendly = (
        "An unexpected error occurred. Details have been written to:\n"
        f"  {LOG_FILE}\n\n"
        f"{tb_text}"
    )
    _show_error_dialog("Quran Video Pipeline -- Error", friendly)


sys.excepthook = _uncaught_exception_handler


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> NoReturn:
    """Launch the appropriate window based on setup state."""
    logger.info("Install directory: %s", INSTALL_DIR)
    logger.info("QVP_INSTALL_DIR   = %s", os.environ["QVP_INSTALL_DIR"])
    logger.info("QVP_QURAN_DATA_DIR= %s", os.environ["QVP_QURAN_DATA_DIR"])
    logger.info("QVP_FONTS_DIR     = %s", os.environ["QVP_FONTS_DIR"])
    logger.info("HF_HOME           = %s", os.environ["HF_HOME"])

    setup_marker = INSTALL_DIR / "data" / ".setup_complete"

    if setup_marker.exists():
        logger.info("Setup complete marker found -- launching main window.")
        from views.main_window import MainWindow  # type: ignore[import-untyped]

        app = MainWindow(install_dir=INSTALL_DIR)
    else:
        logger.info("First run detected -- launching setup wizard.")
        from views.setup_wizard import SetupWizard  # type: ignore[import-untyped]

        app = SetupWizard(install_dir=INSTALL_DIR)

    app.mainloop()
    sys.exit(0)


if __name__ == "__main__":
    main()
