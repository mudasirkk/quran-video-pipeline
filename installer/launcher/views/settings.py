"""Application settings panel for Quran Video Pipeline.

Opens as a CTkToplevel window with controls for whisper model selection,
device preference, theme, output directory, review server port, and a
reset-setup action.
"""

from __future__ import annotations

import json
import logging
import threading
from pathlib import Path
from tkinter import filedialog
from typing import Any

import customtkinter  # type: ignore[import-untyped]

from utils.gpu_detect import detect_nvidia_gpu

logger = logging.getLogger("qvp.settings")

# ---------------------------------------------------------------------------
# Whisper model choices — (model_id, display_label)
# ---------------------------------------------------------------------------
_WHISPER_MODELS: list[tuple[str, str]] = [
    ("tarteel-ai/whisper-tiny-ar-quran", "Fastest (~150 MB)"),
    ("tarteel-ai/whisper-base-ar-quran", "Recommended (~290 MB)"),
    ("IJyad/whisper-large-v3-Tarteel", "Most Accurate (~3 GB)"),
]

_WHISPER_MODEL_IDS = [m[0] for m in _WHISPER_MODELS]
_WHISPER_DISPLAY = [f"{m[0].split('/')[-1]}  —  {m[1]}" for m in _WHISPER_MODELS]

# ---------------------------------------------------------------------------
# Available themes
# ---------------------------------------------------------------------------
_THEMES = ["blue", "green", "dark-blue"]

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------
_DEFAULTS: dict[str, Any] = {
    "whisper_model": "tarteel-ai/whisper-base-ar-quran",
    "device": "cpu",
    "theme": "blue",
    "output_dir": "",
    "review_port": 5050,
}


# ═══════════════════════════════════════════════════════════════════════════
# SettingsWindow
# ═══════════════════════════════════════════════════════════════════════════
class SettingsWindow(customtkinter.CTkToplevel):
    """Modal settings panel."""

    WIDTH = 560
    HEIGHT = 560

    def __init__(self, master: Any, install_dir: Path, **kwargs: Any) -> None:
        super().__init__(master, **kwargs)

        self.install_dir = install_dir
        self._settings_path = install_dir / "data" / "settings.json"

        self.title("Settings — Quran Video Pipeline")
        self.geometry(f"{self.WIDTH}x{self.HEIGHT}")
        self.resizable(False, False)
        self.transient(master)
        self.grab_set()

        # Centre on parent
        self.update_idletasks()
        px = master.winfo_x() if hasattr(master, "winfo_x") else 200
        py = master.winfo_y() if hasattr(master, "winfo_y") else 200
        pw = master.winfo_width() if hasattr(master, "winfo_width") else 900
        ph = master.winfo_height() if hasattr(master, "winfo_height") else 650
        x = px + (pw - self.WIDTH) // 2
        y = py + (ph - self.HEIGHT) // 2
        self.geometry(f"+{x}+{y}")

        # Load existing settings
        self._settings = self._load_settings()

        # Build UI
        self._build_ui()

        # Kick off GPU detection in background
        self._detect_gpu_async()

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------
    def _load_settings(self) -> dict[str, Any]:
        settings = dict(_DEFAULTS)
        if self._settings_path.exists():
            try:
                with open(self._settings_path, "r", encoding="utf-8") as fh:
                    stored = json.load(fh)
                settings.update(stored)
            except Exception as exc:
                logger.warning("Failed to load settings: %s", exc)
        return settings

    def _save_settings(self) -> None:
        self._settings_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self._settings_path, "w", encoding="utf-8") as fh:
            json.dump(self._settings, fh, indent=2, ensure_ascii=False)
        logger.info("Settings saved to %s", self._settings_path)

    # ------------------------------------------------------------------
    # UI
    # ------------------------------------------------------------------
    def _build_ui(self) -> None:
        container = customtkinter.CTkScrollableFrame(self)
        container.pack(fill="both", expand=True, padx=20, pady=(15, 5))

        # --- Whisper Model ---
        self._add_section_label(container, "Whisper Model")

        current_model = self._settings.get("whisper_model", _DEFAULTS["whisper_model"])
        try:
            model_index = _WHISPER_MODEL_IDS.index(current_model)
        except ValueError:
            model_index = 1  # default to recommended

        self._whisper_var = customtkinter.StringVar(value=_WHISPER_DISPLAY[model_index])
        customtkinter.CTkOptionMenu(
            container,
            variable=self._whisper_var,
            values=_WHISPER_DISPLAY,
            width=460,
        ).pack(padx=10, pady=(0, 12), anchor="w")

        # --- Device ---
        self._add_section_label(container, "Device")

        self._device_var = customtkinter.StringVar(
            value=self._settings.get("device", "cpu")
        )

        device_frame = customtkinter.CTkFrame(container, fg_color="transparent")
        device_frame.pack(fill="x", padx=10, pady=(0, 4))

        customtkinter.CTkRadioButton(
            device_frame,
            text="GPU (faster, recommended)",
            variable=self._device_var,
            value="gpu",
        ).pack(anchor="w", pady=2)

        customtkinter.CTkRadioButton(
            device_frame,
            text="CPU only (slower but always works)",
            variable=self._device_var,
            value="cpu",
        ).pack(anchor="w", pady=2)

        self._gpu_detect_label = customtkinter.CTkLabel(
            container,
            text="Detecting GPU...",
            font=customtkinter.CTkFont(size=11),
            text_color="gray60",
        )
        self._gpu_detect_label.pack(padx=10, pady=(0, 12), anchor="w")

        # --- Theme ---
        self._add_section_label(container, "Default Theme")

        self._theme_var = customtkinter.StringVar(
            value=self._settings.get("theme", "blue")
        )
        customtkinter.CTkOptionMenu(
            container,
            variable=self._theme_var,
            values=_THEMES,
            width=200,
        ).pack(padx=10, pady=(0, 12), anchor="w")

        # --- Default Output Directory ---
        self._add_section_label(container, "Default Output Directory")

        dir_frame = customtkinter.CTkFrame(container, fg_color="transparent")
        dir_frame.pack(fill="x", padx=10, pady=(0, 12))

        self._output_dir_var = customtkinter.StringVar(
            value=self._settings.get("output_dir", "")
        )
        self._dir_entry = customtkinter.CTkEntry(
            dir_frame,
            textvariable=self._output_dir_var,
            width=350,
            placeholder_text="(uses project folder by default)",
        )
        self._dir_entry.pack(side="left", padx=(0, 8))

        customtkinter.CTkButton(
            dir_frame,
            text="Browse\u2026",
            width=90,
            command=self._browse_output_dir,
        ).pack(side="left")

        # --- Review Server Port ---
        self._add_section_label(container, "Review Server Port")

        self._port_var = customtkinter.StringVar(
            value=str(self._settings.get("review_port", 5050))
        )
        customtkinter.CTkEntry(
            container, textvariable=self._port_var, width=100
        ).pack(padx=10, pady=(0, 12), anchor="w")

        # --- Reset Setup ---
        self._add_section_label(container, "Reset Setup")
        customtkinter.CTkLabel(
            container,
            text="Delete setup marker and re-run the first-time setup wizard.",
            font=customtkinter.CTkFont(size=11),
            text_color="gray60",
        ).pack(padx=10, anchor="w")
        customtkinter.CTkButton(
            container,
            text="Reset Setup",
            width=140,
            fg_color="red",
            hover_color="#aa0000",
            command=self._on_reset_setup,
        ).pack(padx=10, pady=(4, 15), anchor="w")

        # --- Save / Cancel ---
        btn_frame = customtkinter.CTkFrame(self, fg_color="transparent")
        btn_frame.pack(fill="x", padx=20, pady=(5, 15))

        customtkinter.CTkButton(
            btn_frame, text="Cancel", width=100, fg_color="gray40", command=self.destroy
        ).pack(side="right", padx=(8, 0))

        customtkinter.CTkButton(
            btn_frame, text="Save", width=100, command=self._on_save
        ).pack(side="right")

    @staticmethod
    def _add_section_label(parent: Any, text: str) -> None:
        customtkinter.CTkLabel(
            parent,
            text=text,
            font=customtkinter.CTkFont(size=14, weight="bold"),
            anchor="w",
        ).pack(fill="x", padx=10, pady=(8, 3))

    # ------------------------------------------------------------------
    # GPU detection
    # ------------------------------------------------------------------
    def _detect_gpu_async(self) -> None:
        threading.Thread(target=self._run_gpu_detect, daemon=True).start()

    def _run_gpu_detect(self) -> None:
        try:
            info = detect_nvidia_gpu()
        except Exception:
            info = None
        self.after(0, lambda: self._show_gpu_result(info))

    def _show_gpu_result(self, info: dict[str, Any] | None) -> None:
        if info is not None:
            name = info.get("name", "NVIDIA GPU")
            vram = info.get("memory_mb", 0)
            vram_text = f" ({vram} MB VRAM)" if vram else ""
            self._gpu_detect_label.configure(
                text=f"Detected: {name}{vram_text}",
                text_color="green",
            )
        else:
            self._gpu_detect_label.configure(
                text="No NVIDIA GPU detected",
                text_color="orange",
            )

    # ------------------------------------------------------------------
    # Actions
    # ------------------------------------------------------------------
    def _browse_output_dir(self) -> None:
        chosen = filedialog.askdirectory(
            title="Select Default Output Directory",
            mustexist=True,
        )
        if chosen:
            self._output_dir_var.set(chosen)

    def _on_save(self) -> None:
        # Resolve whisper model from display string back to model id
        display = self._whisper_var.get()
        try:
            model_idx = _WHISPER_DISPLAY.index(display)
            whisper_model = _WHISPER_MODEL_IDS[model_idx]
        except ValueError:
            whisper_model = _DEFAULTS["whisper_model"]

        # Validate port
        try:
            port = int(self._port_var.get())
            if not (1024 <= port <= 65535):
                raise ValueError
        except ValueError:
            port = _DEFAULTS["review_port"]

        self._settings.update(
            {
                "whisper_model": whisper_model,
                "device": self._device_var.get(),
                "theme": self._theme_var.get(),
                "output_dir": self._output_dir_var.get(),
                "review_port": port,
            }
        )

        self._save_settings()

        # Apply the new color theme — requires restart for full effect
        new_theme = self._theme_var.get()
        try:
            customtkinter.set_default_color_theme(new_theme)
        except Exception as exc:
            logger.warning("Failed to apply theme '%s': %s", new_theme, exc)
        logger.info("Theme changed to '%s'.", new_theme)

        self.destroy()

    def _on_reset_setup(self) -> None:
        dialog = customtkinter.CTkInputDialog(
            text="Type 'reset' to confirm:",
            title="Reset Setup?",
        )
        response = (dialog.get_input() or "").strip().lower()
        if response != "reset":
            return

        marker = self.install_dir / "data" / ".setup_complete"
        if marker.exists():
            marker.unlink()
            logger.info("Setup marker deleted: %s", marker)

        # Close the entire application — user must relaunch
        self.destroy()
        master = self.master
        if master and hasattr(master, "destroy"):
            master.destroy()
