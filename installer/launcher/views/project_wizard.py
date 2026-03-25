"""Six-step project wizard for creating a new Quran video project.

Opens as a CTkToplevel window and walks the user through audio selection,
prayer details, surah detection, audio effects, theme, and output settings.
On completion it writes a ``config.yaml`` via :func:`utils.config_builder.build_config`
and launches the :class:`~views.pipeline_runner.PipelineRunner`.
"""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime
from pathlib import Path
from tkinter import filedialog
from typing import Any, Callable, Optional

import customtkinter  # type: ignore[import-untyped]

from utils.config_builder import build_config_yaml, ProjectConfig

logger = logging.getLogger("qvp.project_wizard")

# ---------------------------------------------------------------------------
# Surah name lookup (1-114)
# ---------------------------------------------------------------------------
_SURAH_NAMES: list[str] = [
    "Al-Fatihah", "Al-Baqarah", "Aal-Imran", "An-Nisa", "Al-Ma'idah",
    "Al-An'am", "Al-A'raf", "Al-Anfal", "At-Tawbah", "Yunus",
    "Hud", "Yusuf", "Ar-Ra'd", "Ibrahim", "Al-Hijr",
    "An-Nahl", "Al-Isra", "Al-Kahf", "Maryam", "Ta-Ha",
    "Al-Anbiya", "Al-Hajj", "Al-Mu'minun", "An-Nur", "Al-Furqan",
    "Ash-Shu'ara", "An-Naml", "Al-Qasas", "Al-Ankabut", "Ar-Rum",
    "Luqman", "As-Sajdah", "Al-Ahzab", "Saba", "Fatir",
    "Ya-Sin", "As-Saffat", "Sad", "Az-Zumar", "Ghafir",
    "Fussilat", "Ash-Shura", "Az-Zukhruf", "Ad-Dukhan", "Al-Jathiyah",
    "Al-Ahqaf", "Muhammad", "Al-Fath", "Al-Hujurat", "Qaf",
    "Adh-Dhariyat", "At-Tur", "An-Najm", "Al-Qamar", "Ar-Rahman",
    "Al-Waqi'ah", "Al-Hadid", "Al-Mujadilah", "Al-Hashr", "Al-Mumtahanah",
    "As-Saff", "Al-Jumu'ah", "Al-Munafiqun", "At-Taghabun", "At-Talaq",
    "At-Tahrim", "Al-Mulk", "Al-Qalam", "Al-Haqqah", "Al-Ma'arij",
    "Nuh", "Al-Jinn", "Al-Muzzammil", "Al-Muddaththir", "Al-Qiyamah",
    "Al-Insan", "Al-Mursalat", "An-Naba", "An-Nazi'at", "Abasa",
    "At-Takwir", "Al-Infitar", "Al-Mutaffifin", "Al-Inshiqaq", "Al-Buruj",
    "At-Tariq", "Al-A'la", "Al-Ghashiyah", "Al-Fajr", "Al-Balad",
    "Ash-Shams", "Al-Lail", "Ad-Duha", "Ash-Sharh", "At-Tin",
    "Al-Alaq", "Al-Qadr", "Al-Bayyinah", "Az-Zalzalah", "Al-Adiyat",
    "Al-Qari'ah", "At-Takathur", "Al-Asr", "Al-Humazah", "Al-Fil",
    "Quraysh", "Al-Ma'un", "Al-Kawthar", "Al-Kafirun", "An-Nasr",
    "Al-Masad", "Al-Ikhlas", "Al-Falaq", "An-Nas",
]

# Theme definitions: (id, display_name, preview_color)
_THEMES: list[tuple[str, str, str]] = [
    ("midnight-navy", "Midnight Navy", "#0d1b2a"),
    ("parchment-classic", "Parchment Classic", "#f5f0e8"),
    ("emerald-garden", "Emerald Garden", "#051a0a"),
    ("desert-gold", "Desert Gold", "#1a0f05"),
    ("sunset-warm", "Sunset Warm", "#7c2d12"),
    ("royal-purple", "Royal Purple", "#0d051a"),
    ("minimal-white", "Minimal White", "#ffffff"),
    ("deep-space", "Deep Space", "#030810"),
]

_STEP_TITLES = [
    "Audio File",
    "Prayer Details",
    "Surah Detection",
    "Audio Effects",
    "Theme Selection",
    "Output & Review",
]


# ═══════════════════════════════════════════════════════════════════════════
# ProjectWizard
# ═══════════════════════════════════════════════════════════════════════════
class ProjectWizard(customtkinter.CTkToplevel):
    """Six-step new-project wizard."""

    WIDTH = 820
    HEIGHT = 640

    def __init__(
        self,
        master: Any,
        install_dir: Path,
        on_complete: Optional[Callable[[], None]] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(master, **kwargs)

        self.install_dir = install_dir
        self.projects_dir = install_dir / "projects"
        self.projects_dir.mkdir(parents=True, exist_ok=True)
        self._on_complete = on_complete

        # --- window chrome ---
        self.title("New Video Project")
        self.geometry(f"{self.WIDTH}x{self.HEIGHT}")
        self.resizable(False, False)
        self.transient(master)
        self.grab_set()
        self._centre_on_parent(master)

        # --- wizard data ---
        self.data: dict[str, Any] = {
            "audio_path": "",
            "prayer_type": "Taraweeh",
            "rakat_count": 10,
            "rakat_per_video": 2,
            "surah_detection": "auto",
            "surahs_recited": {},
            "audio_effects": "default",
            "noise_reduction": 80,
            "reverb_amount": 15,
            "target_loudness": -16,
            "reciter_profile": "Universal (default)",
            "theme": "midnight-navy",
            "project_name": "",
            "output_dir": "",
            "video_preset": "balanced",
        }

        # --- step indicator ---
        self._indicator_frame = customtkinter.CTkFrame(self, fg_color="transparent", height=50)
        self._indicator_frame.pack(fill="x", padx=30, pady=(15, 0))
        self._indicator_frame.pack_propagate(False)

        self._step_label = customtkinter.CTkLabel(
            self._indicator_frame,
            text="",
            font=customtkinter.CTkFont(size=15, weight="bold"),
        )
        self._step_label.pack(side="left", padx=(5, 15))

        self._dot_labels: list[customtkinter.CTkLabel] = []
        dot_frame = customtkinter.CTkFrame(self._indicator_frame, fg_color="transparent")
        dot_frame.pack(side="right", padx=5)
        for i in range(6):
            dot = customtkinter.CTkLabel(
                dot_frame,
                text="\u25cf",
                font=customtkinter.CTkFont(size=14),
                text_color="gray50",
            )
            dot.pack(side="left", padx=3)
            self._dot_labels.append(dot)

        # --- step container ---
        self._container = customtkinter.CTkFrame(self, fg_color="transparent")
        self._container.pack(fill="both", expand=True, padx=30, pady=(10, 15))

        # --- build all steps ---
        self._steps: list[customtkinter.CTkFrame] = [
            _StepAudio(self._container, wizard=self),
            _StepPrayer(self._container, wizard=self),
            _StepSurahDetection(self._container, wizard=self),
            _StepAudioEffects(self._container, wizard=self),
            _StepTheme(self._container, wizard=self),
            _StepOutput(self._container, wizard=self),
        ]
        self._current_step = 0
        self._show_step(0)

    # ------------------------------------------------------------------
    # Navigation
    # ------------------------------------------------------------------
    def _centre_on_parent(self, parent: Any) -> None:
        self.update_idletasks()
        try:
            px = parent.winfo_x()
            py = parent.winfo_y()
            pw = parent.winfo_width()
            ph = parent.winfo_height()
        except Exception:
            px, py, pw, ph = 200, 200, 900, 650
        x = px + (pw - self.WIDTH) // 2
        y = py + (ph - self.HEIGHT) // 2
        self.geometry(f"+{max(0, x)}+{max(0, y)}")

    def _show_step(self, index: int) -> None:
        for s in self._steps:
            s.pack_forget()
        self._current_step = index
        self._steps[index].pack(fill="both", expand=True)
        self._step_label.configure(
            text=f"Step {index + 1} of 6 \u2014 {_STEP_TITLES[index]}"
        )
        for i, dot in enumerate(self._dot_labels):
            if i < index:
                dot.configure(text_color="#1f6aa5")
            elif i == index:
                dot.configure(text_color="white")
            else:
                dot.configure(text_color="gray50")

        if hasattr(self._steps[index], "on_show"):
            self._steps[index].on_show()

    def next_step(self) -> None:
        if self._current_step < 5:
            self._show_step(self._current_step + 1)

    def prev_step(self) -> None:
        if self._current_step > 0:
            self._show_step(self._current_step - 1)

    def cancel(self) -> None:
        self.destroy()

    def start_processing(self) -> None:
        """Build config.yaml and launch the pipeline runner."""
        # Ensure project directory
        project_name = self.data.get("project_name", "").strip()
        if not project_name:
            project_name = self._generate_project_name()
            self.data["project_name"] = project_name

        project_dir = self.projects_dir / project_name
        project_dir.mkdir(parents=True, exist_ok=True)

        # Set output directory if not customised
        if not self.data.get("output_dir"):
            self.data["output_dir"] = str(project_dir / "output")

        # Map video preset display to key
        preset_map = {
            "Fast (preview)": "fast",
            "Balanced (recommended)": "balanced",
            "High Quality (slow)": "high",
        }
        self.data["video_preset"] = preset_map.get(
            self.data.get("video_preset", "Balanced (recommended)"), "balanced"
        )

        # Map prayer type to lowercase
        self.data["prayer_type"] = self.data.get("prayer_type", "taraweeh").lower()

        # Map rakat_per_video: handle "All in one video"
        rpv = self.data.get("rakat_per_video", 2)
        if rpv == "All in one video":
            self.data["rakat_per_video"] = self.data.get("rakat_count", 10)
        else:
            self.data["rakat_per_video"] = int(rpv)

        # Build config.yaml -- build_config expects project root with config.example.yaml.
        # We copy config.example.yaml to project_dir first, build there, then clean up.
        app_root = self.install_dir / "app" / "pipeline"
        example_src = app_root / "config.example.yaml"
        if not example_src.exists():
            # Try project root fallback for dev
            example_src = Path(__file__).resolve().parents[3] / "config.example.yaml"

        example_dest = project_dir / "config.example.yaml"
        if example_src.exists() and not example_dest.exists():
            import shutil
            shutil.copy2(str(example_src), str(example_dest))

        try:
            # Map reciter profile: "Universal (default)" -> "universal"
            reciter = self.data.get("reciter_profile", "Universal (default)")
            if "universal" in reciter.lower() or "default" in reciter.lower():
                effects_profile = "universal"
            else:
                effects_profile = reciter

            # Map surahs_recited dict: empty dict -> None
            surahs_manual = self.data.get("surahs_recited") or None
            if isinstance(surahs_manual, dict) and not surahs_manual:
                surahs_manual = None

            # Load settings from launcher settings.json
            review_port = 5050
            whisper_model = "tarteel-ai/whisper-base-ar-quran"
            device = "auto"
            settings_path = self.install_dir / "data" / "settings.json"
            if settings_path.exists():
                try:
                    import json
                    with open(settings_path, "r", encoding="utf-8") as fh:
                        saved = json.load(fh)
                    review_port = int(saved.get("review_port", 5050))
                    whisper_model = saved.get("whisper_model", whisper_model)
                    device = saved.get("device", device)
                except Exception:
                    pass

            project_config = ProjectConfig(
                project_name=self.data["project_name"],
                audio_path=self.data["audio_path"],
                prayer_type=self.data["prayer_type"],
                rakat_count=int(self.data.get("rakat_count", 10)),
                rakat_per_video=int(self.data.get("rakat_per_video", 2)),
                surah_detection=self.data.get("surah_detection", "auto"),
                surahs_manual=surahs_manual,
                audio_effects_profile=effects_profile,
                theme=self.data.get("theme", "midnight-navy"),
                output_dir=self.data.get("output_dir", str(project_dir / "output")),
                video_quality=self.data.get("video_preset", "balanced"),
                review_port=review_port,
                whisper_model=whisper_model,
                device=device,
            )
            config_path = build_config_yaml(
                project_config, str(project_dir / "config.yaml")
            )
            logger.info("Config written to %s", config_path)

            # If the user customized a theme in the browser, save it
            custom_theme = self.data.get("_custom_theme_data")
            if isinstance(custom_theme, dict) and custom_theme:
                try:
                    import sys as _sys
                    pipeline_dir = str(self.install_dir / "app" / "pipeline")
                    if pipeline_dir not in _sys.path:
                        _sys.path.insert(0, pipeline_dir)
                    from qvp.ui.server import _save_custom_theme
                    saved_name = _save_custom_theme(custom_theme)
                    logger.info("Custom theme saved as: %s", saved_name)
                except Exception as exc:
                    logger.warning("Could not save custom theme: %s", exc)

        except Exception as exc:
            logger.error("Failed to build config: %s", exc, exc_info=True)
            _show_error(self, f"Failed to create config:\n{exc}")
            return

        # Clean up the example copy
        if example_dest.exists():
            try:
                example_dest.unlink()
            except OSError:
                pass

        # Launch pipeline runner
        try:
            from views.pipeline_runner import PipelineRunner  # type: ignore[import-not-found]

            master = self.master
            install_dir = self.install_dir
            on_complete = self._on_complete
            self.destroy()
            PipelineRunner(
                master=master,
                install_dir=install_dir,
                config_path=config_path,
            )
        except ImportError:
            logger.error("PipelineRunner not available", exc_info=True)
            _show_error(self, "Pipeline runner view is not available.")
            return

        if on_complete:
            on_complete()

    def _generate_project_name(self) -> str:
        prayer = self.data.get("prayer_type", "taraweeh").lower()
        date_str = datetime.now().strftime("%Y-%m-%d")
        base = f"{date_str}_{prayer}"
        name = base
        counter = 1
        while (self.projects_dir / name).exists():
            name = f"{base}_{counter}"
            counter += 1
        return name


# ═══════════════════════════════════════════════════════════════════════════
# Step 1 — Audio File
# ═══════════════════════════════════════════════════════════════════════════
class _StepAudio(customtkinter.CTkFrame):
    def __init__(self, master: Any, wizard: ProjectWizard) -> None:
        super().__init__(master, fg_color="transparent")
        self.wizard = wizard

        # Drag-and-drop zone
        self._drop_zone = customtkinter.CTkFrame(
            self,
            height=180,
            corner_radius=12,
            border_width=2,
            border_color="gray40",
        )
        self._drop_zone.pack(fill="x", pady=(20, 10))
        self._drop_zone.pack_propagate(False)

        self._drop_label = customtkinter.CTkLabel(
            self._drop_zone,
            text="Drop audio file here or click Browse",
            font=customtkinter.CTkFont(size=16),
            text_color="gray60",
        )
        self._drop_label.pack(expand=True)

        customtkinter.CTkButton(
            self,
            text="Browse...",
            width=160,
            height=36,
            command=self._browse,
        ).pack(pady=(0, 10))

        # File info
        self._info_frame = customtkinter.CTkFrame(self, fg_color="transparent")
        self._info_frame.pack(fill="x", pady=(5, 0))

        self._file_name_label = customtkinter.CTkLabel(
            self._info_frame,
            text="",
            font=customtkinter.CTkFont(size=13),
            anchor="w",
        )
        self._file_name_label.pack(anchor="w", padx=5)

        self._file_size_label = customtkinter.CTkLabel(
            self._info_frame,
            text="",
            font=customtkinter.CTkFont(size=12),
            text_color="gray60",
            anchor="w",
        )
        self._file_size_label.pack(anchor="w", padx=5)

        self._error_label = customtkinter.CTkLabel(
            self, text="", font=customtkinter.CTkFont(size=12), text_color="red"
        )
        self._error_label.pack(pady=(5, 0))

        # Navigation
        nav = customtkinter.CTkFrame(self, fg_color="transparent")
        nav.pack(side="bottom", fill="x", pady=(10, 0))
        customtkinter.CTkButton(
            nav, text="Cancel", width=100, fg_color="gray40", command=self.wizard.cancel
        ).pack(side="left")
        self._next_btn = customtkinter.CTkButton(
            nav, text="Next \u2192", width=100, command=self._on_next
        )
        self._next_btn.pack(side="right")

        # Show existing selection if re-visiting
        if self.wizard.data.get("audio_path"):
            self._update_file_info(self.wizard.data["audio_path"])

    def _browse(self) -> None:
        filetypes = [
            ("Audio Files", "*.m4a *.mp3 *.wav *.flac *.ogg *.aac *.wma *.opus *.webm"),
            ("All Files", "*.*"),
        ]
        path = filedialog.askopenfilename(
            title="Select Audio File",
            filetypes=filetypes,
            parent=self.wizard,
        )
        if path:
            self._update_file_info(path)

    def _update_file_info(self, path: str) -> None:
        self.wizard.data["audio_path"] = path
        name = os.path.basename(path)
        try:
            size_bytes = os.path.getsize(path)
            if size_bytes > 1024 * 1024:
                size_text = f"{size_bytes / (1024 * 1024):.1f} MB"
            elif size_bytes > 1024:
                size_text = f"{size_bytes / 1024:.1f} KB"
            else:
                size_text = f"{size_bytes} bytes"
        except OSError:
            size_text = "unknown size"

        self._file_name_label.configure(text=f"File: {name}")
        self._file_size_label.configure(text=f"Size: {size_text}")
        self._drop_label.configure(text=f"\u2705  {name}", text_color="green")
        self._error_label.configure(text="")

    def _on_next(self) -> None:
        path = self.wizard.data.get("audio_path", "")
        if not path or not os.path.isfile(path):
            self._error_label.configure(text="Please select a valid audio file.")
            return
        if os.path.getsize(path) == 0:
            self._error_label.configure(text="Selected file is empty.")
            return
        self._error_label.configure(text="")
        self.wizard.next_step()


# ═══════════════════════════════════════════════════════════════════════════
# Step 2 — Prayer Details
# ═══════════════════════════════════════════════════════════════════════════
class _StepPrayer(customtkinter.CTkFrame):
    def __init__(self, master: Any, wizard: ProjectWizard) -> None:
        super().__init__(master, fg_color="transparent")
        self.wizard = wizard

        customtkinter.CTkLabel(
            self,
            text="Prayer Details",
            font=customtkinter.CTkFont(size=20, weight="bold"),
        ).pack(pady=(15, 20))

        form = customtkinter.CTkFrame(self, fg_color="transparent")
        form.pack(fill="x", padx=20)

        # Prayer type
        customtkinter.CTkLabel(
            form, text="Prayer Type:", font=customtkinter.CTkFont(size=14), anchor="w"
        ).pack(anchor="w", pady=(0, 3))

        self._prayer_var = customtkinter.StringVar(
            value=self.wizard.data.get("prayer_type", "Taraweeh")
        )
        customtkinter.CTkOptionMenu(
            form,
            variable=self._prayer_var,
            values=["Taraweeh", "Qiyam", "Tahajjud", "Other"],
            width=250,
            command=self._on_prayer_change,
        ).pack(anchor="w", pady=(0, 15))

        # Rakat count
        customtkinter.CTkLabel(
            form, text="Rakat Count:", font=customtkinter.CTkFont(size=14), anchor="w"
        ).pack(anchor="w", pady=(0, 3))

        self._rakat_var = customtkinter.StringVar(
            value=str(self.wizard.data.get("rakat_count", 10))
        )
        self._rakat_entry = customtkinter.CTkEntry(
            form, textvariable=self._rakat_var, width=120
        )
        self._rakat_entry.pack(anchor="w", pady=(0, 15))

        # Rakats per video
        customtkinter.CTkLabel(
            form,
            text="Rakats Per Video:",
            font=customtkinter.CTkFont(size=14),
            anchor="w",
        ).pack(anchor="w", pady=(0, 3))

        self._rpv_var = customtkinter.StringVar(
            value=str(self.wizard.data.get("rakat_per_video", 2))
        )
        customtkinter.CTkOptionMenu(
            form,
            variable=self._rpv_var,
            values=["1", "2", "4", "All in one video"],
            width=250,
        ).pack(anchor="w", pady=(0, 15))

        self._error_label = customtkinter.CTkLabel(
            self, text="", font=customtkinter.CTkFont(size=12), text_color="red"
        )
        self._error_label.pack()

        # Navigation
        nav = customtkinter.CTkFrame(self, fg_color="transparent")
        nav.pack(side="bottom", fill="x", pady=(10, 0))
        customtkinter.CTkButton(
            nav, text="\u2190 Back", width=100, command=self.wizard.prev_step
        ).pack(side="left")
        customtkinter.CTkButton(
            nav, text="Next \u2192", width=100, command=self._on_next
        ).pack(side="right")

    def _on_prayer_change(self, value: str) -> None:
        defaults = {"Taraweeh": 10, "Qiyam": 2, "Tahajjud": 2, "Other": 2}
        self._rakat_var.set(str(defaults.get(value, 2)))

    def _on_next(self) -> None:
        try:
            rakat = int(self._rakat_var.get())
            if rakat < 1:
                raise ValueError
        except ValueError:
            self._error_label.configure(text="Please enter a valid rakat count (positive integer).")
            return

        self.wizard.data["prayer_type"] = self._prayer_var.get()
        self.wizard.data["rakat_count"] = rakat
        rpv = self._rpv_var.get()
        self.wizard.data["rakat_per_video"] = rpv if rpv == "All in one video" else int(rpv)
        self._error_label.configure(text="")
        self.wizard.next_step()


# ═══════════════════════════════════════════════════════════════════════════
# Step 3 — Surah Detection
# ═══════════════════════════════════════════════════════════════════════════
class _StepSurahDetection(customtkinter.CTkFrame):
    def __init__(self, master: Any, wizard: ProjectWizard) -> None:
        super().__init__(master, fg_color="transparent")
        self.wizard = wizard

        customtkinter.CTkLabel(
            self,
            text="Surah Detection",
            font=customtkinter.CTkFont(size=20, weight="bold"),
        ).pack(pady=(15, 15))

        # Radio buttons
        self._mode_var = customtkinter.StringVar(value="auto")
        customtkinter.CTkRadioButton(
            self,
            text="Auto-detect surahs (recommended)",
            variable=self._mode_var,
            value="auto",
            command=self._on_mode_change,
        ).pack(anchor="w", padx=20, pady=5)

        customtkinter.CTkRadioButton(
            self,
            text="Specify surahs manually",
            variable=self._mode_var,
            value="manual",
            command=self._on_mode_change,
        ).pack(anchor="w", padx=20, pady=5)

        self._auto_desc = customtkinter.CTkLabel(
            self,
            text="Uses Whisper AI to identify which surahs were recited in each rakat.",
            font=customtkinter.CTkFont(size=12),
            text_color="gray60",
        )
        self._auto_desc.pack(anchor="w", padx=40, pady=(5, 10))

        # Manual surah frame (hidden by default)
        self._manual_frame = customtkinter.CTkScrollableFrame(self, height=260)
        self._manual_rows: list[dict[str, Any]] = []

        # Navigation
        nav = customtkinter.CTkFrame(self, fg_color="transparent")
        nav.pack(side="bottom", fill="x", pady=(10, 0))
        customtkinter.CTkButton(
            nav, text="\u2190 Back", width=100, command=self.wizard.prev_step
        ).pack(side="left")
        customtkinter.CTkButton(
            nav, text="Next \u2192", width=100, command=self._on_next
        ).pack(side="right")

    def on_show(self) -> None:
        """Rebuild manual rows when step is shown (rakat count may have changed)."""
        self._rebuild_manual_rows()
        self._on_mode_change()

    def _on_mode_change(self) -> None:
        if self._mode_var.get() == "manual":
            self._auto_desc.pack_forget()
            self._manual_frame.pack(fill="both", expand=True, padx=20, pady=(5, 0))
        else:
            self._manual_frame.pack_forget()
            self._auto_desc.pack(anchor="w", padx=40, pady=(5, 10))

    def _rebuild_manual_rows(self) -> None:
        for child in self._manual_frame.winfo_children():
            child.destroy()
        self._manual_rows.clear()

        rakat_count = self.wizard.data.get("rakat_count", 10)
        surah_values = [f"{i} - {_SURAH_NAMES[i - 1]}" for i in range(1, 115)]

        for r in range(1, rakat_count + 1):
            row_frame = customtkinter.CTkFrame(self._manual_frame, fg_color="transparent")
            row_frame.pack(fill="x", pady=3)

            customtkinter.CTkLabel(
                row_frame,
                text=f"Rakat {r}:",
                font=customtkinter.CTkFont(size=13, weight="bold"),
                width=70,
            ).pack(side="left", padx=(0, 5))

            surah_var = customtkinter.StringVar(value=surah_values[0])
            customtkinter.CTkOptionMenu(
                row_frame,
                variable=surah_var,
                values=surah_values,
                width=200,
            ).pack(side="left", padx=(0, 8))

            customtkinter.CTkLabel(
                row_frame, text="Start:", font=customtkinter.CTkFont(size=12)
            ).pack(side="left", padx=(0, 2))

            start_var = customtkinter.StringVar(value="1")
            customtkinter.CTkEntry(
                row_frame, textvariable=start_var, width=50
            ).pack(side="left", padx=(0, 8))

            customtkinter.CTkLabel(
                row_frame, text="End:", font=customtkinter.CTkFont(size=12)
            ).pack(side="left", padx=(0, 2))

            end_var = customtkinter.StringVar(value="")
            customtkinter.CTkEntry(
                row_frame, textvariable=end_var, width=50
            ).pack(side="left")

            self._manual_rows.append({
                "rakat": r,
                "surah_var": surah_var,
                "start_var": start_var,
                "end_var": end_var,
            })

    def _on_next(self) -> None:
        mode = self._mode_var.get()
        self.wizard.data["surah_detection"] = mode

        if mode == "manual":
            surahs: dict[str, dict[str, Any]] = {}
            for row in self._manual_rows:
                surah_text = row["surah_var"].get()
                try:
                    surah_num = int(surah_text.split(" - ")[0])
                except (ValueError, IndexError):
                    surah_num = 1
                start_ayah = row["start_var"].get().strip()
                end_ayah = row["end_var"].get().strip()

                entry: dict[str, Any] = {"surah": surah_num}
                if start_ayah:
                    try:
                        entry["start_ayah"] = int(start_ayah)
                    except ValueError:
                        pass
                if end_ayah:
                    try:
                        entry["end_ayah"] = int(end_ayah)
                    except ValueError:
                        pass

                surahs[f"rakat_{row['rakat']}"] = entry
            self.wizard.data["surahs_recited"] = surahs
        else:
            self.wizard.data["surahs_recited"] = {}

        self.wizard.next_step()


# ═══════════════════════════════════════════════════════════════════════════
# Step 4 — Audio Effects
# ═══════════════════════════════════════════════════════════════════════════
class _StepAudioEffects(customtkinter.CTkFrame):
    def __init__(self, master: Any, wizard: ProjectWizard) -> None:
        super().__init__(master, fg_color="transparent")
        self.wizard = wizard

        customtkinter.CTkLabel(
            self,
            text="Audio Effects",
            font=customtkinter.CTkFont(size=20, weight="bold"),
        ).pack(pady=(15, 15))

        # Use defaults checkbox
        self._use_defaults_var = customtkinter.BooleanVar(value=True)
        customtkinter.CTkCheckBox(
            self,
            text="Use recommended defaults",
            variable=self._use_defaults_var,
            command=self._on_defaults_toggle,
        ).pack(anchor="w", padx=20, pady=(0, 15))

        # Custom settings frame
        self._custom_frame = customtkinter.CTkFrame(self, fg_color="transparent")

        # Reciter profile
        customtkinter.CTkLabel(
            self._custom_frame,
            text="Reciter Profile:",
            font=customtkinter.CTkFont(size=13),
            anchor="w",
        ).pack(anchor="w", padx=10, pady=(5, 3))

        self._profile_var = customtkinter.StringVar(value="Universal (default)")
        customtkinter.CTkOptionMenu(
            self._custom_frame,
            variable=self._profile_var,
            values=["Universal (default)"],
            width=250,
        ).pack(anchor="w", padx=10, pady=(0, 10))

        # Advanced section
        self._advanced_visible = False
        self._advanced_btn = customtkinter.CTkButton(
            self._custom_frame,
            text="\u25b6  Advanced",
            width=140,
            fg_color="gray30",
            hover_color="gray40",
            command=self._toggle_advanced,
        )
        self._advanced_btn.pack(anchor="w", padx=10, pady=(5, 5))

        self._advanced_frame = customtkinter.CTkFrame(self._custom_frame, fg_color="transparent")

        # Noise reduction slider
        noise_row = customtkinter.CTkFrame(self._advanced_frame, fg_color="transparent")
        noise_row.pack(fill="x", padx=10, pady=8)
        customtkinter.CTkLabel(
            noise_row, text="Noise Reduction:", font=customtkinter.CTkFont(size=13), width=160, anchor="w"
        ).pack(side="left")
        self._noise_val_label = customtkinter.CTkLabel(
            noise_row, text="80%", font=customtkinter.CTkFont(size=13), width=50
        )
        self._noise_val_label.pack(side="right")
        self._noise_slider = customtkinter.CTkSlider(
            noise_row, from_=0, to=100, number_of_steps=100,
            command=self._on_noise_change
        )
        self._noise_slider.set(80)
        self._noise_slider.pack(side="right", fill="x", expand=True, padx=(10, 10))

        # Reverb slider
        reverb_row = customtkinter.CTkFrame(self._advanced_frame, fg_color="transparent")
        reverb_row.pack(fill="x", padx=10, pady=8)
        customtkinter.CTkLabel(
            reverb_row, text="Reverb Amount:", font=customtkinter.CTkFont(size=13), width=160, anchor="w"
        ).pack(side="left")
        self._reverb_val_label = customtkinter.CTkLabel(
            reverb_row, text="15%", font=customtkinter.CTkFont(size=13), width=50
        )
        self._reverb_val_label.pack(side="right")
        self._reverb_slider = customtkinter.CTkSlider(
            reverb_row, from_=0, to=100, number_of_steps=100,
            command=self._on_reverb_change
        )
        self._reverb_slider.set(15)
        self._reverb_slider.pack(side="right", fill="x", expand=True, padx=(10, 10))

        # Loudness slider
        loud_row = customtkinter.CTkFrame(self._advanced_frame, fg_color="transparent")
        loud_row.pack(fill="x", padx=10, pady=8)
        customtkinter.CTkLabel(
            loud_row, text="Target Loudness:", font=customtkinter.CTkFont(size=13), width=160, anchor="w"
        ).pack(side="left")
        self._loud_val_label = customtkinter.CTkLabel(
            loud_row, text="-16 LUFS", font=customtkinter.CTkFont(size=13), width=80
        )
        self._loud_val_label.pack(side="right")
        self._loud_slider = customtkinter.CTkSlider(
            loud_row, from_=-24, to=-8, number_of_steps=16,
            command=self._on_loud_change
        )
        self._loud_slider.set(-16)
        self._loud_slider.pack(side="right", fill="x", expand=True, padx=(10, 10))

        # Navigation
        nav = customtkinter.CTkFrame(self, fg_color="transparent")
        nav.pack(side="bottom", fill="x", pady=(10, 0))
        customtkinter.CTkButton(
            nav, text="\u2190 Back", width=100, command=self.wizard.prev_step
        ).pack(side="left")
        customtkinter.CTkButton(
            nav, text="Next \u2192", width=100, command=self._on_next
        ).pack(side="right")

    def _on_defaults_toggle(self) -> None:
        if self._use_defaults_var.get():
            self._custom_frame.pack_forget()
        else:
            self._custom_frame.pack(fill="x", padx=20, after=self.winfo_children()[1])

    def _toggle_advanced(self) -> None:
        if self._advanced_visible:
            self._advanced_frame.pack_forget()
            self._advanced_btn.configure(text="\u25b6  Advanced")
            self._advanced_visible = False
        else:
            self._advanced_frame.pack(fill="x", pady=(5, 0))
            self._advanced_btn.configure(text="\u25bc  Advanced")
            self._advanced_visible = True

    def _on_noise_change(self, value: float) -> None:
        self._noise_val_label.configure(text=f"{int(value)}%")

    def _on_reverb_change(self, value: float) -> None:
        self._reverb_val_label.configure(text=f"{int(value)}%")

    def _on_loud_change(self, value: float) -> None:
        self._loud_val_label.configure(text=f"{int(value)} LUFS")

    def _on_next(self) -> None:
        if self._use_defaults_var.get():
            self.wizard.data["audio_effects"] = "default"
        else:
            self.wizard.data["audio_effects"] = "custom"
            self.wizard.data["reciter_profile"] = self._profile_var.get()
            self.wizard.data["noise_reduction"] = int(self._noise_slider.get())
            self.wizard.data["reverb_amount"] = int(self._reverb_slider.get())
            self.wizard.data["target_loudness"] = int(self._loud_slider.get())
        self.wizard.next_step()


# ═══════════════════════════════════════════════════════════════════════════
# Step 5 — Theme Selection
# ═══════════════════════════════════════════════════════════════════════════
class _StepTheme(customtkinter.CTkFrame):
    def __init__(self, master: Any, wizard: ProjectWizard) -> None:
        super().__init__(master, fg_color="transparent")
        self.wizard = wizard

        customtkinter.CTkLabel(
            self,
            text="Theme Selection",
            font=customtkinter.CTkFont(size=20, weight="bold"),
        ).pack(pady=(15, 10))

        # Theme grid (scrollable for safety)
        grid_scroll = customtkinter.CTkScrollableFrame(self, height=340)
        grid_scroll.pack(fill="both", expand=True, padx=10, pady=(0, 5))

        # Configure 2-column grid
        grid_scroll.columnconfigure(0, weight=1)
        grid_scroll.columnconfigure(1, weight=1)

        self._selected_theme = customtkinter.StringVar(
            value=self.wizard.data.get("theme", "midnight-navy")
        )
        self._theme_cards: list[customtkinter.CTkFrame] = []

        for i, (theme_id, theme_name, preview_color) in enumerate(_THEMES):
            row = i // 2
            col = i % 2

            card = customtkinter.CTkFrame(
                grid_scroll,
                corner_radius=10,
                border_width=2,
                border_color="gray40",
                cursor="hand2",
            )
            card.grid(row=row, column=col, padx=8, pady=8, sticky="nsew")

            # Color preview
            preview = customtkinter.CTkFrame(
                card,
                height=70,
                corner_radius=8,
                fg_color=preview_color,
            )
            preview.pack(fill="x", padx=8, pady=(8, 4))
            preview.pack_propagate(False)

            # For light themes, add a dark text sample
            text_col = "black" if preview_color in ("#f5f0e8", "#ffffff") else "white"
            customtkinter.CTkLabel(
                preview,
                text="\u0628\u0650\u0633\u0652\u0645\u0650",
                font=customtkinter.CTkFont(size=18),
                text_color=text_col,
            ).pack(expand=True)

            customtkinter.CTkLabel(
                card,
                text=theme_name,
                font=customtkinter.CTkFont(size=13, weight="bold"),
            ).pack(pady=(2, 8))

            # Click binding
            card.bind(
                "<Button-1>",
                lambda e, tid=theme_id: self._select_theme(tid),
            )
            # Also bind children
            for child in card.winfo_children():
                child.bind(
                    "<Button-1>",
                    lambda e, tid=theme_id: self._select_theme(tid),
                )
                for grandchild in child.winfo_children():
                    grandchild.bind(
                        "<Button-1>",
                        lambda e, tid=theme_id: self._select_theme(tid),
                    )

            self._theme_cards.append(card)

        self._update_selection()

        # Customize button
        customtkinter.CTkButton(
            self,
            text="Customize in Browser",
            width=180,
            fg_color="gray30",
            hover_color="gray40",
            command=self._open_theme_editor,
        ).pack(pady=(5, 5))

        # Navigation
        nav = customtkinter.CTkFrame(self, fg_color="transparent")
        nav.pack(side="bottom", fill="x", pady=(5, 0))
        customtkinter.CTkButton(
            nav, text="\u2190 Back", width=100, command=self.wizard.prev_step
        ).pack(side="left")
        customtkinter.CTkButton(
            nav, text="Next \u2192", width=100, command=self._on_next
        ).pack(side="right")

    def _select_theme(self, theme_id: str) -> None:
        self._selected_theme.set(theme_id)
        self._update_selection()

    def _update_selection(self) -> None:
        selected = self._selected_theme.get()
        for i, (theme_id, _, _) in enumerate(_THEMES):
            if i < len(self._theme_cards):
                if theme_id == selected:
                    self._theme_cards[i].configure(border_color="#1f6aa5", border_width=3)
                else:
                    self._theme_cards[i].configure(border_color="gray40", border_width=2)

    def _open_theme_editor(self) -> None:
        import json
        import sys
        import threading
        import webbrowser

        port = 5050
        settings_path = self.wizard.install_dir / "data" / "settings.json"
        if settings_path.exists():
            try:
                with open(settings_path, "r", encoding="utf-8") as fh:
                    port = int(json.load(fh).get("review_port", 5050))
            except Exception:
                pass

        # Add pipeline package to sys.path so we can import the server directly
        pipeline_dir = str(self.wizard.install_dir / "app" / "pipeline")
        if pipeline_dir not in sys.path:
            sys.path.insert(0, pipeline_dir)

        try:
            from qvp.ui.server import _create_app, _state, _find_free_port

            actual_port = _find_free_port(port)
            current_theme = self._selected_theme.get() or "midnight-navy"
            config = {"review": {"port": actual_port}, "visuals": {"theme": current_theme}}
            _state.reset("theme", config, None, None)
            app = _create_app()

            # Run Flask in a daemon thread so it doesn't block the UI
            def _run_server():
                app.run(host="127.0.0.1", port=actual_port, debug=False, use_reloader=False)

            threading.Thread(target=_run_server, daemon=True).start()

            # Open browser after a brief delay
            def _open_browser():
                import time
                time.sleep(1.5)
                webbrowser.open(f"http://127.0.0.1:{actual_port}")

            threading.Thread(target=_open_browser, daemon=True).start()

            # Watch for browser submit and auto-advance
            def _wait_for_submit():
                _state.submitted.wait()
                # Grab the customized theme data from the browser
                result = _state.result
                if isinstance(result, dict):
                    # Save custom theme name or full theme object
                    theme_name = result.get("_filename", result.get("name", current_theme))
                    self.after(0, self._apply_browser_theme, theme_name, result)
                else:
                    self.after(0, self._on_next)

            threading.Thread(target=_wait_for_submit, daemon=True).start()

        except Exception as exc:
            logger.error("Failed to start theme editor: %s", exc)

    def _apply_browser_theme(self, theme_name, theme_data):
        """Called when the user submits a theme from the browser editor."""
        # Update the wizard data with the customized theme
        self.wizard.data["theme"] = theme_name
        self.wizard.data["_custom_theme_data"] = theme_data
        self._selected_theme.set(theme_name)
        self._update_selection()
        # Auto-advance to the next step
        self.wizard.next_step()

    def _on_next(self) -> None:
        self.wizard.data["theme"] = self._selected_theme.get()
        self.wizard.next_step()


# ═══════════════════════════════════════════════════════════════════════════
# Step 6 — Output & Review
# ═══════════════════════════════════════════════════════════════════════════
class _StepOutput(customtkinter.CTkFrame):
    def __init__(self, master: Any, wizard: ProjectWizard) -> None:
        super().__init__(master, fg_color="transparent")
        self.wizard = wizard

        customtkinter.CTkLabel(
            self,
            text="Output & Review",
            font=customtkinter.CTkFont(size=20, weight="bold"),
        ).pack(pady=(10, 10))

        form = customtkinter.CTkFrame(self, fg_color="transparent")
        form.pack(fill="x", padx=10)

        # Project name
        customtkinter.CTkLabel(
            form, text="Project Name:", font=customtkinter.CTkFont(size=13), anchor="w"
        ).pack(anchor="w", pady=(0, 3))

        self._name_var = customtkinter.StringVar(value="")
        self._name_entry = customtkinter.CTkEntry(
            form, textvariable=self._name_var, width=400
        )
        self._name_entry.pack(anchor="w", pady=(0, 10))

        # Output folder
        customtkinter.CTkLabel(
            form, text="Output Folder:", font=customtkinter.CTkFont(size=13), anchor="w"
        ).pack(anchor="w", pady=(0, 3))

        dir_frame = customtkinter.CTkFrame(form, fg_color="transparent")
        dir_frame.pack(fill="x", pady=(0, 10))

        self._output_var = customtkinter.StringVar(value="")
        self._output_entry = customtkinter.CTkEntry(
            dir_frame, textvariable=self._output_var, width=350
        )
        self._output_entry.pack(side="left", padx=(0, 8))

        customtkinter.CTkButton(
            dir_frame, text="Change", width=80, command=self._browse_output
        ).pack(side="left")

        # Video quality
        customtkinter.CTkLabel(
            form, text="Video Quality:", font=customtkinter.CTkFont(size=13), anchor="w"
        ).pack(anchor="w", pady=(0, 3))

        self._quality_var = customtkinter.StringVar(value="Balanced (recommended)")
        self._quality_menu = customtkinter.CTkOptionMenu(
            form,
            variable=self._quality_var,
            values=["Fast (preview)", "Balanced (recommended)", "High Quality (slow)"],
            width=280,
            command=lambda _: self._update_summary(),
        )
        self._quality_menu.pack(anchor="w", pady=(0, 15))

        # Summary card
        self._summary_frame = customtkinter.CTkFrame(form, corner_radius=10)
        self._summary_frame.pack(fill="x", pady=(0, 10))

        customtkinter.CTkLabel(
            self._summary_frame,
            text="Summary",
            font=customtkinter.CTkFont(size=14, weight="bold"),
        ).pack(anchor="w", padx=12, pady=(10, 5))

        self._summary_label = customtkinter.CTkLabel(
            self._summary_frame,
            text="",
            font=customtkinter.CTkFont(size=12),
            text_color="gray70",
            justify="left",
            anchor="w",
        )
        self._summary_label.pack(anchor="w", padx=12, pady=(0, 10))

        # Navigation
        nav = customtkinter.CTkFrame(self, fg_color="transparent")
        nav.pack(side="bottom", fill="x", pady=(5, 0))
        customtkinter.CTkButton(
            nav, text="\u2190 Back", width=100, command=self.wizard.prev_step
        ).pack(side="left")
        customtkinter.CTkButton(
            nav,
            text="Start Processing",
            width=160,
            height=38,
            fg_color="#28a745",
            hover_color="#218838",
            font=customtkinter.CTkFont(size=14, weight="bold"),
            command=self._on_start,
        ).pack(side="right")

    def on_show(self) -> None:
        """Populate defaults and summary when step becomes visible."""
        # Auto-generate project name if empty
        if not self._name_var.get().strip():
            name = self.wizard._generate_project_name()
            self._name_var.set(name)

        # Set default output dir — prefer saved setting, fall back to project/output
        if not self._output_var.get().strip():
            settings_path = self.wizard.install_dir / "data" / "settings.json"
            saved_output = ""
            if settings_path.exists():
                try:
                    with open(settings_path, "r", encoding="utf-8") as fh:
                        saved_output = json.load(fh).get("output_dir", "")
                except Exception:
                    pass
            if saved_output:
                default_out = saved_output
            else:
                name = self._name_var.get().strip() or "project"
                default_out = str(
                    self.wizard.projects_dir / name / "output"
                )
            self._output_var.set(default_out)

        self._update_summary()

    def _browse_output(self) -> None:
        chosen = filedialog.askdirectory(
            title="Select Output Folder",
            parent=self.wizard,
        )
        if chosen:
            self._output_var.set(chosen)

    def _update_summary(self) -> None:
        d = self.wizard.data
        audio_name = os.path.basename(d.get("audio_path", "")) or "(none)"
        prayer = d.get("prayer_type", "Taraweeh")
        rakats = d.get("rakat_count", 10)
        detection = "Auto-detect" if d.get("surah_detection") == "auto" else "Manual"
        theme_id = d.get("theme", "midnight-navy")
        theme_display = theme_id
        for tid, tname, _ in _THEMES:
            if tid == theme_id:
                theme_display = tname
                break
        quality = self._quality_var.get()

        summary = (
            f"Audio:       {audio_name}\n"
            f"Prayer:     {prayer}, {rakats} rakats\n"
            f"Detection:  {detection}\n"
            f"Theme:       {theme_display}\n"
            f"Quality:     {quality}"
        )
        self._summary_label.configure(text=summary)

    def _on_start(self) -> None:
        self.wizard.data["project_name"] = self._name_var.get().strip()
        self.wizard.data["output_dir"] = self._output_var.get().strip()
        self.wizard.data["video_preset"] = self._quality_var.get()
        self.wizard.start_processing()


# ═══════════════════════════════════════════════════════════════════════════
# Utility
# ═══════════════════════════════════════════════════════════════════════════
def _show_error(parent: Any, message: str) -> None:
    """Display a simple error dialog."""
    dialog = customtkinter.CTkToplevel(parent)
    dialog.title("Error")
    dialog.geometry("420x180")
    dialog.resizable(False, False)
    dialog.transient(parent)
    dialog.grab_set()

    customtkinter.CTkLabel(
        dialog,
        text=message,
        font=customtkinter.CTkFont(size=13),
        wraplength=380,
        justify="left",
    ).pack(expand=True, padx=20, pady=15)

    customtkinter.CTkButton(
        dialog, text="OK", width=80, command=dialog.destroy
    ).pack(pady=(0, 15))
