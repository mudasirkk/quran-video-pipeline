"""Main launcher window for Quran Video Pipeline.

Displayed after first-run setup is complete.  Shows recent projects, allows
creating new projects, and provides access to settings.
"""

from __future__ import annotations

import logging
import os
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any

import customtkinter  # type: ignore[import-untyped]

try:
    import yaml  # type: ignore[import-untyped]
except ImportError:  # pragma: no cover — yaml may not be available during early dev
    yaml = None  # type: ignore[assignment]

logger = logging.getLogger("qvp.main_window")


# ═══════════════════════════════════════════════════════════════════════════
# MainWindow
# ═══════════════════════════════════════════════════════════════════════════
class MainWindow(customtkinter.CTk):
    """Primary launcher window shown after setup is complete."""

    WIDTH = 900
    HEIGHT = 650

    def __init__(self, install_dir: Path, **kwargs: Any) -> None:
        super().__init__(**kwargs)

        self.install_dir = install_dir
        self.projects_dir = install_dir / "projects"
        self.projects_dir.mkdir(parents=True, exist_ok=True)

        # --- window chrome ---------------------------------------------------
        self.title("Quran Video Pipeline")
        self.geometry(f"{self.WIDTH}x{self.HEIGHT}")
        self.resizable(False, False)
        self._centre_window()

        self._build_ui()
        self._refresh_projects()

    # ------------------------------------------------------------------
    # Layout helpers
    # ------------------------------------------------------------------
    def _centre_window(self) -> None:
        self.update_idletasks()
        x = (self.winfo_screenwidth() - self.WIDTH) // 2
        y = (self.winfo_screenheight() - self.HEIGHT) // 2
        self.geometry(f"+{x}+{y}")

    def _build_ui(self) -> None:
        # --- Title bar area ---
        header = customtkinter.CTkFrame(self, fg_color="transparent")
        header.pack(fill="x", padx=30, pady=(20, 10))

        customtkinter.CTkLabel(
            header,
            text="Quran Video Pipeline",
            font=customtkinter.CTkFont(size=26, weight="bold"),
        ).pack(side="left")

        # --- Recent projects label ---
        customtkinter.CTkLabel(
            self,
            text="Recent Projects",
            font=customtkinter.CTkFont(size=16, weight="bold"),
            anchor="w",
        ).pack(fill="x", padx=30, pady=(10, 5))

        # --- Scrollable project list ---
        self._project_scroll = customtkinter.CTkScrollableFrame(
            self, height=340, corner_radius=8
        )
        self._project_scroll.pack(fill="both", expand=True, padx=30, pady=(0, 10))

        # --- New project button ---
        new_btn_frame = customtkinter.CTkFrame(self, fg_color="transparent")
        new_btn_frame.pack(fill="x", padx=30, pady=(0, 10))

        customtkinter.CTkButton(
            new_btn_frame,
            text="+   New Video Project",
            width=300,
            height=42,
            font=customtkinter.CTkFont(size=14, weight="bold"),
            command=self._on_new_project,
        ).pack()

        # --- Bottom bar: Settings / About ---
        bottom = customtkinter.CTkFrame(self, fg_color="transparent")
        bottom.pack(fill="x", padx=30, pady=(0, 20))

        customtkinter.CTkButton(
            bottom, text="Settings", width=120, command=self._on_settings
        ).pack(side="left", padx=(0, 10))

        customtkinter.CTkButton(
            bottom, text="About", width=100, command=self._on_about
        ).pack(side="left")

    # ------------------------------------------------------------------
    # Project list
    # ------------------------------------------------------------------
    def _refresh_projects(self) -> None:
        """Scan projects directory and build project cards."""
        # Clear existing children
        for child in self._project_scroll.winfo_children():
            child.destroy()

        projects = self._load_projects()

        if not projects:
            customtkinter.CTkLabel(
                self._project_scroll,
                text="No projects yet. Click 'New Video Project' to get started.",
                font=customtkinter.CTkFont(size=13),
                text_color="gray60",
            ).pack(pady=40)
            return

        for proj in projects:
            self._add_project_card(proj)

    def _load_projects(self) -> list[dict[str, Any]]:
        """Return a list of project metadata dicts sorted by modification date."""
        results: list[dict[str, Any]] = []

        if not self.projects_dir.exists():
            return results

        for folder in self.projects_dir.iterdir():
            if not folder.is_dir():
                continue
            config_path = folder / "config.yaml"
            if not config_path.exists():
                continue

            info: dict[str, Any] = {
                "path": folder,
                "name": folder.name,
                "date": datetime.fromtimestamp(folder.stat().st_mtime),
                "video_count": 0,
                "status": "Configured",
                "config_path": config_path,
            }

            # Try to read config.yaml for richer info
            cfg: dict[str, Any] = {}
            if yaml is not None:
                try:
                    with open(config_path, "r", encoding="utf-8") as fh:
                        cfg = yaml.safe_load(fh) or {}
                    info["name"] = cfg.get("project_name", folder.name)
                except Exception:
                    pass

            # Check output folder for completion
            raw_out = cfg.get("output", {}).get("directory", "output")
            output_dir = Path(raw_out) if Path(raw_out).is_absolute() else folder / raw_out
            if output_dir.exists():
                videos = list(output_dir.glob("*.mp4"))
                info["video_count"] = len(videos)
                info["status"] = "Complete" if videos else "In Progress"

            results.append(info)

        results.sort(key=lambda p: p["date"], reverse=True)
        return results

    def _add_project_card(self, proj: dict[str, Any]) -> None:
        card = customtkinter.CTkFrame(self._project_scroll, corner_radius=8)
        card.pack(fill="x", padx=5, pady=4)

        # Left side: info
        info_frame = customtkinter.CTkFrame(card, fg_color="transparent")
        info_frame.pack(side="left", fill="both", expand=True, padx=12, pady=10)

        date_str = proj["date"].strftime("%Y-%m-%d %H:%M")
        customtkinter.CTkLabel(
            info_frame,
            text=f"{proj['name']}  \u2014  {date_str}",
            font=customtkinter.CTkFont(size=14, weight="bold"),
            anchor="w",
        ).pack(anchor="w")

        status_color = {
            "Complete": "green",
            "In Progress": "orange",
            "Configured": "gray60",
        }.get(proj["status"], "gray60")

        customtkinter.CTkLabel(
            info_frame,
            text=f"{proj['video_count']} video(s)  |  {proj['status']}",
            font=customtkinter.CTkFont(size=12),
            text_color=status_color,
            anchor="w",
        ).pack(anchor="w")

        # Right side: buttons
        btn_frame = customtkinter.CTkFrame(card, fg_color="transparent")
        btn_frame.pack(side="right", padx=12, pady=10)

        if proj["status"] == "Complete" and proj["video_count"] > 0:
            customtkinter.CTkButton(
                btn_frame,
                text="Open",
                width=80,
                command=lambda p=proj: self._open_project_output(p),
            ).pack(side="left", padx=(0, 6))

        customtkinter.CTkButton(
            btn_frame,
            text="Re-run",
            width=80,
            command=lambda p=proj: self._rerun_project(p),
        ).pack(side="left")

    # ------------------------------------------------------------------
    # Actions
    # ------------------------------------------------------------------
    @staticmethod
    def _get_project_output_dir(project_path: Path, config_path: Path) -> Path:
        """Read the output directory from a project's config.yaml."""
        if yaml is not None:
            try:
                with open(config_path, "r", encoding="utf-8") as fh:
                    cfg = yaml.safe_load(fh) or {}
                raw = cfg.get("output", {}).get("directory", "output")
                out = Path(raw)
                if not out.is_absolute():
                    out = project_path / out
                return out
            except Exception:
                pass
        return project_path / "output"

    def _open_project_output(self, proj: dict[str, Any]) -> None:
        output_dir = self._get_project_output_dir(proj["path"], proj["config_path"])
        if output_dir.exists():
            os.startfile(str(output_dir))  # type: ignore[attr-defined]  # Windows only
        else:
            from tkinter import messagebox

            messagebox.showwarning(
                "Output Not Found",
                f"Output directory does not exist:\n{output_dir}",
                parent=self,
            )

    def _rerun_project(self, proj: dict[str, Any]) -> None:
        try:
            from views.pipeline_runner import PipelineRunner  # type: ignore[import-not-found]

            PipelineRunner(
                master=self,
                install_dir=self.install_dir,
                config_path=proj["config_path"],
            )
        except ImportError:
            logger.error("PipelineRunner view not available", exc_info=True)

    def _on_new_project(self) -> None:
        try:
            from views.project_wizard import ProjectWizard  # type: ignore[import-not-found]

            def _on_project_created() -> None:
                self._refresh_projects()

            ProjectWizard(
                master=self,
                install_dir=self.install_dir,
                on_complete=_on_project_created,
            )
        except ImportError:
            logger.error("ProjectWizard view not available", exc_info=True)

    def _on_settings(self) -> None:
        try:
            from views.settings import SettingsWindow  # type: ignore[import-not-found]

            dialog = SettingsWindow(master=self, install_dir=self.install_dir)
            self.wait_window(dialog)
            self._rebuild_ui()
        except ImportError:
            logger.error("Settings view not available", exc_info=True)

    def _rebuild_ui(self) -> None:
        """Destroy all child widgets and rebuild the UI.

        Called after settings change so that the new color theme is
        applied to every widget.
        """
        for child in self.winfo_children():
            child.destroy()
        self._build_ui()
        self._refresh_projects()

    def _on_about(self) -> None:
        dialog = customtkinter.CTkToplevel(self)
        dialog.title("About — Quran Video Pipeline")
        dialog.geometry("420x280")
        dialog.resizable(False, False)
        dialog.transient(self)
        dialog.grab_set()

        # Centre on parent
        dialog.update_idletasks()
        x = self.winfo_x() + (self.WIDTH - 420) // 2
        y = self.winfo_y() + (self.HEIGHT - 280) // 2
        dialog.geometry(f"+{x}+{y}")

        customtkinter.CTkLabel(
            dialog,
            text="Quran Video Pipeline",
            font=customtkinter.CTkFont(size=22, weight="bold"),
        ).pack(pady=(30, 5))

        customtkinter.CTkLabel(
            dialog,
            text="Version 1.1.0",
            font=customtkinter.CTkFont(size=13),
            text_color="gray60",
        ).pack()

        customtkinter.CTkLabel(
            dialog,
            text=(
                "Transform Quran recitations into beautifully\n"
                "typeset, word-highlighted videos with\n"
                "precise timing powered by AI."
            ),
            font=customtkinter.CTkFont(size=13),
            justify="center",
        ).pack(pady=15)

        customtkinter.CTkButton(
            dialog, text="Close", width=100, command=dialog.destroy
        ).pack(pady=(5, 20))
