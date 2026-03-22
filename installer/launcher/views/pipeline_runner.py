"""Pipeline execution monitor for Quran Video Pipeline.

Spawns ``pipeline.py`` as a subprocess and displays real-time progress
with stage tracking, elapsed/remaining time, and a scrollable log.
"""

from __future__ import annotations

import logging
import os
import re
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Optional

import customtkinter  # type: ignore[import-untyped]

logger = logging.getLogger("qvp.pipeline_runner")

# ---------------------------------------------------------------------------
# Stage definitions
# ---------------------------------------------------------------------------
_STAGES = [
    ("Stage 1:", "Stage 1: Silence Detection & Splitting", 0.00),
    ("Stage 1.5:", "Stage 1.5: Audio Effects Processing", 0.15),
    ("Stage 2:", "Stage 2: Classify Segments", 0.25),
    ("Stage 3:", "Stage 3: Ayah Detection & Word Alignment", 0.45),
    ("Stage 4:", "Stage 4: Generating Visual Frames", 0.65),
    ("Stage 5:", "Stage 5: Composing Final Videos", 0.85),
]

_RE_FOUND = re.compile(r"Found (\d+)")
_RE_PROGRESS = re.compile(r"(\d+)\s*/\s*(\d+)")


# ═══════════════════════════════════════════════════════════════════════════
# PipelineRunner
# ═══════════════════════════════════════════════════════════════════════════
class PipelineRunner(customtkinter.CTkToplevel):
    """Progress monitor window that runs the pipeline as a subprocess."""

    WIDTH = 780
    HEIGHT = 560

    def __init__(
        self,
        master: Any,
        install_dir: Path,
        config_path: Path,
        project_name: str = "",
        **kwargs: Any,
    ) -> None:
        super().__init__(master, **kwargs)

        self.install_dir = install_dir
        self.config_path = Path(config_path)
        self.project_dir = self.config_path.parent
        self.project_name = project_name or self.project_dir.name

        self._process: Optional[subprocess.Popen] = None
        self._reader_thread: Optional[threading.Thread] = None
        self._cancel_event = threading.Event()
        self._start_time: float = 0.0
        self._current_stage_index: int = -1

        # --- window chrome ---
        self.title(f"Processing: {self.project_name}")
        self.geometry(f"{self.WIDTH}x{self.HEIGHT}")
        self.resizable(True, True)
        self.minsize(640, 420)
        self._centre_window()
        self.transient(master)
        self.grab_set()
        self.protocol("WM_DELETE_WINDOW", self._on_close)

        self._build_ui()
        self._start_pipeline()

    # ------------------------------------------------------------------
    # Layout
    # ------------------------------------------------------------------
    def _centre_window(self) -> None:
        self.update_idletasks()
        x = (self.winfo_screenwidth() - self.WIDTH) // 2
        y = (self.winfo_screenheight() - self.HEIGHT) // 2
        self.geometry(f"+{x}+{y}")

    def _get_output_dir(self) -> Path:
        """Read the actual output directory from the project's config.yaml.

        Falls back to ``project_dir / "output"`` if the config cannot be read.
        """
        try:
            import yaml

            with open(self.config_path, "r", encoding="utf-8") as fh:
                cfg = yaml.safe_load(fh) or {}
            raw = cfg.get("output", {}).get("directory", "output")
            out = Path(raw)
            if not out.is_absolute():
                out = self.project_dir / out
            return out
        except Exception:
            return self.project_dir / "output"

    def _build_ui(self) -> None:
        container = customtkinter.CTkFrame(self, fg_color="transparent")
        container.pack(fill="both", expand=True, padx=20, pady=15)

        # --- Overall progress ---
        customtkinter.CTkLabel(
            container,
            text="Overall Progress",
            font=customtkinter.CTkFont(size=13, weight="bold"),
            anchor="w",
        ).pack(fill="x")

        overall_row = customtkinter.CTkFrame(container, fg_color="transparent")
        overall_row.pack(fill="x", pady=(2, 8))

        self._overall_bar = customtkinter.CTkProgressBar(overall_row, width=600)
        self._overall_bar.pack(side="left", fill="x", expand=True)
        self._overall_bar.set(0)

        self._overall_pct = customtkinter.CTkLabel(
            overall_row,
            text="0%",
            font=customtkinter.CTkFont(size=12),
            width=50,
        )
        self._overall_pct.pack(side="right", padx=(8, 0))

        # --- Stage progress ---
        self._stage_label = customtkinter.CTkLabel(
            container,
            text="Starting pipeline...",
            font=customtkinter.CTkFont(size=13),
            text_color="gray70",
            anchor="w",
        )
        self._stage_label.pack(fill="x")

        self._stage_bar = customtkinter.CTkProgressBar(container, width=600)
        self._stage_bar.pack(fill="x", pady=(2, 8))
        self._stage_bar.set(0)

        # --- Timer ---
        self._timer_label = customtkinter.CTkLabel(
            container,
            text="Elapsed: 0m 0s",
            font=customtkinter.CTkFont(size=12),
            text_color="gray60",
            anchor="w",
        )
        self._timer_label.pack(fill="x", pady=(0, 8))

        # --- Review waiting indicator ---
        self._review_label = customtkinter.CTkLabel(
            container,
            text="",
            font=customtkinter.CTkFont(size=13, weight="bold"),
            text_color="#f39c12",
            anchor="w",
        )
        self._review_label.pack(fill="x")

        # --- Log area ---
        customtkinter.CTkLabel(
            container,
            text="Log",
            font=customtkinter.CTkFont(size=12, weight="bold"),
            anchor="w",
        ).pack(fill="x", pady=(4, 2))

        self._log_box = customtkinter.CTkTextbox(
            container,
            font=customtkinter.CTkFont(family="Consolas", size=11),
            height=200,
        )
        self._log_box.pack(fill="both", expand=True, pady=(0, 8))
        self._log_box.configure(state="disabled")

        # --- Buttons ---
        btn_frame = customtkinter.CTkFrame(container, fg_color="transparent")
        btn_frame.pack(fill="x")

        self._cancel_btn = customtkinter.CTkButton(
            btn_frame,
            text="Cancel",
            width=120,
            fg_color="#c0392b",
            hover_color="#a93226",
            command=self._on_cancel,
        )
        self._cancel_btn.pack(side="left")

        self._open_btn = customtkinter.CTkButton(
            btn_frame,
            text="Open Output",
            width=140,
            state="disabled",
            command=self._on_open_output,
        )
        self._open_btn.pack(side="right")

    # ------------------------------------------------------------------
    # Pipeline subprocess
    # ------------------------------------------------------------------
    def _start_pipeline(self) -> None:
        python_exe = str(self.install_dir / "python" / "python.exe")
        pipeline_py = str(self.install_dir / "app" / "pipeline" / "pipeline.py")

        env = os.environ.copy()
        env["PYTHONUTF8"] = "1"
        env["PYTHONUNBUFFERED"] = "1"
        env["QVP_QURAN_DATA_DIR"] = str(self.install_dir / "data" / "quran")
        env["QVP_FONTS_DIR"] = str(self.install_dir / "app" / "fonts")
        env["HF_HOME"] = str(self.install_dir / "data" / "models")

        # Add ffmpeg to PATH
        ffmpeg_dir = str(self.install_dir / "data" / "ffmpeg")
        env["PATH"] = ffmpeg_dir + os.pathsep + env.get("PATH", "")

        cmd = [python_exe, pipeline_py, "--config", str(self.config_path)]

        logger.info("Starting pipeline: %s", " ".join(cmd))
        self._log(f"Starting pipeline for: {self.project_name}")
        self._log(f"Config: {self.config_path}\n")

        self._start_time = time.time()

        try:
            self._process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                cwd=str(self.project_dir),
                env=env,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except OSError as exc:
            self._log(f"ERROR: Failed to start pipeline: {exc}")
            self._show_error()
            return

        # Start timer after process is created so the poll() check works
        self._update_timer()

        self._reader_thread = threading.Thread(
            target=self._read_output, daemon=True
        )
        self._reader_thread.start()

    def _read_output(self) -> None:
        """Read pipeline stdout line-by-line in a background thread."""
        assert self._process is not None
        assert self._process.stdout is not None

        try:
            for line in self._process.stdout:
                if self._cancel_event.is_set():
                    break
                line = line.rstrip("\n\r")
                if line:
                    self._parse_line(line)
                    self._log(line)
        except Exception as exc:
            logger.error("Error reading pipeline output: %s", exc)
            self._log(f"Error reading output: {exc}")

        # Wait for process to finish
        return_code = self._process.wait()

        if self._cancel_event.is_set():
            self.after(0, self._show_cancelled)
        elif return_code == 0:
            self.after(0, self._show_complete)
        else:
            self._log(f"\nPipeline exited with code {return_code}")
            self.after(0, self._show_error)

    def _parse_line(self, line: str) -> None:
        """Parse a pipeline output line and update progress accordingly."""

        # Check for stage markers
        for i, (marker, label, progress) in enumerate(_STAGES):
            if marker in line:
                self._current_stage_index = i
                self.after(0, self._update_stage, label, progress)
                # Clear review label when a new stage starts
                self.after(0, self._review_label.configure, {"text": ""})
                return

        # Pipeline complete
        if "Pipeline Complete" in line:
            self.after(0, self._update_stage, "Complete!", 1.0)
            return

        # Review checkpoint
        if "Opening browser" in line or "Checkpoint" in line.lower():
            self.after(
                0,
                self._review_label.configure,
                {"text": "Waiting for review in browser..."},
            )
            return

        if "Review submitted" in line or "Continuing" in line:
            self.after(0, self._review_label.configure, {"text": ""})
            return

        # Try to parse progress numbers (e.g. "1247/2340 frames")
        m = _RE_PROGRESS.search(line)
        if m and self._current_stage_index >= 0:
            current = int(m.group(1))
            total = int(m.group(2))
            if total > 0:
                stage_pct = current / total
                self.after(0, self._stage_bar.set, min(stage_pct, 1.0))
            return

        # "Found N segments" etc
        m = _RE_FOUND.search(line)
        if m:
            self.after(0, self._stage_bar.set, 1.0)

    # ------------------------------------------------------------------
    # UI updates (must run on main thread)
    # ------------------------------------------------------------------
    def _update_stage(self, label: str, overall_progress: float) -> None:
        self._stage_label.configure(text=label)
        self._stage_bar.set(0)
        self._overall_bar.set(overall_progress)
        self._overall_pct.configure(text=f"{int(overall_progress * 100)}%")

    def _log(self, text: str) -> None:
        self.after(0, self._append_log, text)

    def _append_log(self, text: str) -> None:
        self._log_box.configure(state="normal")
        self._log_box.insert("end", text + "\n")
        self._log_box.see("end")
        self._log_box.configure(state="disabled")

    def _update_timer(self) -> None:
        """Update elapsed time display every second."""
        if self._cancel_event.is_set():
            return
        if self._process is None:
            return

        elapsed = time.time() - self._start_time
        mins = int(elapsed // 60)
        secs = int(elapsed % 60)

        # Rough remaining estimate based on overall progress
        progress = self._overall_bar.get() if hasattr(self._overall_bar, "get") else 0
        if progress > 0.05 and progress < 1.0:
            est_total = elapsed / progress
            remaining = est_total - elapsed
            rem_mins = int(remaining // 60)
            rem_secs = int(remaining % 60)
            time_text = f"Elapsed: {mins}m {secs}s  |  Remaining: ~{rem_mins}m {rem_secs}s"
        else:
            time_text = f"Elapsed: {mins}m {secs}s"

        self._timer_label.configure(text=time_text)

        # Schedule next update if process is still running
        if self._process.poll() is None:
            self.after(1000, self._update_timer)

    def _show_complete(self) -> None:
        self._overall_bar.set(1.0)
        self._overall_pct.configure(text="100%")
        self._stage_label.configure(text="Pipeline Complete!", text_color="green")
        self._stage_bar.set(1.0)
        self._review_label.configure(text="")
        self._cancel_btn.pack_forget()
        self._open_btn.configure(state="normal")

        elapsed = time.time() - self._start_time
        mins = int(elapsed // 60)
        secs = int(elapsed % 60)
        self._timer_label.configure(text=f"Completed in {mins}m {secs}s")

        self._log("\nPipeline completed successfully!")

    def _show_error(self) -> None:
        self._stage_label.configure(text="Pipeline failed", text_color="red")
        self._review_label.configure(text="")
        self._cancel_btn.configure(text="Close", command=self.destroy)

        # Check if output dir has any files anyway
        output_dir = self._get_output_dir()
        if output_dir.exists() and any(output_dir.glob("*.mp4")):
            self._open_btn.configure(state="normal")

    def _show_cancelled(self) -> None:
        self._stage_label.configure(text="Cancelled", text_color="orange")
        self._review_label.configure(text="")
        self._cancel_btn.configure(text="Close", command=self.destroy)
        self._log("\nPipeline was cancelled.")

    # ------------------------------------------------------------------
    # Actions
    # ------------------------------------------------------------------
    def _on_cancel(self) -> None:
        if self._process and self._process.poll() is None:
            confirm = _ask_cancel(self)
            if not confirm:
                return
            self._cancel_event.set()
            self._process.terminate()
            try:
                self._process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._process.kill()
        else:
            self.destroy()

    def _on_open_output(self) -> None:
        output_dir = self._get_output_dir()
        if output_dir.exists():
            os.startfile(str(output_dir))  # type: ignore[attr-defined]
        else:
            from tkinter import messagebox

            messagebox.showwarning(
                "Output Not Found",
                f"Output directory does not exist:\n{output_dir}",
                parent=self,
            )

    def _on_close(self) -> None:
        if self._process and self._process.poll() is None:
            if not _ask_cancel(self):
                return
            self._cancel_event.set()
            self._process.terminate()
            try:
                self._process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._process.kill()
        self.destroy()


# ═══════════════════════════════════════════════════════════════════════════
# Utility
# ═══════════════════════════════════════════════════════════════════════════
def _ask_cancel(parent: Any) -> bool:
    """Show an 'Are you sure?' dialog. Returns True if user confirms."""
    from tkinter import messagebox
    return messagebox.askyesno(
        "Cancel Pipeline?",
        "Are you sure you want to cancel the pipeline?",
        parent=parent,
    )
