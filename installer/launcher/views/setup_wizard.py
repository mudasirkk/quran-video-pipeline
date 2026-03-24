"""First-run setup wizard for Quran Video Pipeline.

A 4-screen wizard that guides users through GPU detection, dependency
installation, model downloads, and initial configuration.  Triggered when
``data/.setup_complete`` does not exist.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import threading
import zipfile
from pathlib import Path
from typing import Any, Callable, Optional

import customtkinter  # type: ignore[import-untyped]

from utils.download import download_ffmpeg, download_file, download_quran_data
from utils.gpu_detect import detect_nvidia_gpu, get_torch_install_args
from utils.pip_runner import PipRunner

logger = logging.getLogger("qvp.setup_wizard")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
_DEFAULT_WHISPER_MODEL = "tarteel-ai/whisper-base-ar-quran"
_QURAN_API_BASE = "https://api.alquran.cloud/v1"


# ===================================================================
# SetupWizard -- top-level CTk window
# ===================================================================
class SetupWizard(customtkinter.CTk):
    """Four-screen first-run setup wizard."""

    WIDTH = 750
    HEIGHT = 520

    def __init__(self, install_dir: Path, **kwargs: Any) -> None:
        super().__init__(**kwargs)

        self.install_dir = install_dir
        self.python_exe = install_dir / "python" / "python.exe"
        self.data_dir = install_dir / "data"
        self.data_dir.mkdir(parents=True, exist_ok=True)

        # --- window chrome ---
        self.title("Quran Video Pipeline \u2014 Setup")
        self.geometry(f"{self.WIDTH}x{self.HEIGHT}")
        self.resizable(False, False)
        self._centre_window()
        self.protocol("WM_DELETE_WINDOW", self._on_close)

        # --- state ---
        self.gpu_info: Optional[dict] = None
        self.use_gpu = customtkinter.BooleanVar(value=False)
        self._cancel_event = threading.Event()
        self._install_thread: Optional[threading.Thread] = None
        self._total_bytes_downloaded: int = 0

        # --- screens ---
        self._screens: list[customtkinter.CTkFrame] = []
        self._current_screen = 0

        self._screen_welcome = _WelcomeScreen(self, wizard=self)
        self._screen_gpu = _GPUScreen(self, wizard=self)
        self._screen_install = _InstallScreen(self, wizard=self)
        self._screen_complete = _CompleteScreen(self, wizard=self)

        self._screens = [
            self._screen_welcome,
            self._screen_gpu,
            self._screen_install,
            self._screen_complete,
        ]

        self._show_screen(0)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _centre_window(self) -> None:
        self.update_idletasks()
        x = (self.winfo_screenwidth() - self.WIDTH) // 2
        y = (self.winfo_screenheight() - self.HEIGHT) // 2
        self.geometry(f"+{x}+{y}")

    def _show_screen(self, index: int) -> None:
        for s in self._screens:
            s.pack_forget()
        self._current_screen = index
        screen = self._screens[index]
        screen.pack(fill="both", expand=True, padx=20, pady=20)
        if hasattr(screen, "on_show"):
            screen.on_show()

    def next_screen(self) -> None:
        if self._current_screen < len(self._screens) - 1:
            self._show_screen(self._current_screen + 1)

    def prev_screen(self) -> None:
        if self._current_screen > 0:
            self._show_screen(self._current_screen - 1)

    def _on_close(self) -> None:
        if self._install_thread and self._install_thread.is_alive():
            if not _ask_cancel(self):
                return
            self._cancel_event.set()
        self.destroy()

    def finish(self) -> None:
        """Write sentinel and transition to main window."""
        marker = self.data_dir / ".setup_complete"
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text("1", encoding="utf-8")
        logger.info("Setup complete \u2014 sentinel written to %s", marker)

        # Save initial settings based on wizard choices
        settings = {
            "whisper_model": _DEFAULT_WHISPER_MODEL,
            "theme": "blue",
            "device": "gpu" if self.use_gpu.get() else "cpu",
            "output_dir": "",
            "review_port": 5050,
        }
        settings_path = self.data_dir / "settings.json"
        settings_path.parent.mkdir(parents=True, exist_ok=True)
        with open(settings_path, "w", encoding="utf-8") as fh:
            json.dump(settings, fh, indent=2, ensure_ascii=False)

        self.destroy()

        # Apply the saved theme before creating the main window
        theme = settings.get("theme", "blue")
        try:
            customtkinter.set_default_color_theme(theme)
        except Exception:
            pass

        # Launch main window in the same process
        from views.main_window import MainWindow

        app = MainWindow(install_dir=self.install_dir)
        app.mainloop()


# ===================================================================
# Screen 1 -- Welcome
# ===================================================================
class _WelcomeScreen(customtkinter.CTkFrame):
    def __init__(self, master: Any, wizard: SetupWizard) -> None:
        super().__init__(master)
        self.wizard = wizard

        customtkinter.CTkLabel(
            self,
            text="Quran Video Pipeline",
            font=customtkinter.CTkFont(size=32, weight="bold"),
        ).pack(pady=(40, 10))

        customtkinter.CTkLabel(
            self,
            text=(
                "Transform Taraweeh recordings into beautiful videos\n"
                "with word-by-word Quran text highlighting"
            ),
            font=customtkinter.CTkFont(size=14),
            justify="center",
        ).pack(pady=(0, 20))

        customtkinter.CTkLabel(
            self,
            text=(
                "This setup will download approximately 400 MB \u2013 1.5 GB\n"
                "of AI models and tools."
            ),
            font=customtkinter.CTkFont(size=13),
            text_color="gray70",
            justify="center",
        ).pack(pady=(0, 10))

        # Storage check
        self._storage_label = customtkinter.CTkLabel(
            self,
            text="",
            font=customtkinter.CTkFont(size=12),
            text_color="gray60",
        )
        self._storage_label.pack(pady=(0, 20))
        self._check_storage()

        customtkinter.CTkButton(
            self, text="Next \u2192", width=140, command=self.wizard.next_screen
        ).pack(side="bottom", pady=(0, 10))

    def _check_storage(self) -> None:
        try:
            usage = shutil.disk_usage(self.wizard.install_dir)
            free_gb = usage.free / (1024**3)
            colour = "green" if free_gb > 3 else ("orange" if free_gb > 1.5 else "red")
            self._storage_label.configure(
                text=f"Available disk space: {free_gb:.1f} GB",
                text_color=colour,
            )
        except OSError:
            self._storage_label.configure(text="Could not determine free disk space.")


# ===================================================================
# Screen 2 -- GPU Detection
# ===================================================================
class _GPUScreen(customtkinter.CTkFrame):
    def __init__(self, master: Any, wizard: SetupWizard) -> None:
        super().__init__(master)
        self.wizard = wizard
        self._detection_done = False

        customtkinter.CTkLabel(
            self,
            text="GPU Detection",
            font=customtkinter.CTkFont(size=24, weight="bold"),
        ).pack(pady=(20, 10))

        self._detect_label = customtkinter.CTkLabel(
            self,
            text="Detecting GPU\u2026",
            font=customtkinter.CTkFont(size=14),
        )
        self._detect_label.pack(pady=(0, 5))

        # Spinner progress bar (indeterminate-style)
        self._spinner = customtkinter.CTkProgressBar(
            self, width=300, mode="indeterminate"
        )
        self._spinner.pack(pady=(0, 15))
        self._spinner.start()

        # Radio buttons
        self._radio_frame = customtkinter.CTkFrame(self, fg_color="transparent")
        self._radio_frame.pack(pady=(0, 10))

        self._gpu_radio = customtkinter.CTkRadioButton(
            self._radio_frame,
            text="GPU acceleration (faster, recommended)",
            variable=self.wizard.use_gpu,
            value=True,
            command=self._update_size,
            state="disabled",
        )
        self._gpu_radio.pack(anchor="w", padx=20, pady=5)

        self._cpu_radio = customtkinter.CTkRadioButton(
            self._radio_frame,
            text="CPU only (slower, works on any computer)",
            variable=self.wizard.use_gpu,
            value=False,
            command=self._update_size,
        )
        self._cpu_radio.pack(anchor="w", padx=20, pady=5)

        self._size_label = customtkinter.CTkLabel(
            self,
            text="",
            font=customtkinter.CTkFont(size=13),
            text_color="gray70",
        )
        self._size_label.pack(pady=(10, 20))

        # Navigation
        btn_frame = customtkinter.CTkFrame(self, fg_color="transparent")
        btn_frame.pack(side="bottom", fill="x", pady=(0, 10))
        customtkinter.CTkButton(
            btn_frame, text="\u2190 Back", width=120, command=self.wizard.prev_screen
        ).pack(side="left")
        self._next_btn = customtkinter.CTkButton(
            btn_frame, text="Next \u2192", width=120, command=self.wizard.next_screen,
            state="disabled",
        )
        self._next_btn.pack(side="right")

    def on_show(self) -> None:
        if not self._detection_done:
            self._detect_label.configure(text="Detecting GPU\u2026 please wait.")
            self._spinner.pack(pady=(0, 15))
            self._spinner.start()
            threading.Thread(target=self._run_detection, daemon=True).start()

    def _run_detection(self) -> None:
        try:
            info = detect_nvidia_gpu()
        except Exception as exc:
            logger.warning("GPU detection failed: %s", exc)
            info = None
        self.wizard.gpu_info = info
        self.after(0, lambda: self._apply_detection(info))

    def _apply_detection(self, info: Optional[dict]) -> None:
        self._detection_done = True
        self._spinner.stop()
        self._spinner.pack_forget()

        if info is not None:
            memory_mb = info.get("memory_mb", 0)
            vram_gb = memory_mb / 1024 if memory_mb else 0
            if vram_gb >= 1:
                vram_text = f" ({vram_gb:.0f} GB)"
            elif memory_mb:
                vram_text = f" ({memory_mb} MB)"
            else:
                vram_text = ""
            self._detect_label.configure(
                text=f"{info['name']} detected{vram_text}",
                text_color="green",
            )
            self._gpu_radio.configure(state="normal")
            if memory_mb >= 4096:
                self.wizard.use_gpu.set(True)
            else:
                self.wizard.use_gpu.set(False)
        else:
            self._detect_label.configure(
                text="No NVIDIA GPU detected",
                text_color="orange",
            )
            self._gpu_radio.configure(state="disabled")
            self.wizard.use_gpu.set(False)

        self._next_btn.configure(state="normal")
        self._update_size()

    def _update_size(self) -> None:
        if self.wizard.use_gpu.get():
            self._size_label.configure(
                text="GPU: ~450 MB download (PyTorch + CUDA)"
            )
        else:
            self._size_label.configure(
                text="CPU: ~180 MB download (PyTorch CPU)"
            )


# ===================================================================
# Screen 3 -- Download & Install
# ===================================================================

_STEP_LABELS = [
    "Installing pip\u2026",
    "Installing PyTorch\u2026",
    "Installing dependencies\u2026",
    "Downloading FFmpeg\u2026",
    "Downloading Whisper model\u2026",
    "Downloading Quran data\u2026",
]


class _InstallScreen(customtkinter.CTkFrame):
    def __init__(self, master: Any, wizard: SetupWizard) -> None:
        super().__init__(master)
        self.wizard = wizard
        self._started = False

        customtkinter.CTkLabel(
            self,
            text="Installing",
            font=customtkinter.CTkFont(size=24, weight="bold"),
        ).pack(pady=(10, 5))

        # Overall progress
        self._overall_label = customtkinter.CTkLabel(
            self, text="Step 0 / 6", font=customtkinter.CTkFont(size=12)
        )
        self._overall_label.pack(pady=(5, 2))

        self._overall_bar = customtkinter.CTkProgressBar(self, width=600)
        self._overall_bar.pack(pady=(0, 8))
        self._overall_bar.set(0)

        # Current step label and progress
        self._step_name_label = customtkinter.CTkLabel(
            self,
            text="Preparing\u2026",
            font=customtkinter.CTkFont(size=13),
            text_color="gray70",
        )
        self._step_name_label.pack(pady=(0, 2))

        self._step_bar = customtkinter.CTkProgressBar(self, width=600)
        self._step_bar.pack(pady=(0, 8))
        self._step_bar.set(0)

        # Scrollable log
        self._log_box = customtkinter.CTkTextbox(
            self, width=600, height=200, font=customtkinter.CTkFont(size=11)
        )
        self._log_box.pack(pady=(8, 5), padx=20)
        self._log_box.configure(state="disabled")

        # Buttons frame
        self._btn_frame = customtkinter.CTkFrame(self, fg_color="transparent")
        self._btn_frame.pack(pady=(5, 5))

        self._cancel_btn = customtkinter.CTkButton(
            self._btn_frame,
            text="Cancel",
            width=120,
            fg_color="#c0392b",
            hover_color="#a93226",
            command=self._on_cancel,
        )
        self._cancel_btn.pack(side="left", padx=5)

        # Retry button (hidden by default)
        self._retry_btn = customtkinter.CTkButton(
            self._btn_frame,
            text="Retry",
            width=120,
            command=self._on_retry,
        )
        # Not packed initially -- shown on error

    # ------------------------------------------------------------------
    def on_show(self) -> None:
        if not self._started:
            self._started = True
            self._start_install()

    def _start_install(self) -> None:
        self._cancel_btn.configure(state="normal")
        self._retry_btn.pack_forget()
        self.wizard._cancel_event.clear()
        t = threading.Thread(target=self._run_install, daemon=True)
        self.wizard._install_thread = t
        t.start()

    def _on_cancel(self) -> None:
        if _ask_cancel(self.wizard):
            self.wizard._cancel_event.set()

    def _on_retry(self) -> None:
        self._retry_btn.pack_forget()
        self._started = False
        self._reset_ui()
        self.on_show()

    def _reset_ui(self) -> None:
        self._overall_bar.set(0)
        self._step_bar.set(0)
        self._overall_label.configure(text="Step 0 / 6")
        self._step_name_label.configure(text="Preparing\u2026", text_color="gray70")
        self._log_box.configure(state="normal")
        self._log_box.delete("1.0", "end")
        self._log_box.configure(state="disabled")

    # ------------------------------------------------------------------
    # Thread-safe UI helpers
    # ------------------------------------------------------------------
    def _log(self, text: str) -> None:
        self.after(0, self._append_log, text)

    def _append_log(self, text: str) -> None:
        self._log_box.configure(state="normal")
        self._log_box.insert("end", text + "\n")
        self._log_box.see("end")
        self._log_box.configure(state="disabled")

    def _set_step(self, index: int) -> None:
        """Mark step *index* as in-progress (0-based)."""
        self.after(0, self._update_step_ui, index)

    def _update_step_ui(self, index: int) -> None:
        self._overall_label.configure(text=f"Step {index + 1} / 6")
        self._overall_bar.set(index / len(_STEP_LABELS))
        self._step_bar.set(0)
        self._step_name_label.configure(
            text=_STEP_LABELS[index], text_color="white"
        )

    def _mark_step_done(self, index: int) -> None:
        def _do() -> None:
            self._step_name_label.configure(
                text=f"\u2713  {_STEP_LABELS[index]}", text_color="green"
            )
            self._step_bar.set(1.0)

        self.after(0, _do)

    def _mark_step_failed(self, index: int) -> None:
        def _do() -> None:
            self._step_name_label.configure(
                text=f"\u2717  {_STEP_LABELS[index]}", text_color="red"
            )

        self.after(0, _do)

    def _set_step_progress(self, value: float) -> None:
        self.after(0, self._step_bar.set, min(max(value, 0.0), 1.0))

    def _show_error_ui(self, message: str) -> None:
        """Show error state with retry + cancel buttons."""
        def _do() -> None:
            self._cancel_btn.configure(state="normal")
            self._retry_btn.pack(side="left", padx=5)

        self.after(0, _do)
        self._log(f"\n--- ERROR ---\n{message}")

    # ------------------------------------------------------------------
    # Installation logic (runs in background thread)
    # ------------------------------------------------------------------
    def _run_install(self) -> None:
        python = str(self.wizard.python_exe)
        install_dir = self.wizard.install_dir
        cancelled = self.wizard._cancel_event

        steps: list[Callable[[], bool]] = [
            lambda: self._step_pip(python),
            lambda: self._step_pytorch(python),
            lambda: self._step_requirements(python, install_dir),
            lambda: self._step_ffmpeg(install_dir),
            lambda: self._step_whisper(python, install_dir),
            lambda: self._step_quran_data(install_dir),
        ]

        for i, step_fn in enumerate(steps):
            if cancelled.is_set():
                self._log("--- Installation cancelled ---")
                return
            self._set_step(i)
            try:
                ok = step_fn()
                if not ok:
                    self._mark_step_failed(i)
                    self._show_error_ui(
                        f"Step {i + 1} ({_STEP_LABELS[i]}) failed.\n"
                        "Click Retry to try again or Cancel to exit."
                    )
                    return
                self._mark_step_done(i)
            except Exception as exc:
                logger.error("Step %d failed: %s", i + 1, exc, exc_info=True)
                self._mark_step_failed(i)
                self._show_error_ui(f"Error in step {i + 1}: {exc}")
                return

        # All done
        self.after(0, self._overall_bar.set, 1.0)
        self.after(0, self._step_bar.set, 1.0)
        self._log("All steps completed successfully!")
        self.after(0, lambda: self._cancel_btn.configure(state="disabled"))
        self.after(500, self.wizard.next_screen)

    # -- Step 1: pip ---
    def _step_pip(self, python: str) -> bool:
        self._log("Installing pip...")
        get_pip = Path(python).parent / "get-pip.py"
        if not get_pip.exists():
            self._log("ERROR: get-pip.py not found. Embedded Python requires get-pip.py to install pip.")
            return False

        try:
            result = subprocess.run(
                [python, str(get_pip)],
                capture_output=True,
                text=True,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except OSError as exc:
            self._log(f"Failed to run get-pip: {exc}")
            return False

        if result.stdout:
            for line in result.stdout.strip().splitlines()[-5:]:
                self._log(line)
        if result.returncode != 0:
            self._log(result.stderr[-500:] if result.stderr else "pip install failed")
            return False
        self._set_step_progress(1.0)
        return True

    # -- Step 2: PyTorch ---
    def _step_pytorch(self, python: str) -> bool:
        use_gpu = self.wizard.use_gpu.get()
        torch_args = get_torch_install_args(use_gpu)
        mode_label = "GPU/CUDA" if use_gpu else "CPU"
        self._log(f"Installing PyTorch ({mode_label})...")

        runner = PipRunner(python)

        def _pip_progress(progress: float) -> None:
            self._set_step_progress(progress)

        def _pip_log(line: str) -> None:
            self._log(f"  {line}")

        ok = runner.install_packages(
            args=torch_args,
            progress_callback=_pip_progress,
            log_callback=_pip_log,
        )
        if not ok:
            self._log("PyTorch installation failed.")
            return False
        self._set_step_progress(1.0)
        return True

    # -- Step 3: requirements_runtime.txt ---
    def _step_requirements(self, python: str, install_dir: Path) -> bool:
        # Try multiple possible locations for the requirements file
        candidates = [
            install_dir / "app" / "requirements_runtime.txt",
            install_dir / "app" / "installer" / "requirements_runtime.txt",
            install_dir / "installer" / "requirements_runtime.txt",
        ]
        req_file: Optional[Path] = None
        for candidate in candidates:
            if candidate.exists():
                req_file = candidate
                break

        if req_file is None:
            self._log("ERROR: requirements_runtime.txt not found in any expected location.")
            return False

        self._log(f"Installing dependencies from {req_file.name}...")

        runner = PipRunner(python)

        def _pip_progress(progress: float) -> None:
            self._set_step_progress(progress)

        def _pip_log(line: str) -> None:
            self._log(f"  {line}")

        ok = runner.install_requirements(
            req_file=str(req_file),
            progress_callback=_pip_progress,
            log_callback=_pip_log,
        )
        if not ok:
            self._log("Dependency install failed.")
            return False
        self._set_step_progress(1.0)
        return True

    # -- Step 4: FFmpeg ---
    def _step_ffmpeg(self, install_dir: Path) -> bool:
        ffmpeg_dir = install_dir / "data" / "ffmpeg"
        ffmpeg_exe = ffmpeg_dir / "ffmpeg.exe"
        if ffmpeg_exe.exists():
            self._log("FFmpeg already present \u2014 skipping download.")
            self._set_step_progress(1.0)
            return True

        self._log("Downloading FFmpeg...")

        def _progress(downloaded: int, total: int, speed: float) -> None:
            if total > 0:
                self._set_step_progress(downloaded / total)

        try:
            download_ffmpeg(
                dest_dir=str(ffmpeg_dir),
                progress_callback=_progress,
                cancel_event=self.wizard._cancel_event,
            )
        except Exception as exc:
            self._log(f"FFmpeg download/extraction failed: {exc}")
            return False

        self._set_step_progress(1.0)
        self._log("FFmpeg installed successfully.")
        return True

    # -- Step 5: Whisper model ---
    def _step_whisper(self, python: str, install_dir: Path) -> bool:
        self._log("Downloading Whisper model (this may take a while)...")
        models_dir = install_dir / "data" / "models"
        models_dir.mkdir(parents=True, exist_ok=True)

        # Convert HuggingFace model to CTranslate2 format that faster_whisper can load
        ct2_dir = models_dir / "ct2" / _DEFAULT_WHISPER_MODEL.replace("/", "--")

        env = os.environ.copy()
        env["HF_HOME"] = str(models_dir)
        env["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

        # Script that downloads, converts to CT2, and verifies the model
        script = (
            "import os, sys, shutil\n"
            "from pathlib import Path\n"
            f"model_id = '{_DEFAULT_WHISPER_MODEL}'\n"
            f"ct2_dir = Path(r'{ct2_dir}')\n"
            "\n"
            "if (ct2_dir / 'model.bin').exists():\n"
            "    print('Model already converted, verifying...')\n"
            "else:\n"
            "    print('Downloading and converting model to CTranslate2 format...')\n"
            "    import ctranslate2\n"
            "    converter = ctranslate2.converters.TransformersConverter(model_id)\n"
            "    converter.convert(str(ct2_dir), quantization='int8', force=True)\n"
            "    print('Conversion complete.')\n"
            "    # Copy tokenizer files from HF cache to CT2 dir\n"
            "    from huggingface_hub import hf_hub_download\n"
            "    for fname in ['tokenizer.json', 'preprocessor_config.json', 'vocabulary.json', 'vocabulary.txt']:\n"
            "        try:\n"
            "            src = hf_hub_download(model_id, fname)\n"
            "            shutil.copy2(src, ct2_dir / fname)\n"
            "            print(f'  Copied {fname}')\n"
            "        except Exception:\n"
            "            pass\n"
            "\n"
            "from faster_whisper import WhisperModel\n"
            "m = WhisperModel(str(ct2_dir))\n"
            "print('Whisper model downloaded and verified successfully.')\n"
        )

        try:
            proc = subprocess.Popen(
                [python, "-c", script],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                env=env,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except OSError as exc:
            self._log(f"Failed to start Whisper download: {exc}")
            return False

        try:
            assert proc.stdout is not None
            for line in proc.stdout:
                stripped = line.rstrip()
                if stripped:
                    self._log(f"  {stripped}")
            proc.wait(timeout=600)
        except subprocess.TimeoutExpired:
            proc.kill()
            self._log("Whisper model download timed out (10 min limit).")
            return False

        if proc.returncode != 0:
            self._log("Whisper download failed.")
            return False

        self._set_step_progress(1.0)
        self._log("Whisper model ready.")
        return True

    # -- Step 6: Quran data ---
    def _step_quran_data(self, install_dir: Path) -> bool:
        self._log("Downloading Quran data from Al Quran Cloud API...")
        quran_dir = install_dir / "data" / "quran"
        quran_dir.mkdir(parents=True, exist_ok=True)

        uthmani_file = quran_dir / "quran-uthmani.json"
        sahih_file = quran_dir / "en-sahih.json"
        if uthmani_file.exists() and sahih_file.exists():
            self._log("Quran data already present \u2014 skipping.")
            self._set_step_progress(1.0)
            return True

        def _progress(downloaded: int, total: int, speed: float) -> None:
            if total > 0:
                self._set_step_progress(downloaded / total)

        try:
            download_quran_data(
                dest_dir=str(quran_dir),
                progress_callback=_progress,
                cancel_event=self.wizard._cancel_event,
            )
        except Exception as exc:
            self._log(f"Quran data download failed: {exc}")
            return False

        self._set_step_progress(1.0)
        self._log("Quran data downloaded successfully.")
        return True


# ===================================================================
# Screen 4 -- Complete
# ===================================================================
class _CompleteScreen(customtkinter.CTkFrame):
    def __init__(self, master: Any, wizard: SetupWizard) -> None:
        super().__init__(master)
        self.wizard = wizard

        customtkinter.CTkLabel(
            self,
            text="\u2713",
            font=customtkinter.CTkFont(size=72, weight="bold"),
            text_color="green",
        ).pack(pady=(50, 5))

        customtkinter.CTkLabel(
            self,
            text="Setup Complete!",
            font=customtkinter.CTkFont(size=28, weight="bold"),
        ).pack(pady=(0, 5))

        customtkinter.CTkLabel(
            self,
            text="Everything is ready.",
            font=customtkinter.CTkFont(size=14),
            text_color="gray70",
        ).pack(pady=(0, 15))

        self._summary = customtkinter.CTkLabel(
            self,
            text="",
            font=customtkinter.CTkFont(size=13),
            text_color="gray70",
            justify="center",
        )
        self._summary.pack(pady=(0, 30))

        customtkinter.CTkButton(
            self,
            text="Get Started \u2192",
            width=180,
            height=40,
            font=customtkinter.CTkFont(size=14, weight="bold"),
            command=self.wizard.finish,
        ).pack()

    def on_show(self) -> None:
        gpu_text = "GPU (CUDA)" if self.wizard.use_gpu.get() else "CPU"
        self._summary.configure(
            text=(
                f"Compute mode: {gpu_text}\n"
                "Runtime dependencies installed\n"
                "FFmpeg downloaded\n"
                "Whisper speech model downloaded\n"
                "Quran text data downloaded"
            )
        )


# ===================================================================
# Utility
# ===================================================================
def _ask_cancel(parent: Any) -> bool:
    """Show an 'Are you sure?' dialog. Returns True if user confirms."""
    dialog = customtkinter.CTkInputDialog(
        text="Type 'yes' to cancel the installation:",
        title="Cancel Setup?",
    )
    return (dialog.get_input() or "").strip().lower() == "yes"
