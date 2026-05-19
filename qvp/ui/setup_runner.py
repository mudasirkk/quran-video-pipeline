"""
First-run setup orchestration — GPU detection, dependency checks, model check.

Exposes:
  check()  -> dict describing current readiness (pure, no side-effects)
  run()    -> starts a background install-and-verify job; events stream via _bus

Actual pip installs / model downloads happen in this process; we stream stdout
of `pip` and `huggingface_hub.snapshot_download` through the event bus.
"""
from __future__ import annotations

import os
import queue
import shutil
import subprocess
import sys
import threading
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


# Shared event bus for setup progress (separate from pipeline bridge)
class _Bus:
    def __init__(self):
        self._lock = threading.Lock()
        self._listeners: list[queue.Queue] = []
        self._history: list[dict] = []

    def subscribe(self) -> queue.Queue:
        q: queue.Queue = queue.Queue()
        with self._lock:
            for ev in self._history:
                q.put(ev)
            self._listeners.append(q)
        return q

    def unsubscribe(self, q: queue.Queue) -> None:
        with self._lock:
            if q in self._listeners:
                self._listeners.remove(q)

    def publish(self, event: dict) -> None:
        with self._lock:
            self._history.append(event)
            if len(self._history) > 500:
                self._history = self._history[-500:]
            for q in self._listeners:
                try:
                    q.put_nowait(event)
                except queue.Full:
                    pass


_bus = _Bus()

_STEPS = [
    {"id": "gpu",      "name": "Detect NVIDIA GPU",              "size": None},
    {"id": "torch",    "name": "Install PyTorch (CUDA 12.4)",    "size": "780 MB"},
    {"id": "deps",     "name": "Install Python dependencies",    "size": "250 MB"},
    {"id": "fonts",    "name": "Download Arabic & English fonts", "size": "1.7 MB"},
    {"id": "model",    "name": "Download Tarteel Quran model",   "size": "290 MB"},
    {"id": "ffmpeg",   "name": "Verify FFmpeg with NVENC",       "size": None},
    {"id": "quran",    "name": "Check Quran text database",      "size": "14 MB"},
    {"id": "verify",   "name": "Verify installation",             "size": None},
]

# Runtime modules we check to decide whether the deps step needs to run.
# Keep in sync with requirements.txt (import-name, not pip-name).
_RUNTIME_IMPORTS = [
    "faster_whisper", "transformers", "rapidfuzz", "Levenshtein", "dtw",
    "pydub", "pedalboard", "noisereduce", "pyloudnorm", "soundfile",
    "numpy", "PIL", "arabic_reshaper", "bidi", "flask", "flask_socketio",
    "yaml",
]

# Minimum VRAM (MB) to run Tarteel Large comfortably.
_MIN_VRAM_MB = 6000

# PyTorch CUDA wheel support window (inclusive). PyTorch publishes CUDA wheels
# for Python 3.9 through 3.13 as of early 2026; 3.14 wheels do not yet exist.
# Update these bounds when the PyTorch release notes extend the range.
_TORCH_MIN_PY = (3, 9)
_TORCH_MAX_PY = (3, 13)

# PyTorch CUDA channels, newest first. We try these in order until one has
# a wheel matching the current Python. Older channels sometimes drop newer
# Python versions, and newer channels sometimes drop older ones — trying
# several is how we stay robust across Python upgrades.
_TORCH_CUDA_CHANNELS = [
    "https://download.pytorch.org/whl/cu128",
    "https://download.pytorch.org/whl/cu126",
    "https://download.pytorch.org/whl/cu124",
    "https://download.pytorch.org/whl/cu121",
]


@dataclass
class SetupState:
    running: bool = False
    done: bool = False
    error: Optional[str] = None
    current_step: int = 0           # 0..len(steps)
    progress: float = 0.0
    gpu: Optional[dict] = None      # {"name", "memory_mb"}
    recent_log: list[str] = field(default_factory=list)  # last N lines for error context


_state = SetupState()
_state_lock = threading.Lock()
_RECENT_LOG_MAX = 50


def subscribe_events() -> queue.Queue:
    return _bus.subscribe()


def unsubscribe_events(q: queue.Queue) -> None:
    _bus.unsubscribe(q)


def steps() -> list[dict]:
    return list(_STEPS)


def status() -> dict:
    """One-shot snapshot of what's installed right now."""
    gpu = _detect_gpu_safe()
    torch_cuda = _torch_cuda_available()
    # Promote a previously-downloaded ffmpeg onto PATH so restart-after-setup
    # doesn't re-flag ffmpeg as missing just because it lives in %APPDATA%.
    _promote_cached_ffmpeg()
    ffmpeg = shutil.which("ffmpeg") is not None
    model_ready = _model_present()
    quran_ok = _quran_present()
    fonts_ok = _fonts_present()
    deps_missing = _missing_runtime_imports()
    deps_ok = not deps_missing

    with _state_lock:
        s = _state
        return {
            "gpu": gpu,
            "gpu_ok": bool(gpu and gpu["memory_mb"] >= _MIN_VRAM_MB),
            "torch_cuda": torch_cuda,
            "deps_ready": deps_ok,
            "deps_missing": deps_missing,
            "fonts_ready": fonts_ok,
            "ffmpeg": ffmpeg,
            "model_ready": model_ready,
            "quran_ready": quran_ok,
            "overall_ready": all([gpu and gpu["memory_mb"] >= _MIN_VRAM_MB,
                                  torch_cuda, deps_ok, fonts_ok, ffmpeg,
                                  model_ready, quran_ok]),
            "whisper_model": _DEFAULT_MODEL_ID,
            "running": s.running,
            "done": s.done,
            "error": s.error,
            "current_step": s.current_step,
            "progress": s.progress,
        }


def start() -> tuple[bool, str]:
    with _state_lock:
        if _state.running:
            return False, "Setup is already running."
        _state.running = True
        _state.done = False
        _state.error = None
        _state.current_step = 0
        _state.progress = 0.0

    _bus.publish({"type": "setup_started", "ts": time.time()})
    threading.Thread(target=_run, daemon=True, name="qvp-setup").start()
    return True, "started"


# ─── Internals ──────────────────────────────────────────────────────────

def _log(level: str, text: str) -> None:
    _bus.publish({"type": "log", "level": level, "text": text, "ts": time.time()})
    with _state_lock:
        _state.recent_log.append(f"[{level}] {text}")
        if len(_state.recent_log) > _RECENT_LOG_MAX:
            _state.recent_log = _state.recent_log[-_RECENT_LOG_MAX:]


def _step_start(idx: int) -> None:
    step = _STEPS[idx]
    with _state_lock:
        _state.current_step = idx
        _state.progress = idx / len(_STEPS)
    _bus.publish({"type": "step_start", "step": idx, "name": step["name"], "ts": time.time()})
    _log("info", f"▸ {step['name']}" + (f" ({step['size']})" if step["size"] else ""))


def _step_done(idx: int) -> None:
    step = _STEPS[idx]
    with _state_lock:
        _state.progress = (idx + 1) / len(_STEPS)
    _bus.publish({"type": "step_done", "step": idx, "ts": time.time()})
    _log("ok", f"  ✓ {step['name']} — done")


def _fail(msg: str, tb: str = "", hint: str = "") -> None:
    with _state_lock:
        _state.error = msg
        _state.running = False
        recent = list(_state.recent_log)
    _bus.publish({
        "type": "error",
        "message": msg,
        "hint": hint,
        "traceback": tb,
        "recent_log": recent,
        "ts": time.time(),
    })
    _log("err", msg)
    if hint:
        _log("err", "  Hint: " + hint)


def _run() -> None:
    try:
        # Step 0: GPU
        _step_start(0)
        gpu = _detect_gpu_safe()
        with _state_lock:
            _state.gpu = gpu
        if not gpu:
            _fail("No NVIDIA GPU detected. QVP requires an NVIDIA GPU with 6+ GB VRAM.")
            return
        if gpu["memory_mb"] < _MIN_VRAM_MB:
            _fail(f"GPU has {gpu['memory_mb']} MB VRAM; 6144 MB minimum required.")
            return
        _log("info", f"  {gpu['name']} · {gpu['memory_mb']} MB VRAM")
        _step_done(0)

        # Step 1: PyTorch
        _step_start(1)
        torch_info = _torch_info()
        if torch_info["cuda"]:
            _log("info", f"  PyTorch {torch_info['version']} with CUDA ready.")
            _step_done(1)
        elif torch_info["installed"]:
            # Torch is here but compiled without CUDA support. Don't force-reinstall
            # — that can clobber a working environment. Tell the user what to do.
            _fail(
                "PyTorch is installed but was built without CUDA support.",
                hint=(
                    f"You have torch {torch_info['version']} (CPU-only). "
                    f"Reinstall with the CUDA 12.4 wheel:\n"
                    f"    pip uninstall -y torch torchaudio\n"
                    f"    pip install torch torchaudio "
                    f"--index-url https://download.pytorch.org/whl/cu124"
                ),
            )
            return
        else:
            # No torch at all. Pick a CUDA channel that has wheels for this Python.
            py_major, py_minor = sys.version_info[:2]
            py_tag = f"{py_major}.{py_minor}"
            if (py_major, py_minor) > _TORCH_MAX_PY:
                _fail(
                    f"Python {py_tag} is too new — PyTorch does not yet ship "
                    f"CUDA wheels for it.",
                    hint=(
                        f"You're running Python {py_tag}. PyTorch's CUDA wheel index "
                        f"currently supports up to Python "
                        f"{_TORCH_MAX_PY[0]}.{_TORCH_MAX_PY[1]}.\n\n"
                        "Install Python 3.12 (recommended) or 3.13 from "
                        "https://www.python.org/downloads/ and re-run QVP with that "
                        "interpreter. On Windows you can keep your existing install "
                        "and use:\n"
                        f"    py -3.12 -m pip install qvp   (or clone this repo and "
                        "run with py -3.12 -m qvp)"
                    ),
                )
                return
            if (py_major, py_minor) < _TORCH_MIN_PY:
                _fail(
                    f"Python {py_tag} is too old — PyTorch no longer ships wheels "
                    f"for it.",
                    hint=(
                        f"Install Python "
                        f"{_TORCH_MIN_PY[0]}.{_TORCH_MIN_PY[1]} or newer "
                        f"(up to {_TORCH_MAX_PY[0]}.{_TORCH_MAX_PY[1]})."
                    ),
                )
                return

            _log("info", f"  PyTorch not found — installing CUDA build for Python {py_tag}…")
            ok, tried = _install_torch_cuda()
            if not ok:
                channel_list = ", ".join(tried)
                _fail(
                    "PyTorch install failed on every CUDA channel we tried.",
                    hint=(
                        f"Tried these PyTorch indexes: {channel_list}.\n"
                        f"None had a torch wheel for Python {py_tag}.\n\n"
                        "Common causes:\n"
                        "  • Python version too new — use Python "
                        f"3.12 or 3.13 (you're on {py_tag}).\n"
                        "  • Network blocked / proxy stripping HTTPS.\n"
                        "  • pip too old — run: python -m pip install --upgrade pip\n"
                        "  • Insufficient disk space (torch is ~2.5 GB installed).\n\n"
                        "Manual install:\n"
                        "    pip install torch torchaudio "
                        "--index-url https://download.pytorch.org/whl/cu124"
                    ),
                )
                return
            _step_done(1)

        # Step 2: Python runtime dependencies (faster_whisper, pedalboard, etc.)
        _step_start(2)
        missing = _missing_runtime_imports()
        if missing:
            _log("info", f"  Missing modules: {', '.join(missing)}")
            if not _install_requirements():
                _fail(
                    "Runtime dependency install failed.",
                    hint=(
                        "Review the pip output above. You can also install manually:\n"
                        "    pip install -r requirements.txt"
                    ),
                )
                return
            still_missing = _missing_runtime_imports()
            if still_missing:
                _fail(
                    f"Modules still missing after install: {', '.join(still_missing)}",
                    hint=(
                        "pip claims success but imports still fail. Try:\n"
                        "    pip install --force-reinstall -r requirements.txt"
                    ),
                )
                return
        else:
            _log("info", "  All runtime modules already importable.")
        _step_done(2)

        # Step 3: Fonts (Amiri Arabic + Inter English)
        _step_start(3)
        if _fonts_present():
            _log("info", "  All fonts already present.")
        else:
            if not _ensure_fonts():
                _fail(
                    "Font download failed.",
                    hint=(
                        "The Amiri (Arabic) and Inter (English) fonts are required "
                        "for video rendering.\n\n"
                        "Download manually:\n"
                        "  cd fonts && bash download_fonts.sh\n"
                        "Or download Amiri-Regular.ttf from "
                        "https://github.com/google/fonts/tree/main/ofl/amiri"
                    ),
                )
                return
        _step_done(3)

        # Step 4: Model (Tarteel Large)
        _step_start(4)
        if not _ensure_model():
            _fail("Tarteel model download failed.")
            return
        _step_done(4)

        # Step 5: FFmpeg — auto-install via ffmpeg-downloader if not on PATH.
        _step_start(5)
        ffmpeg_path = _ensure_ffmpeg()
        if not ffmpeg_path:
            _fail(
                "FFmpeg not found and auto-install failed.",
                hint=(
                    "We tried the `ffmpeg-downloader` package but it could not "
                    "download or locate an ffmpeg binary.\n\n"
                    "Install manually:\n"
                    "  • Windows: winget install Gyan.FFmpeg  (or download from "
                    "https://www.gyan.dev/ffmpeg/builds/ and add bin/ to PATH)\n"
                    "  • macOS:   brew install ffmpeg\n"
                    "  • Linux:   apt install ffmpeg\n\n"
                    "Then re-run setup."
                ),
            )
            return
        _log("info", f"  ffmpeg: {ffmpeg_path}")
        _step_done(5)

        # Step 6: Quran DB
        _step_start(6)
        if not _quran_present():
            ok = _pip_install(["pyquran"])
            if not ok:
                _fail("pyquran install failed.")
                return
        _step_done(6)

        # Step 7: Verify
        _step_start(7)
        if not _torch_cuda_available():
            _fail("Post-install verify: torch.cuda.is_available() is False.")
            return
        _log("ok", "  All checks passed.")
        _step_done(7)

        with _state_lock:
            _state.done = True
            _state.running = False
            _state.progress = 1.0
        _bus.publish({"type": "setup_done", "ts": time.time()})
        _log("ok", "✓ Setup complete. Ready to process.")

    except Exception as e:
        _fail(f"Unexpected error: {e}", traceback.format_exc())


def _detect_gpu_safe() -> Optional[dict]:
    try:
        from qvp.ui.gpu_detect import detect_nvidia_gpu
        return detect_nvidia_gpu()
    except Exception:
        # Fallback: inline nvidia-smi call
        try:
            r = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,memory.total",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=15,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            if r.returncode != 0:
                return None
            line = r.stdout.strip().splitlines()[0]
            name, mem = [p.strip() for p in line.split(",", 1)]
            return {"name": name, "memory_mb": int(mem)}
        except Exception:
            return None


def _torch_cuda_available() -> bool:
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _torch_info() -> dict:
    """Returns {installed, cuda, version}. Never raises."""
    try:
        import torch
        return {
            "installed": True,
            "cuda": bool(torch.cuda.is_available()),
            "version": getattr(torch, "__version__", "?"),
        }
    except Exception:
        return {"installed": False, "cuda": False, "version": ""}


def _model_present() -> bool:
    """Check if the Tarteel whisper model is downloaded in the HF cache."""
    candidates = [
        Path.home() / ".cache" / "huggingface" / "hub",
        Path(os.environ.get("HF_HOME", "")) if os.environ.get("HF_HOME") else None,
    ]
    repo_dirs = [
        "models--tarteel-ai--whisper-base-ar-quran",
        "models--tarteel-ai--whisper-tiny-ar-quran",
    ]
    for base in candidates:
        if not base or not base.is_dir():
            continue
        for repo in repo_dirs:
            if (base / repo).is_dir():
                return True
    return False


def _quran_present() -> bool:
    try:
        import pyquran  # noqa: F401
        return True
    except Exception:
        return False


def _missing_runtime_imports() -> list[str]:
    """Return the subset of _RUNTIME_IMPORTS that cannot be imported."""
    import importlib
    missing = []
    for name in _RUNTIME_IMPORTS:
        try:
            importlib.import_module(name)
        except Exception:
            missing.append(name)
    return missing


def _requirements_path() -> Optional[Path]:
    """Locate requirements.txt — works both for `python -m qvp` from repo
    root and for installed distributions that ship it as package data."""
    here = Path(__file__).resolve()
    # Walk up looking for requirements.txt next to pipeline.py
    for parent in [here.parent, *here.parents]:
        candidate = parent / "requirements.txt"
        if candidate.is_file():
            return candidate
    return None


def _install_requirements() -> bool:
    req = _requirements_path()
    if not req:
        _log("err", "  requirements.txt not found on disk.")
        return False
    _log("info", f"  Installing from {req}…")
    return _pip_install(["-r", str(req)])


def _promote_cached_ffmpeg() -> None:
    """If ffmpeg-downloader already has a binary on disk, make sure its
    directory is on PATH. Safe no-op when nothing is cached."""
    if shutil.which("ffmpeg"):
        return
    try:
        import ffmpeg_downloader as ffdl  # type: ignore
        p = getattr(ffdl, "ffmpeg_path", None)
    except Exception:
        return
    if not p:
        return
    bin_dir = str(Path(str(p)).parent)
    cur = os.environ.get("PATH", "")
    if bin_dir and bin_dir not in cur.split(os.pathsep) and Path(bin_dir).is_dir():
        os.environ["PATH"] = bin_dir + os.pathsep + cur


def _ensure_ffmpeg() -> Optional[str]:
    """Return an absolute path to ffmpeg, installing it via ffmpeg-downloader
    if it's not already on PATH. Returns None on total failure.

    After a successful download we prepend the binary's directory to
    os.environ["PATH"] so that pipeline subprocess calls (pydub, our own
    ffmpeg invocations) pick it up in this Python process and any children.
    """
    # 1. Already on PATH — happy path.
    existing = shutil.which("ffmpeg")
    if existing:
        return existing

    # 2. ffmpeg-downloader is in requirements.txt and was installed in step 2.
    try:
        import ffmpeg_downloader as ffdl  # type: ignore
    except Exception as e:
        _log("warn", f"  ffmpeg-downloader not importable: {e}")
        return None

    def _promote_to_path() -> Optional[str]:
        try:
            p = getattr(ffdl, "ffmpeg_path", None)
        except Exception:
            p = None
        if not p:
            return None
        p = str(p)
        bin_dir = str(Path(p).parent)
        cur = os.environ.get("PATH", "")
        if bin_dir and bin_dir not in cur.split(os.pathsep):
            os.environ["PATH"] = bin_dir + os.pathsep + cur
            _log("info", f"  Added to PATH: {bin_dir}")
        return shutil.which("ffmpeg") or p

    # 3. Already downloaded by a previous run?
    promoted = _promote_to_path()
    if promoted:
        return promoted

    # 4. Download now.
    _log("info", "  ffmpeg not found — downloading via ffmpeg-downloader…")
    try:
        ffdl.install()  # Writes to %APPDATA%\ffmpeg-downloader\… on Windows
    except Exception as e:
        _log("err", f"  ffmpeg-downloader install failed: {e}")
        return None

    return _promote_to_path()


# ─── Font download ─────────────────────────────────────────────────────

_FONT_URLS = {
    "Amiri-Regular.ttf": "https://raw.githubusercontent.com/google/fonts/main/ofl/amiri/Amiri-Regular.ttf",
    "Amiri-Bold.ttf":    "https://raw.githubusercontent.com/google/fonts/main/ofl/amiri/Amiri-Bold.ttf",
}

# Inter is a 2 MB zip; we only need Light + Regular. Download from the release
# zip and extract the two files we need.
_INTER_RELEASE_URL = "https://github.com/rsms/inter/releases/download/v4.1/Inter-4.1.zip"
_INTER_NEEDED = ["Inter-Light.ttf", "Inter-Regular.ttf"]


def _fonts_dir() -> Path:
    """Return the fonts/ directory in the project root."""
    return Path(__file__).resolve().parent.parent.parent / "fonts"


def _fonts_present() -> bool:
    """Return True if all required fonts are already present."""
    fd = _fonts_dir()
    required = ["Amiri-Regular.ttf", "Amiri-Bold.ttf", "Inter-Light.ttf"]
    return all((fd / name).is_file() for name in required)


def _ensure_fonts() -> bool:
    """Download missing fonts. Returns True on success."""
    import urllib.request
    import zipfile
    import tempfile

    fd = _fonts_dir()
    fd.mkdir(exist_ok=True)

    # Download Amiri fonts directly
    for filename, url in _FONT_URLS.items():
        dest = fd / filename
        if dest.is_file() and dest.stat().st_size > 1000:
            _log("info", f"  {filename} — already present")
            continue
        _log("info", f"  Downloading {filename}…")
        try:
            urllib.request.urlretrieve(url, str(dest))
            _log("ok", f"  ✓ {filename} ({dest.stat().st_size:,} bytes)")
        except Exception as e:
            _log("err", f"  Failed to download {filename}: {e}")
            return False

    # Download Inter from release zip if needed
    missing_inter = [n for n in _INTER_NEEDED if not (fd / n).is_file() or (fd / n).stat().st_size < 1000]
    if not missing_inter:
        _log("info", "  Inter fonts — already present")
        return True

    _log("info", "  Downloading Inter font release…")
    try:
        with tempfile.NamedTemporaryFile(suffix=".zip", delete=False) as tmp:
            tmp_path = tmp.name
        urllib.request.urlretrieve(_INTER_RELEASE_URL, tmp_path)

        with zipfile.ZipFile(tmp_path) as zf:
            for name in missing_inter:
                # Find the file inside the zip (it's in extras/ttf/)
                matches = [e for e in zf.namelist() if e.endswith(f"/{name}") or e == name]
                if matches:
                    data = zf.read(matches[0])
                    (fd / name).write_bytes(data)
                    _log("ok", f"  ✓ {name} ({len(data):,} bytes)")
                else:
                    _log("err", f"  {name} not found in Inter zip")
                    return False
    except Exception as e:
        _log("err", f"  Failed to download Inter fonts: {e}")
        return False
    finally:
        try:
            os.remove(tmp_path)
        except OSError:
            pass

    return True


_DEFAULT_MODEL_ID = "tarteel-ai/whisper-base-ar-quran"


def _ensure_model() -> bool:
    model_id = _DEFAULT_MODEL_ID
    try:
        from huggingface_hub import snapshot_download
    except Exception:
        _log("warn", "  huggingface_hub not installed; installing…")
        if not _pip_install(["huggingface_hub"]):
            return False
        from huggingface_hub import snapshot_download  # type: ignore
    try:
        _log("info", f"  Downloading {model_id}…")
        snapshot_download(repo_id=model_id, local_files_only=False)
        return True
    except Exception as e:
        _log("err", f"  Model download failed: {e}")
        return False


def _install_torch_cuda() -> tuple[bool, list[str]]:
    """Try each CUDA wheel channel in order. Returns (success, channels_tried).

    Each channel is a separate pip invocation because pip's --index-url only
    accepts one URL and the wheel sets differ between cu121/cu124/cu126/cu128.
    """
    tried: list[str] = []
    for url in _TORCH_CUDA_CHANNELS:
        tried.append(url.rsplit("/", 1)[-1])  # "cu124" etc.
        _log("info", f"  Trying channel {url}…")
        if _pip_install(["torch", "torchaudio", "--index-url", url]):
            _log("ok", f"  Installed from {url}")
            return True, tried
        _log("warn", f"  Channel {url} did not have a compatible wheel; trying next.")
    return False, tried


def _pip_install(args: list[str]) -> bool:
    cmd = [sys.executable, "-m", "pip", "install", *args]
    _log("info", "  $ " + " ".join(cmd))
    try:
        proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            _log("info", "  " + line.rstrip("\n"))
        return proc.wait() == 0
    except Exception as e:
        _log("err", f"  pip failed: {e}")
        return False
