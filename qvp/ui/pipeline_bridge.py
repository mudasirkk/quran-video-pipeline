"""
Pipeline bridge — runs the Quran video pipeline in a background thread and
exposes its state (current stage, progress, log, checkpoint, errors) to the
Flask webapp so the React UI can stream live updates.

One pipeline per server process; concurrent start attempts are rejected.

Architecture:
    webapp.py  ──POST /api/pipeline/start──►  pipeline_bridge.start(config)
                                                    │
                                                    ▼
                                        background thread runs pipeline.run_pipeline()
                                        with stdout tee-captured into log queue
                                        and stage markers parsed from banner lines.
                                                    │
                    checkpoint hit  ────►  pipeline_bridge.run_checkpoint()
                                        stores payload, signals UI via SSE,
                                        blocks on threading.Event until submit.
                                                    │
                    webapp POST /api/checkpoint/submit ──► sets the Event,
                                        returns edited data to the pipeline.
"""
from __future__ import annotations

import io
import json
import queue
import re
import sys
import threading
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional


# Stage banner regex: matches "Stage N: Name" or "Stage 1.5: Name".
_STAGE_RE = re.compile(r"Stage\s+(\d+(?:\.\d+)?)\s*:\s*(.+?)\s*$")

# Map pipeline stage ids (as printed) to the 6 UI stage indices (0-based).
# Handles both v1 (segment-first) and v2 (transcript-first) banners.
#
# v2 UI stages: [0] Audio Effects  [1] Transcription  [2] Structure
#               [3] Matching       [4] Frame Render    [5] Compose
_PIPELINE_STAGE_TO_UI = {
    # v1 banners
    "1":   0,  # Silence Detection
    "1.5": 1,  # Audio Effects
    "2":   2,  # Classify (Tarteel)
    "3":   3,  # Ayah + Word Alignment
    # v2 banners — use distinct IDs to avoid collision with v1
    "1.1": 0,  # Audio Effects (v2)
    "2.1": 1,  # Full Transcription
    "2.5": 2,  # Structure Detection
    "3.0": 3,  # Per-Rakat Matching
    # Shared
    "4":   4,  # Frame Rendering
    "5":   5,  # Video Composition
}
UI_STAGE_COUNT = 6


@dataclass
class Checkpoint:
    type: str                        # 'segments' | 'ayahs' | 'theme'
    config: dict
    data: Any
    extra: Any = None
    result: Any = None
    submitted: threading.Event = field(default_factory=threading.Event)


@dataclass
class PipelineState:
    running: bool = False
    current_stage: int = -1          # -1 idle, 0..5 active, 99 done, -2 error
    progress: float = 0.0            # 0..1 within current stage (best-effort)
    output_files: list[str] = field(default_factory=list)
    error: Optional[dict] = None     # {stage, message, traceback}
    started_at: Optional[float] = None
    ended_at: Optional[float] = None
    checkpoint: Optional[Checkpoint] = None


class _EventBus:
    """Fan-out pub/sub for SSE listeners.  Each listener gets its own Queue.

    History replay: only *passive* events (log lines) are replayed on reconnect.
    Transition events (started / stage_start / checkpoint_pending / done / error)
    trigger navigation in the UI — replaying them causes stale re-routing, e.g.
    bouncing the user back into a review screen after a checkpoint was already
    resolved. Current state lives on /api/pipeline/status and /api/checkpoint/data
    — the SSE stream only needs to carry NEW events forward.
    """

    # Events we keep in history for replay. Everything else is fire-and-forget.
    _REPLAYABLE_TYPES = frozenset({"log"})

    def __init__(self):
        self._lock = threading.Lock()
        self._listeners: list[queue.Queue] = []
        self._history: list[dict] = []
        self._history_max = 500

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
            if event.get("type") in self._REPLAYABLE_TYPES:
                self._history.append(event)
                if len(self._history) > self._history_max:
                    self._history = self._history[-self._history_max :]
            for q in self._listeners:
                try:
                    q.put_nowait(event)
                except queue.Full:
                    pass

    def clear_history(self) -> None:
        with self._lock:
            self._history.clear()


_state = PipelineState()
_state_lock = threading.Lock()
_bus = _EventBus()
_thread: Optional[threading.Thread] = None
_last_config: dict = {}


# ─── Public API (called by webapp.py) ──────────────────────────────────

def get_config() -> dict:
    return _last_config

def get_state() -> dict:
    with _state_lock:
        cp = _state.checkpoint
        return {
            "running": _state.running,
            "current_stage": _state.current_stage,
            "progress": _state.progress,
            "output_files": list(_state.output_files),
            "error": _state.error,
            "started_at": _state.started_at,
            "ended_at": _state.ended_at,
            "checkpoint_type": cp.type if cp else None,
            "total_stages": UI_STAGE_COUNT,
            "config": _last_config,
        }


def subscribe_events() -> queue.Queue:
    return _bus.subscribe()


def unsubscribe_events(q: queue.Queue) -> None:
    _bus.unsubscribe(q)


def reset() -> tuple[bool, str]:
    """Force-reset pipeline state so a new run can start.

    Use when the server was restarted mid-pipeline and the in-memory state
    is stale (running=True but the thread is dead).
    """
    global _thread
    with _state_lock:
        if _state.running and _thread is not None and _thread.is_alive():
            return False, "Pipeline thread is genuinely still running."
        _state.running = False
        _state.current_stage = 0
        _state.progress = 0.0
        _state.error = None
        _state.checkpoint = None
        _state.ended_at = time.time()
        _thread = None
    return True, "Pipeline state reset."


def start(config: dict) -> tuple[bool, str]:
    """Start the pipeline in a background thread.  Returns (ok, message)."""
    global _thread, _last_config
    _last_config = config
    with _state_lock:
        # Auto-recover from stale state: if running=True but the thread
        # is dead (e.g. server was killed mid-pipeline), clear the flag.
        if _state.running and (_thread is None or not _thread.is_alive()):
            _state.running = False
        if _state.running:
            return False, "Pipeline is already running."
        _state.running = True
        _state.current_stage = 0
        _state.progress = 0.0
        _state.output_files = []
        _state.error = None
        _state.started_at = time.time()
        _state.ended_at = None
        _state.checkpoint = None

    # Fresh run: drop any leftover log history from a previous pipeline
    # so late-joining SSE subscribers don't see stale context.
    _bus.clear_history()
    _bus.publish({"type": "started", "ts": time.time()})
    _thread = threading.Thread(target=_run, args=(config,), daemon=True, name="qvp-pipeline")
    _thread.start()
    return True, "started"


def get_checkpoint() -> Optional[dict]:
    with _state_lock:
        cp = _state.checkpoint
        if not cp:
            return None
        return {
            "type": cp.type,
            "data": cp.data,
            "extra": cp.extra,
            "config": cp.config,
        }


def submit_checkpoint(payload: dict) -> bool:
    """Called by POST /api/checkpoint/submit.  Unblocks the pipeline thread."""
    with _state_lock:
        cp = _state.checkpoint
        if not cp:
            return False
        cp.result = payload.get("data", cp.data)
        # Merge overlay settings for theme checkpoint
        overlay_keys = ("background", "display_text", "text_position",
                        "text_bg_opacity", "text_bg_color", "theme_name")
        overlay = {k: payload[k] for k in overlay_keys if k in payload}
        if overlay:
            cp.config.setdefault("visuals", {}).update(
                {k: v for k, v in overlay.items() if k != "theme_name"}
            )
            if "theme_name" in overlay:
                cp.config["visuals"]["theme"] = overlay["theme_name"]
        cp.submitted.set()
    _bus.publish({
        "type": "checkpoint_submitted",
        "ts": time.time(),
        "checkpoint_type": cp.type,
    })
    return True


# ─── Pipeline thread internals ─────────────────────────────────────────

def _promote_ffmpeg_to_path() -> None:
    """Ensure ffmpeg/ffprobe are discoverable by pydub and subprocess."""
    import shutil

    # Already available? Nothing to do.
    if shutil.which("ffmpeg") and shutil.which("ffprobe"):
        return

    # Find ffmpeg via our WinGet / ffmpeg-downloader search.
    try:
        from qvp.compose.ffmpeg_runner import check_ffmpeg
        ffmpeg_path = check_ffmpeg()
    except Exception as exc:
        print(f"  [setup] WARNING: could not locate ffmpeg: {exc}")
        return

    bin_dir = str(Path(ffmpeg_path).parent)
    cur = os.environ.get("PATH", "")
    if bin_dir not in cur.split(os.pathsep):
        os.environ["PATH"] = bin_dir + os.pathsep + cur
        print(f"  [setup] Added ffmpeg to PATH: {bin_dir}")

def _run(config: dict) -> None:
    # Ensure ffmpeg is on PATH before any pipeline code runs.
    # pydub, soundfile, and other libs shell out to ffmpeg/ffprobe
    # and only check PATH — they don't know about WinGet install dirs.
    _promote_ffmpeg_to_path()

    tap = _StdoutTap(_on_log_line)
    tap.install()
    try:
        # Dispatch to v2 (transcript-first) or v1 (segment-first)
        pipeline_mode = config.get("pipeline_mode", "v2")
        if pipeline_mode == "v1":
            from pipeline import run_pipeline
            run_pipeline(config, start_stage=1)
        else:
            from pipeline import run_pipeline_v2
            run_pipeline_v2(config, start_stage=1)
        with _state_lock:
            _state.current_stage = 99
            _state.progress = 1.0
            _state.ended_at = time.time()
            _state.output_files = _collect_output_files(config)
        _bus.publish({
            "type": "done",
            "ts": time.time(),
            "output_files": list(_state.output_files),
        })
    except SystemExit as e:
        _fail("SystemExit", f"Pipeline exited early: {e.code}", traceback.format_exc())
    except Exception as e:
        _fail(type(e).__name__, str(e), traceback.format_exc())
    finally:
        tap.uninstall()
        with _state_lock:
            _state.running = False
            if _state.ended_at is None:
                _state.ended_at = time.time()


def _fail(kind: str, msg: str, tb: str) -> None:
    with _state_lock:
        stage = _state.current_stage
        _state.current_stage = -2
        _state.error = {
            "kind": kind,
            "message": msg,
            "stage": stage,
            "traceback": tb,
        }
    _bus.publish({
        "type": "error",
        "ts": time.time(),
        "stage": stage,
        "kind": kind,
        "message": msg,
        "traceback": tb,
    })


def _collect_output_files(config: dict) -> list[str]:
    out_dir = Path(config.get("output", {}).get("directory", "output/")).resolve()
    if not out_dir.is_dir():
        return []
    base = out_dir.parent
    return sorted(
        str(p.relative_to(base))
        for p in out_dir.glob("*.mp4")
    )


def _on_log_line(line: str) -> None:
    """Called by StdoutTap for each line the pipeline prints.

    Parses stage banners to update progress; publishes every line as a log event.
    """
    stripped = line.rstrip("\n")

    # Stage banner?
    m = _STAGE_RE.search(stripped)
    if m:
        pipeline_id, name = m.group(1), m.group(2).strip()
        ui_idx = _PIPELINE_STAGE_TO_UI.get(pipeline_id)
        if ui_idx is not None:
            with _state_lock:
                _state.current_stage = ui_idx
                _state.progress = 0.0
            _bus.publish({
                "type": "stage_start",
                "ts": time.time(),
                "stage": ui_idx,
                "name": name,
            })

    # Classify log level by content
    level = "info"
    lower = stripped.lower()
    if "error" in lower or "traceback" in lower or "exception" in lower:
        level = "err"
    elif "warning" in lower or "[pause]" in lower:
        level = "warn"
    elif stripped.strip().startswith("->") or "[ok]" in stripped.lower() or "complete" in lower:
        level = "ok"

    _bus.publish({
        "type": "log",
        "ts": time.time(),
        "level": level,
        "text": stripped,
    })


# ─── Checkpoint hook called by pipeline.py through qvp.ui.server ────────

def run_checkpoint(checkpoint_type: str, config: dict, data: Any, extra: Any = None) -> Any:
    """Block the pipeline thread until the UI submits a review.

    This is the function imported by pipeline.py as
    `from qvp.ui.server import run_checkpoint`.  The legacy server.py
    re-exports it from here.
    """
    cp = Checkpoint(type=checkpoint_type, config=config, data=data, extra=extra)
    with _state_lock:
        _state.checkpoint = cp
    _bus.publish({
        "type": "checkpoint_pending",
        "ts": time.time(),
        "checkpoint_type": checkpoint_type,
    })
    # Block pipeline thread until user submits.
    cp.submitted.wait()
    with _state_lock:
        _state.checkpoint = None
    return cp.result


# ─── Stdout/stderr capture ─────────────────────────────────────────────

class _StdoutTap:
    """Tee stdout/stderr: each write goes to the original stream AND a callback."""

    def __init__(self, callback):
        self._cb = callback
        self._orig_stdout = None
        self._orig_stderr = None
        self._buffer_out = ""
        self._buffer_err = ""
        self._lock = threading.Lock()

    def install(self) -> None:
        self._orig_stdout = sys.stdout
        self._orig_stderr = sys.stderr
        sys.stdout = _TapStream(self._orig_stdout, self._write_out)
        sys.stderr = _TapStream(self._orig_stderr, self._write_err)

    def uninstall(self) -> None:
        if self._orig_stdout is not None:
            sys.stdout = self._orig_stdout
        if self._orig_stderr is not None:
            sys.stderr = self._orig_stderr

    def _write_out(self, text: str) -> None:
        with self._lock:
            self._buffer_out += text
            while "\n" in self._buffer_out:
                line, self._buffer_out = self._buffer_out.split("\n", 1)
                try:
                    self._cb(line)
                except Exception:
                    pass

    def _write_err(self, text: str) -> None:
        with self._lock:
            self._buffer_err += text
            while "\n" in self._buffer_err:
                line, self._buffer_err = self._buffer_err.split("\n", 1)
                try:
                    self._cb(line)
                except Exception:
                    pass


class _TapStream(io.TextIOBase):
    def __init__(self, wrapped, callback):
        self._wrapped = wrapped
        self._cb = callback

    def write(self, s: str) -> int:
        try:
            n = self._wrapped.write(s)
        except Exception:
            n = len(s)
        try:
            self._cb(s)
        except Exception:
            pass
        return n

    def flush(self) -> None:
        try:
            self._wrapped.flush()
        except Exception:
            pass

    def isatty(self) -> bool:
        return False
