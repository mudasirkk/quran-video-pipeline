"""
QVP webapp — single long-running Flask server.

Replaces the old per-checkpoint Flask server and the CustomTkinter desktop app.
Serves the React SPA at `/` and exposes the REST + SSE API that the SPA uses.

Entry point:  python -m qvp            (see qvp/__main__.py)
              python -m qvp.ui.webapp  (also works)
"""
from __future__ import annotations

import json
import logging
import os
import platform
import queue
import socket
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path
from typing import Any

from flask import (
    Flask, Response, jsonify, request, send_from_directory, redirect, url_for,
)


def _yaml():
    """Lazy yaml import — keeps webapp importable even if PyYAML is missing,
    so the Setup Screen can surface a clean error instead of crashing at
    module load."""
    import yaml  # type: ignore
    return yaml

from qvp.ui import pipeline_bridge, setup_runner

# ─── Paths ──────────────────────────────────────────────────────────────

_UI_DIR = Path(__file__).parent
_STATIC_DIR = _UI_DIR / "static"
_APP_DIR = _STATIC_DIR / "app"
_THEMES_DIR = _UI_DIR.parent / "visuals" / "themes"
_REPO_ROOT = _UI_DIR.parent.parent
_CONFIG_EXAMPLE = _REPO_ROOT / "config.example.yaml"
_UPLOADS_DIR = _REPO_ROOT / "uploads"
_UPLOADS_DIR.mkdir(exist_ok=True)


# ─── Theme helpers (ported from old server.py) ──────────────────────────

def _list_themes() -> list[dict]:
    themes = []
    if not _THEMES_DIR.is_dir():
        return themes
    for path in sorted(_THEMES_DIR.glob("*.yaml")):
        try:
            with open(path, "r", encoding="utf-8") as f:
                theme = _yaml().safe_load(f)
            if theme:
                theme["_filename"] = path.stem
                themes.append(theme)
        except Exception:
            continue
    return themes


def _load_theme(name: str) -> dict:
    normalized = name.lower().replace(" ", "-")
    path = _THEMES_DIR / f"{normalized}.yaml"
    if not path.is_file():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return _yaml().safe_load(f) or {}


def _save_custom_theme(theme_data: dict) -> str:
    name = theme_data.get("name", "custom").lower().replace(" ", "-")
    path = _THEMES_DIR / f"{name}.yaml"
    with open(path, "w", encoding="utf-8") as f:
        _yaml().dump(theme_data, f, default_flow_style=False, allow_unicode=True)
    return name


# ─── SSE helpers ────────────────────────────────────────────────────────

def _sse(q: queue.Queue, heartbeat_secs: float = 15.0):
    """Generator that yields SSE-formatted events from a queue."""
    last = time.time()
    while True:
        try:
            ev = q.get(timeout=heartbeat_secs)
            yield f"data: {json.dumps(ev)}\n\n"
            last = time.time()
        except queue.Empty:
            yield ": keepalive\n\n"
            last = time.time()


# ─── Flask app ──────────────────────────────────────────────────────────

def create_app() -> Flask:
    app = Flask(
        __name__,
        static_folder=str(_STATIC_DIR),
        static_url_path="/static",
    )

    # ── Root: redirect to SPA ────────────────────────────────────────
    @app.route("/")
    def root():
        return redirect("/app/", code=302)

    @app.route("/app/")
    @app.route("/app/<path:subpath>")
    def spa(subpath: str = "index.html"):
        return send_from_directory(_APP_DIR, subpath)

    # ── Setup API ────────────────────────────────────────────────────
    @app.route("/api/setup/status")
    def setup_status():
        return jsonify({
            "steps": setup_runner.steps(),
            **setup_runner.status(),
        })

    @app.route("/api/setup/run", methods=["POST"])
    def setup_run():
        ok, msg = setup_runner.start()
        return jsonify({"ok": ok, "message": msg}), (200 if ok else 409)

    @app.route("/api/setup/events")
    def setup_events():
        q = setup_runner.subscribe_events()

        def gen():
            try:
                yield from _sse(q)
            finally:
                setup_runner.unsubscribe_events(q)

        return Response(gen(), mimetype="text/event-stream")

    # ── Pipeline API ─────────────────────────────────────────────────
    @app.route("/api/pipeline/start", methods=["POST"])
    def pipeline_start():
        payload = request.get_json(silent=True) or {}
        config = _build_config_from_ui(payload)
        if not config.get("input_audio"):
            return jsonify({"ok": False, "message": "input_audio missing"}), 400
        if not Path(config["input_audio"]).is_file():
            return jsonify({"ok": False,
                            "message": f"Input audio not found: {config['input_audio']}"}), 400
        ok, msg = pipeline_bridge.start(config)
        return jsonify({"ok": ok, "message": msg}), (200 if ok else 409)

    @app.route("/api/pipeline/status")
    def pipeline_status():
        return jsonify(pipeline_bridge.get_state())

    @app.route("/api/pipeline/reset", methods=["POST"])
    def pipeline_reset():
        ok, msg = pipeline_bridge.reset()
        return jsonify({"ok": ok, "message": msg}), (200 if ok else 409)

    @app.route("/api/pipeline/events")
    def pipeline_events():
        q = pipeline_bridge.subscribe_events()

        def gen():
            try:
                yield from _sse(q)
            finally:
                pipeline_bridge.unsubscribe_events(q)

        return Response(gen(), mimetype="text/event-stream")

    # ── Checkpoint API ───────────────────────────────────────────────
    @app.route("/api/checkpoint/data")
    def checkpoint_data():
        cp = pipeline_bridge.get_checkpoint()
        if not cp:
            return jsonify({"type": None}), 200
        return jsonify(cp)

    @app.route("/api/checkpoint/submit", methods=["POST"])
    def checkpoint_submit():
        payload = request.get_json(silent=True) or {}
        ok = pipeline_bridge.submit_checkpoint(payload)
        return jsonify({"ok": ok})

    # ── File upload (for ProjectScreen drop-zone) ───────────────────
    @app.route("/api/upload", methods=["POST"])
    def upload():
        if "file" not in request.files:
            return jsonify({"ok": False, "message": "No file"}), 400
        f = request.files["file"]
        safe_name = Path(f.filename).name
        dest = _UPLOADS_DIR / safe_name
        f.save(dest)
        size = dest.stat().st_size
        return jsonify({
            "ok": True,
            "path": str(dest.resolve()),
            "name": safe_name,
            "size": size,
        })

    # ── Themes ───────────────────────────────────────────────────────
    @app.route("/api/themes")
    def themes():
        return jsonify(_list_themes())

    @app.route("/api/themes/<name>")
    def theme(name: str):
        t = _load_theme(name)
        if not t:
            return jsonify({"error": "Theme not found"}), 404
        return jsonify(t)

    @app.route("/api/themes", methods=["POST"])
    def theme_save():
        data = request.get_json(silent=True) or {}
        name = _save_custom_theme(data)
        return jsonify({"status": "saved", "name": name})

    # ── Folder browsing ────────────────────────────────────────────
    @app.route("/api/default-output-dir")
    def default_output_dir():
        docs = Path.home() / "Documents"
        default = docs / "QVP Output" if docs.is_dir() else Path("output")
        return jsonify({"path": str(default.resolve())})

    @app.route("/api/browse-folder", methods=["POST"])
    def browse_folder():
        def _pick():
            import tkinter as tk
            from tkinter import filedialog
            root = tk.Tk()
            root.withdraw()
            root.attributes("-topmost", True)
            folder = filedialog.askdirectory(title="Choose output folder")
            root.destroy()
            return folder

        try:
            folder = _pick()
            if folder:
                return jsonify({"path": folder})
            return jsonify({"path": ""})
        except Exception:
            return jsonify({"path": "", "error": "Folder picker unavailable"})

    # ── Output ───────────────────────────────────────────────────────
    @app.route("/api/output/videos")
    def output_videos():
        state = pipeline_bridge.get_state()
        cfg = state.get("config") or {}
        out_dir = Path(cfg.get("output", {}).get("directory", "output"))
        videos = []
        if out_dir.is_dir():
            for p in sorted(out_dir.glob("*.mp4")):
                st = p.stat()
                videos.append({
                    "name": p.name,
                    "size": st.st_size,
                    "modified": st.st_mtime,
                    "path": str(p.resolve()),
                })
        return jsonify({"videos": videos, "directory": str(out_dir.resolve())})

    @app.route("/api/output/open-folder", methods=["POST"])
    def open_folder():
        target = Path(request.get_json(silent=True).get("path", "output")
                      if request.is_json else "output").resolve()
        _open_in_explorer(target)
        return jsonify({"ok": True})

    # ── Config defaults ──────────────────────────────────────────────
    @app.route("/api/config/default")
    def config_default():
        if _CONFIG_EXAMPLE.is_file():
            with open(_CONFIG_EXAMPLE, "r", encoding="utf-8") as f:
                return jsonify(_yaml().safe_load(f) or {})
        return jsonify({})

    return app


# ─── Config builder ─────────────────────────────────────────────────────

def _build_config_from_ui(payload: dict) -> dict:
    """Convert the ProjectScreen JSON payload into a full pipeline config dict.

    Starts from config.example.yaml (if present) and overlays the UI fields.
    """
    base: dict = {}
    if _CONFIG_EXAMPLE.is_file():
        with open(_CONFIG_EXAMPLE, "r", encoding="utf-8") as f:
            base = _yaml().safe_load(f) or {}

    cfg = json.loads(json.dumps(base))  # deep copy via json

    cfg["input_audio"] = payload.get("input_audio") or cfg.get("input_audio")
    cfg["prayer_type"] = payload.get("prayer_type", cfg.get("prayer_type", "taraweeh"))
    cfg["rakat_count"] = int(payload.get("rakat_count", cfg.get("rakat_count", 20)))
    cfg["rakat_per_video"] = int(payload.get("rakat_per_video",
                                              cfg.get("rakat_per_video", 2)))

    # Force Tarteel Quran-tuned whisper + GPU (the whole point of this simplification).
    # "base-ar-quran" is the canonical Tarteel model that actually exists on HF
    # (5.75% WER, ~290 MB). The "large-v3-arabic-fleurs" id was wrong — 401s.
    cfg.setdefault("whisper", {})
    cfg["whisper"]["backend"] = "faster-whisper"
    cfg["whisper"]["model"] = payload.get("whisper_model",
                                          "tarteel-ai/whisper-base-ar-quran")
    cfg["whisper"]["device"] = "auto"
    cfg["whisper"]["compute_type"] = "int8"

    # Output directory
    if payload.get("output_dir"):
        cfg.setdefault("output", {})["directory"] = payload["output_dir"]

    # Theme
    cfg.setdefault("visuals", {})
    if payload.get("theme"):
        cfg["visuals"]["theme"] = payload["theme"]

    # Effects mode: "recommended" = noise reduction + loudness normalization only
    effects = payload.get("effects", "recommended")
    if effects == "none":
        cfg.setdefault("audio_effects", {})["universal"] = {"enabled": False}
    else:
        cfg.setdefault("audio_effects", {})["universal"] = {
            "enabled": True,
            "noise_reduction": {"enabled": True},
            "highpass_filter": {"enabled": False},
            "compressor": {"enabled": False},
            "eq": {"enabled": False},
            "reverb": {"enabled": False},
            "limiter": {"enabled": False},
            "loudness": {"enabled": True, "target_lufs": -16.0},
        }

    # Review mode: skip all review checkpoints.  The user already picked
    # the theme on the Project screen and the pipeline should run
    # straight through without blocking for manual approval.
    cfg.setdefault("review", {})
    cfg["review"]["mode"] = payload.get("review_mode", "skip")

    return cfg


# ─── Utilities ──────────────────────────────────────────────────────────

def _find_free_port(preferred: int = 8765, max_attempts: int = 20) -> int:
    for offset in range(max_attempts):
        port = preferred + offset
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.bind(("127.0.0.1", port))
                return port
        except OSError:
            continue
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _open_in_explorer(path: Path) -> None:
    try:
        if platform.system() == "Windows":
            subprocess.Popen(["explorer", str(path)])
        elif platform.system() == "Darwin":
            subprocess.Popen(["open", str(path)])
        else:
            subprocess.Popen(["xdg-open", str(path)])
    except Exception:
        pass


def run(host: str = "127.0.0.1", port: int | None = None, open_browser: bool = True) -> None:
    port = port or _find_free_port(8765)
    app = create_app()
    logging.getLogger("werkzeug").setLevel(logging.WARNING)
    url = f"http://{host}:{port}/app/"
    print(f"QVP server listening at {url}")
    if open_browser:
        try:
            webbrowser.open(url)
        except Exception:
            pass
    app.run(host=host, port=port, debug=False, threaded=True, use_reloader=False)


if __name__ == "__main__":
    run()
