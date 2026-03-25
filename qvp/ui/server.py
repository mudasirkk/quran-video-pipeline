"""
QVP Review UI — Flask server for pipeline checkpoints and theme customization.

Provides three checkpoint views:
  1. Segment review (Checkpoint 1) — classify/toggle segments after Stage 2
  2. Ayah review (Checkpoint 2) — verify ayah boundaries after Stage 3
  3. Theme selection (Checkpoint 3) — pick/customize theme before Stage 4

Also provides a standalone theme editor (--theme-editor flag).

The server blocks the pipeline while a checkpoint is open.
When the user submits, the server returns the (potentially modified) data
and shuts down so the pipeline can continue.
"""

import json
import os
import socket
import threading
import time
import webbrowser
from copy import deepcopy
from pathlib import Path

import yaml
from flask import Flask, jsonify, render_template, request

# ─── Paths ──────────────────────────────────────────────────────────

_UI_DIR = Path(__file__).parent
_TEMPLATE_DIR = _UI_DIR / "templates"
_STATIC_DIR = _UI_DIR / "static"
_THEMES_DIR = _UI_DIR.parent / "visuals" / "themes"


def _find_free_port(preferred: int, max_attempts: int = 20) -> int:
    """Return *preferred* if it's available, otherwise find the next free port."""
    for offset in range(max_attempts):
        port = preferred + offset
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.bind(("127.0.0.1", port))
                return port
        except OSError:
            continue
    # Fallback: let the OS pick
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


# ─── Shared state (one checkpoint at a time) ────────────────────────

class _CheckpointState:
    """Mutable container shared between the Flask routes and the blocking caller."""

    def __init__(self):
        self.checkpoint_type: str = ""
        self.config: dict = {}
        self.data: object = None          # primary payload (classified, timeline, etc.)
        self.extra: object = None         # optional second payload (rakat_boundaries, etc.)
        self.result: object = None        # set when the user submits
        self.submitted = threading.Event()  # signaled on submit

    def reset(self, checkpoint_type, config, data, extra=None):
        self.checkpoint_type = checkpoint_type
        self.config = config
        self.data = data
        self.extra = extra
        self.result = None
        self.submitted.clear()


_state = _CheckpointState()


# ─── Theme helpers ──────────────────────────────────────────────────

def _list_themes() -> list[dict]:
    """Return list of available theme summaries from YAML files."""
    themes = []
    if not _THEMES_DIR.is_dir():
        return themes

    for path in sorted(_THEMES_DIR.glob("*.yaml")):
        try:
            with open(path, "r", encoding="utf-8") as f:
                theme = yaml.safe_load(f)
            if theme:
                theme["_filename"] = path.stem
                themes.append(theme)
        except Exception:
            continue
    return themes


def _load_theme(name: str) -> dict:
    """Load a theme YAML by name (without .yaml extension)."""
    normalized = name.lower().replace(" ", "-")
    path = _THEMES_DIR / f"{normalized}.yaml"
    if not path.is_file():
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _save_custom_theme(theme_data: dict) -> str:
    """Save a custom theme YAML and return the filename stem."""
    name = theme_data.get("name", "custom").lower().replace(" ", "-")
    filename = f"{name}.yaml"
    path = _THEMES_DIR / filename
    with open(path, "w", encoding="utf-8") as f:
        yaml.dump(theme_data, f, default_flow_style=False, allow_unicode=True)
    return name


# ─── Flask app factory ──────────────────────────────────────────────

def _create_app() -> Flask:
    app = Flask(
        __name__,
        template_folder=str(_TEMPLATE_DIR),
        static_folder=str(_STATIC_DIR),
    )
    app.config["SECRET_KEY"] = "qvp-local-review"

    # ── Index route (redirects to active checkpoint) ─────────────
    @app.route("/")
    def index():
        cp = _state.checkpoint_type
        if cp == "segments":
            return render_template(
                "review_segments.html",
                segments=_state.data,
                rakat_boundaries=_state.extra or [],
                config=_state.config,
            )
        elif cp == "ayahs":
            ayahs_list = _state.data.get("ayahs", []) if isinstance(_state.data, dict) else _state.data
            return render_template(
                "review_ayahs.html",
                timeline=ayahs_list,
                timeline_raw=_state.data,
                config=_state.config,
            )
        elif cp == "theme":
            themes = _list_themes()
            current_theme_name = _state.config.get("visuals", {}).get("theme", "midnight-navy")
            current_theme = _load_theme(current_theme_name)
            return render_template(
                "theme_picker.html",
                themes=themes,
                current_theme=current_theme,
                current_theme_name=current_theme_name,
                timeline=_state.data,
                config=_state.config,
            )
        else:
            return "<h1>QVP Review Server</h1><p>No active checkpoint.</p>", 200

    # ── API: get checkpoint data ─────────────────────────────────
    @app.route("/api/data")
    def api_data():
        return jsonify({
            "checkpoint_type": _state.checkpoint_type,
            "data": _state.data,
            "extra": _state.extra,
        })

    # ── API: submit checkpoint (user approves) ───────────────────
    @app.route("/api/submit", methods=["POST"])
    def api_submit():
        payload = request.get_json(silent=True) or {}
        _state.result = payload.get("data", _state.data)

        # Extract overlay settings and merge into config visuals
        visuals_overlay = {}
        if "background" in payload:
            visuals_overlay["background"] = payload["background"]
        if "display_text" in payload:
            visuals_overlay["display_text"] = payload["display_text"]
        if "text_position" in payload:
            visuals_overlay["text_position"] = payload["text_position"]
        if "text_bg_opacity" in payload:
            visuals_overlay["text_bg_opacity"] = payload["text_bg_opacity"]
        if "text_bg_color" in payload:
            visuals_overlay["text_bg_color"] = payload["text_bg_color"]

        if visuals_overlay:
            if "visuals" not in _state.config:
                _state.config["visuals"] = {}
            _state.config["visuals"].update(visuals_overlay)

        _state.submitted.set()
        return jsonify({"status": "ok"})

    # ── API: list themes ─────────────────────────────────────────
    @app.route("/api/themes")
    def api_themes():
        return jsonify(_list_themes())

    # ── API: get single theme ────────────────────────────────────
    @app.route("/api/themes/<name>")
    def api_theme(name):
        theme = _load_theme(name)
        if not theme:
            return jsonify({"error": "Theme not found"}), 404
        return jsonify(theme)

    # ── API: save custom theme ───────────────────────────────────
    @app.route("/api/themes", methods=["POST"])
    def api_save_theme():
        theme_data = request.get_json(silent=True) or {}
        name = _save_custom_theme(theme_data)
        return jsonify({"status": "saved", "name": name})

    # ── API: render preview frame (returns base64 PNG) ───────────
    @app.route("/api/preview", methods=["POST"])
    def api_preview():
        """Generate a preview frame using the given theme settings."""
        import base64
        from io import BytesIO

        payload = request.get_json(silent=True) or {}
        theme = payload.get("theme", {})

        try:
            from qvp.visuals.frame_renderer import render_ayah_frame, get_default_theme
            from qvp.visuals.layout import LayoutResult

            # Use a sample ayah for preview
            sample_words = _get_sample_words()
            # Merge the submitted theme onto the default base theme
            base = get_default_theme()
            merged = _deep_merge(base, theme)

            # Render a frame at the midpoint of the first word
            if sample_words:
                mid_ms = (sample_words[0]["start_ms"] + sample_words[0]["end_ms"]) // 2
            else:
                mid_ms = 500

            img = render_ayah_frame(
                words=sample_words,
                current_time_ms=mid_ms,
                theme=merged,
                surah_name="\u0627\u0644\u0628\u0642\u0631\u0629",
                ayah_num=255,
                total_ayahs=286,
                overall_progress=0.89,
            )

            buf = BytesIO()
            img.save(buf, format="PNG")
            b64 = base64.b64encode(buf.getvalue()).decode("ascii")
            return jsonify({"image": f"data:image/png;base64,{b64}"})
        except Exception as e:
            return jsonify({"error": str(e)}), 500

    return app


def _get_sample_words() -> list[dict]:
    """Return sample word data for theme preview (Ayat al-Kursi opening)."""
    words = [
        {"text": "\u0627\u0644\u0644\u0651\u0647\u064f", "start_ms": 0, "end_ms": 400, "status": "passed"},
        {"text": "\u0644\u0627\u064e", "start_ms": 400, "end_ms": 600, "status": "passed"},
        {"text": "\u0625\u0650\u0644\u0640\u0670\u0647\u064e", "start_ms": 600, "end_ms": 1000, "status": "active"},
        {"text": "\u0625\u0650\u0644\u0651\u0627\u064e", "start_ms": 1000, "end_ms": 1300, "status": "upcoming"},
        {"text": "\u0647\u064f\u0648\u064e", "start_ms": 1300, "end_ms": 1600, "status": "upcoming"},
        {"text": "\u0627\u0644\u0652\u062d\u064e\u064a\u0651\u064f", "start_ms": 1600, "end_ms": 2100, "status": "upcoming"},
        {"text": "\u0627\u0644\u0652\u0642\u064e\u064a\u0651\u064f\u0648\u0645\u064f", "start_ms": 2100, "end_ms": 2700, "status": "upcoming"},
    ]
    return words


def _deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge override into base, returning a new dict."""
    result = deepcopy(base)
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


# ─── Public API (called by pipeline.py) ─────────────────────────────

def run_checkpoint(checkpoint_type: str, config: dict, data, extra=None):
    """
    Start the review server, open the browser, and block until the user submits.

    Args:
        checkpoint_type: "segments", "ayahs", or "theme"
        config: Full pipeline config dict.
        data: Primary data for this checkpoint.
        extra: Optional secondary data (e.g. rakat_boundaries).

    Returns:
        The (potentially modified) data after user review.
    """
    # Serialize dataclass objects to dicts if needed
    if isinstance(data, list):
        serialized = []
        for item in data:
            if hasattr(item, "to_dict"):
                serialized.append(item.to_dict())
            else:
                serialized.append(item)
        data = serialized

    if isinstance(extra, list):
        serialized_extra = []
        for item in extra:
            if hasattr(item, "to_dict"):
                serialized_extra.append(item.to_dict())
            else:
                serialized_extra.append(item)
        extra = serialized_extra

    _state.reset(checkpoint_type, config, data, extra)

    preferred_port = config.get("review", {}).get("port", 5050)
    port = _find_free_port(preferred_port)
    if port != preferred_port:
        print(f"  Port {preferred_port} is in use, using {port} instead")
    app = _create_app()

    # Run Flask in a daemon thread so we can block the main thread
    server_thread = threading.Thread(
        target=lambda: app.run(
            host="127.0.0.1",
            port=port,
            debug=False,
            use_reloader=False,
        ),
        daemon=True,
    )
    server_thread.start()

    # Give the server a moment to start
    time.sleep(0.5)

    url = f"http://127.0.0.1:{port}"
    print(f"  Review server running at {url}")
    webbrowser.open(url)

    # Block until user submits
    _state.submitted.wait()
    print("  Review submitted. Continuing pipeline...")

    return _state.result


def run_theme_editor(config: dict):
    """
    Standalone theme editor mode. Opens the theme picker UI
    without blocking the pipeline.

    Args:
        config: Full pipeline config dict.
    """
    _state.reset("theme", config, None, None)

    preferred_port = config.get("review", {}).get("port", 5050)
    port = _find_free_port(preferred_port)
    if port != preferred_port:
        print(f"  Port {preferred_port} is in use, using {port} instead")
    app = _create_app()

    url = f"http://127.0.0.1:{port}"
    print(f"  Theme editor running at {url}")
    print("  Press Ctrl+C to stop.")

    # Open browser after a brief delay
    def _open():
        time.sleep(0.8)
        webbrowser.open(url)

    threading.Thread(target=_open, daemon=True).start()

    try:
        app.run(host="127.0.0.1", port=port, debug=False, use_reloader=False)
    except KeyboardInterrupt:
        print("\n  Theme editor stopped.")
