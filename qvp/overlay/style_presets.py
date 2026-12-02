"""Saveable named visual styles (mirrors :mod:`qvp.audio.presets`).

Styles persist per *account* in ``~/.qvp/style_presets.json`` (override with
``QVP_STYLE_PRESETS_FILE``) so the same surface works once the hosted
platform adds accounts.  Built-in styles are read-only and listed first.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from qvp.overlay.style import Style

LOCAL_ACCOUNT = "local"

BUILTIN_STYLES: dict[str, dict] = {
    "Transparent overlay": Style().to_dict(),
    "Lower third (overlay)": Style(
        position="lower",
        arabic_size=58,
        translation_size=26,
        panel=True,
        panel_opacity=0.5,
        ayah_marker="inline",
    ).to_dict(),
    "Night sky": Style.from_dict(
        {
            "background": {"kind": "builtin", "value": "night-sky"},
            "glow": 10,
            "glow_color": "#f5d48a",
            "surah_header": True,
            "ayah_marker": "inline",
        }
    ).to_dict(),
    "Masjid gold": Style.from_dict(
        {
            "background": {"kind": "builtin", "value": "geometric", "dim": 0.5},
            "arabic_color": "#f3dfa2",
            "translation_color": "#f1ead8",
            "outline_width": 2,
            "outline_color": "#1c1206",
            "surah_header": True,
            "ayah_marker": "inline",
        }
    ).to_dict(),
    # For editing apps without transparent video (many phone editors): an MP4
    # on chroma green to key out. Crisp edges (no soft shadow / glow) key cleanly.
    "Green screen (for editing apps)": Style.from_dict(
        {
            "background": {"kind": "color", "value": "#00b140"},
            "shadow": False,
            "glow": 0,
            "outline_width": 2,
            "outline_color": "#101010",
            "ayah_marker": "inline",
        }
    ).to_dict(),
    "Reels 9:16": Style.from_dict(
        {
            "aspect": "9:16",
            "background": {"kind": "builtin", "value": "gradient-drift"},
            "arabic_size": 66,
            "translation_size": 34,
            "panel": True,
            "panel_opacity": 0.35,
            "surah_header": True,
            "ayah_marker": "inline",
        }
    ).to_dict(),
}


def _store_path() -> Path:
    override = os.environ.get("QVP_STYLE_PRESETS_FILE")
    if override:
        return Path(override)
    return Path.home() / ".qvp" / "style_presets.json"


def _load() -> dict:
    path = _store_path()
    if not path.is_file():
        return {"version": 1, "accounts": {}}
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (json.JSONDecodeError, OSError):
        return {"version": 1, "accounts": {}}
    data.setdefault("accounts", {})
    return data


def _save(data: dict) -> None:
    path = _store_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def list_styles(account: str = LOCAL_ACCOUNT) -> dict[str, dict]:
    """All styles visible to *account*: built-ins first, then user-saved."""
    user = _load()["accounts"].get(account, {})
    return {**BUILTIN_STYLES, **user}


def get_style(name: str, account: str = LOCAL_ACCOUNT) -> Style | None:
    data = list_styles(account).get(name)
    return Style.from_dict(data) if data is not None else None


def save_style_preset(
    name: str, style: Style | dict, account: str = LOCAL_ACCOUNT
) -> dict:
    """Save *style* under *name*. Built-in names are reserved."""
    name = (name or "").strip()
    if not name:
        raise ValueError("style name is required")
    if name in BUILTIN_STYLES:
        raise ValueError(f"'{name}' is a built-in style and cannot be overwritten")
    if not isinstance(style, Style):
        style = Style.from_dict(style)  # validates
    data = _load()
    data["accounts"].setdefault(account, {})[name] = style.to_dict()
    _save(data)
    return list_styles(account)


def delete_style_preset(name: str, account: str = LOCAL_ACCOUNT) -> dict:
    if name in BUILTIN_STYLES:
        raise ValueError(f"'{name}' is a built-in style and cannot be deleted")
    data = _load()
    if account in data["accounts"]:
        data["accounts"][account].pop(name, None)
        _save(data)
    return list_styles(account)
