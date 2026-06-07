"""Saveable named effect presets.

A user tunes the cleanup effects in the editor and saves the settings as a
named preset they can re-apply to any recording. Presets persist per *account*
so the same surface works once the Phase 4 hosted platform adds real user
accounts — today everything lives under the ``local`` account in a JSON file
(``~/.qvp/audio_presets.json``, overridable via ``QVP_PRESETS_FILE``). Swapping
the file store for a database later only touches :func:`_load` / :func:`_save`.

Built-in presets are always available (read-only) and merged ahead of the
user's saved ones.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

LOCAL_ACCOUNT = "local"

# Always-available starting points (cannot be overwritten or deleted).
BUILTIN_PRESETS: dict[str, dict] = {
    "Recitation (default)": {
        "noise_reduction": {"enabled": True, "prop_decrease": 0.8},
        "highpass_filter": {"enabled": True, "cutoff_hz": 80},
        "compressor": {"enabled": True, "threshold_db": -20, "ratio": 3.0},
        "eq": {"enabled": True, "presence_boost_db": 2.0, "warmth_boost_db": 1.5},
        "reverb": {"enabled": True, "room_size": 0.3, "wet_level": 0.15},
        "limiter": {"enabled": True, "threshold_db": -1.0},
        "loudness": {"enabled": True, "target_lufs": -16},
    },
    "Dry & clean (no reverb)": {
        "noise_reduction": {"enabled": True, "prop_decrease": 0.9},
        "highpass_filter": {"enabled": True, "cutoff_hz": 90},
        "compressor": {"enabled": True, "threshold_db": -18, "ratio": 3.5},
        "eq": {"enabled": True, "presence_boost_db": 3.0, "warmth_boost_db": 0.5},
        "reverb": {"enabled": False},
        "normalize": {"enabled": True, "target_db": -1.0},
        "loudness": {"enabled": True, "target_lufs": -16},
    },
    "Warm hall": {
        "noise_reduction": {"enabled": True, "prop_decrease": 0.7},
        "highpass_filter": {"enabled": True, "cutoff_hz": 70},
        "bass": {"enabled": True, "gain_db": 2.0},
        "eq": {"enabled": True, "presence_boost_db": 1.5, "warmth_boost_db": 3.0},
        "reverb": {
            "enabled": True,
            "room_size": 0.45,
            "wet_level": 0.22,
            "dry_level": 0.85,
        },
        "limiter": {"enabled": True, "threshold_db": -1.0},
        "loudness": {"enabled": True, "target_lufs": -15},
    },
}


def _store_path() -> Path:
    override = os.environ.get("QVP_PRESETS_FILE")
    if override:
        return Path(override)
    return Path.home() / ".qvp" / "audio_presets.json"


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


def list_presets(account: str = LOCAL_ACCOUNT) -> dict[str, dict]:
    """All presets visible to *account*: built-ins first, then user-saved."""
    user = _load()["accounts"].get(account, {})
    return {**BUILTIN_PRESETS, **user}


def get_preset(name: str, account: str = LOCAL_ACCOUNT) -> dict | None:
    return list_presets(account).get(name)


def save_preset(name: str, effects: dict, account: str = LOCAL_ACCOUNT) -> dict:
    """Save *effects* under *name* for *account*. Returns the updated list.

    Built-in names are reserved; saving one raises ``ValueError``.
    """
    name = (name or "").strip()
    if not name:
        raise ValueError("preset name is required")
    if name in BUILTIN_PRESETS:
        raise ValueError(f"'{name}' is a built-in preset and cannot be overwritten")
    data = _load()
    data["accounts"].setdefault(account, {})[name] = effects
    _save(data)
    return list_presets(account)


def delete_preset(name: str, account: str = LOCAL_ACCOUNT) -> dict:
    """Delete a user preset (built-ins are not deletable). Returns updated list."""
    data = _load()
    if account in data["accounts"]:
        data["accounts"][account].pop(name, None)
        _save(data)
    return list_presets(account)
