"""
Quran Data: Local JSON Cache

Caches Quran text locally so the pipeline can run offline after the
first API fetch.  Cache files live in ``qvp/quran/data/``.

Usage::

    from qvp.quran.cache import load_cache, save_cache, cache_exists

    if not cache_exists("quran-uthmani"):
        data = fetch_from_api()
        save_cache("quran-uthmani", data)

    data = load_cache("quran-uthmani")
"""

from __future__ import annotations

import json
import logging
import os

logger = logging.getLogger(__name__)

# Cache lives next to this file, in data/
_DATA_DIR = os.environ.get(
    "QVP_QURAN_DATA_DIR",
    os.path.join(os.path.dirname(__file__), "data")
)


def get_cache_dir() -> str:
    """Return the absolute path to the cache directory."""
    return _DATA_DIR


def get_cache_path(cache_key: str) -> str:
    """Return the absolute path for a cache file.

    Args:
        cache_key: Identifier such as ``"quran-uthmani"`` or ``"en-sahih"``.
            The ``.json`` extension is appended automatically.
    """
    return os.path.join(_DATA_DIR, f"{cache_key}.json")


def cache_exists(cache_key: str) -> bool:
    """Check whether a cache file exists and is non-empty."""
    path = get_cache_path(cache_key)
    return os.path.isfile(path) and os.path.getsize(path) > 0


def load_cache(cache_key: str) -> dict | None:
    """Load cached JSON data.

    Returns:
        Parsed dict, or *None* if the file does not exist or is corrupt.
    """
    path = get_cache_path(cache_key)
    if not os.path.isfile(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError) as exc:
        logger.warning("Corrupt cache file %s: %s", path, exc)
        return None


def save_cache(cache_key: str, data: dict) -> str:
    """Persist *data* as JSON in the cache directory.

    Returns:
        Path to the written file.
    """
    os.makedirs(_DATA_DIR, exist_ok=True)
    path = get_cache_path(cache_key)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    logger.info("Saved cache: %s", path)
    return path


def clear_cache() -> None:
    """Delete all ``*.json`` cache files (keeps ``.gitkeep``)."""
    for name in os.listdir(_DATA_DIR):
        if name.endswith(".json"):
            os.remove(os.path.join(_DATA_DIR, name))
            logger.info("Removed cache file: %s", name)
