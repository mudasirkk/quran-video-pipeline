"""
Translations in any language alquran.cloud offers.

``get_translation("ur.jalandhry", 2, 255)`` fetches the whole edition once,
indexes it and caches it under ``qvp/quran/data/`` (so rendering works
offline after the first run).  ``list_editions()`` lists the available
translation (and transliteration) editions for the style editor; a small
built-in list keeps it useful offline.
"""

from __future__ import annotations

import logging
from functools import lru_cache

import requests

from qvp.quran.api import API_BASE, _build_index, _fetch_edition
from qvp.quran.cache import load_cache, save_cache

logger = logging.getLogger(__name__)

# Shown when the edition list can't be fetched (id, language, name).
_FALLBACK_EDITIONS = [
    ("en.sahih", "en", "Sahih International"),
    ("en.pickthall", "en", "Pickthall"),
    ("en.yusufali", "en", "Yusuf Ali"),
    ("en.hilali", "en", "Hilali & Khan"),
    ("en.transliteration", "en", "Transliteration"),
    ("ur.jalandhry", "ur", "Jalandhry"),
    ("ur.maududi", "ur", "Maududi"),
    ("fr.hamidullah", "fr", "Hamidullah"),
    ("de.aburida", "de", "Abu Rida"),
    ("es.cortes", "es", "Cortes"),
    ("id.indonesian", "id", "Bahasa Indonesia"),
    ("tr.diyanet", "tr", "Diyanet Isleri"),
    ("ms.basmeih", "ms", "Basmeih"),
    ("bn.bengali", "bn", "Muhiuddin Khan"),
    ("fa.makarem", "fa", "Makarem Shirazi"),
    ("ru.kuliev", "ru", "Kuliev"),
    ("zh.jian", "zh", "Ma Jian"),
    ("so.abduh", "so", "Abduh"),
    ("sw.barwani", "sw", "Al-Barwani"),
]


def _cache_key(edition: str) -> str:
    # "en.sahih" -> "en-sahih-index", the key qvp.quran.api already uses.
    return f"{edition.replace('.', '-')}-index"


@lru_cache(maxsize=16)
def _edition_index(edition: str) -> dict | None:
    index = load_cache(_cache_key(edition))
    if index is None:
        data = _fetch_edition(edition)
        if data is None:
            return None
        index = _build_index(data)
        save_cache(_cache_key(edition), index)
    return index


def get_translation(edition: str, surah: int, ayah: int) -> str:
    """Text of ``surah:ayah`` in *edition*; ``""`` when unavailable."""
    index = _edition_index(edition)
    if not index:
        return ""
    return index.get(str(surah), {}).get("ayahs", {}).get(str(ayah), "")


def has_edition(edition: str) -> bool:
    """True when *edition* is available (cached or fetchable)."""
    return bool(_edition_index(edition))


def list_editions() -> list[dict]:
    """Translation + transliteration editions: ``{id, language, name}``.

    Fetched once from alquran.cloud and cached; falls back to a built-in
    list of popular editions offline.
    """
    cached = load_cache("editions")
    if cached and cached.get("editions"):
        return cached["editions"]
    editions: list[dict] = []
    try:
        for kind in ("translation", "transliteration"):
            resp = requests.get(
                f"{API_BASE}/edition",
                params={"format": "text", "type": kind},
                timeout=15,
            )
            resp.raise_for_status()
            for e in resp.json().get("data", []):
                editions.append(
                    {
                        "id": e["identifier"],
                        "language": e.get("language", ""),
                        "name": e.get("englishName") or e.get("name", ""),
                    }
                )
    except (requests.RequestException, ValueError, KeyError) as exc:
        logger.warning("Could not list editions (%s); using built-in list", exc)
        editions = []
    if not editions:
        return [
            {"id": i, "language": lang, "name": n} for i, lang, n in _FALLBACK_EDITIONS
        ]
    editions.sort(key=lambda e: (e["language"] != "en", e["language"], e["name"]))
    save_cache("editions", {"editions": editions})
    return editions


def surah_names(surah: int) -> tuple[str, str]:
    """``(arabic_name, english_name)`` of a surah (offline when cached)."""
    index = load_cache("quran-index") or {}  # never hits the network
    info = index.get(str(surah), {})
    ar, en = info.get("name", ""), info.get("english_name", "")
    if not ar:
        try:
            from qvp.quran.api import _pyquran_get_sura_name

            ar = _pyquran_get_sura_name(surah)
        except Exception:
            ar = ""
    return ar, en
