"""
Quran Data: API Client

Fetches Quran text from the Al Quran Cloud API and falls back to the
local PyQuran package when the network is unavailable.

Primary API:  http://api.alquran.cloud/v1/
Editions used:
  - ``quran-uthmani``  — Arabic with full Uthmani diacritics
  - ``en.sahih``       — Sahih International English translation

All fetched data is cached locally via :mod:`qvp.quran.cache` so the
pipeline works fully offline after the first run.
"""

from __future__ import annotations

import logging

import requests

from qvp.quran.cache import cache_exists, load_cache, save_cache

logger = logging.getLogger(__name__)

API_BASE = "http://api.alquran.cloud/v1"
_REQUEST_TIMEOUT = 30  # seconds


# ── Raw API helpers ───────────────────────────────────────────────────


def _fetch_edition(edition: str) -> dict | None:
    """Fetch a full Quran edition from the API.

    Returns the parsed JSON response, or *None* on failure.
    """
    url = f"{API_BASE}/quran/{edition}"
    try:
        resp = requests.get(url, timeout=_REQUEST_TIMEOUT)
        resp.raise_for_status()
        data = resp.json()
        if data.get("code") == 200:
            return data
        logger.warning("API returned unexpected code: %s", data.get("code"))
        return None
    except requests.RequestException as exc:
        logger.warning("API fetch failed for %s: %s", edition, exc)
        return None


def is_online() -> bool:
    """Return *True* if the Al Quran Cloud API is reachable."""
    try:
        resp = requests.get(
            f"{API_BASE}/surah/1/quran-uthmani",
            timeout=5,
        )
        return resp.status_code == 200
    except requests.RequestException:
        return False


# ── Cached fetchers ───────────────────────────────────────────────────


def fetch_quran_uthmani() -> dict | None:
    """Fetch (or load from cache) the full Uthmani-script Quran.

    Returns:
        API response dict with ``data.surahs`` list, or *None*.
    """
    cache_key = "quran-uthmani"
    cached = load_cache(cache_key)
    if cached is not None:
        return cached

    logger.info("Downloading Quran (Uthmani) from API…")
    data = _fetch_edition("quran-uthmani")
    if data is not None:
        save_cache(cache_key, data)
    return data


def fetch_english_translation() -> dict | None:
    """Fetch (or load from cache) the Sahih International translation.

    Returns:
        API response dict with ``data.surahs`` list, or *None*.
    """
    cache_key = "en-sahih"
    cached = load_cache(cache_key)
    if cached is not None:
        return cached

    logger.info("Downloading English translation from API…")
    data = _fetch_edition("en.sahih")
    if data is not None:
        save_cache(cache_key, data)
    return data


# ── PyQuran fallback ──────────────────────────────────────────────────


def _pyquran_get_verse(surah: int, ayah: int) -> str:
    """Get a single verse via PyQuran (offline fallback)."""
    import pyquran as pq

    return pq.quran.get_verse(surah, ayah)


def _pyquran_get_sura(surah: int) -> list[str]:
    """Get all verses in a surah via PyQuran."""
    import pyquran as pq

    return pq.quran.get_sura(surah)


def _pyquran_get_sura_name(surah: int) -> str:
    """Get the Arabic name of a surah via PyQuran."""
    import pyquran as pq

    return pq.quran.get_sura_name(surah)


# ── Index building ────────────────────────────────────────────────────


def _build_index(api_data: dict) -> dict:
    """Build a fast-lookup index from a raw API response.

    Returns:
        ``{surah_num_str: {name, english_name, ayah_count,
        ayahs: {ayah_num_str: text}}}``
    """
    index: dict = {}
    for surah in api_data.get("data", {}).get("surahs", []):
        s_num = str(surah["number"])
        ayahs_map: dict[str, str] = {}
        for a in surah.get("ayahs", []):
            ayahs_map[str(a["numberInSurah"])] = a["text"]
        index[s_num] = {
            "name": surah.get("name", ""),
            "english_name": surah.get("englishName", ""),
            "ayah_count": surah.get("numberOfAyahs", len(ayahs_map)),
            "ayahs": ayahs_map,
        }
    return index


def _get_index() -> dict | None:
    """Return the Uthmani index, building it on first call."""
    cached = load_cache("quran-index")
    if cached is not None:
        return cached

    api_data = fetch_quran_uthmani()
    if api_data is None:
        return None

    index = _build_index(api_data)
    save_cache("quran-index", index)
    return index


# ── Public lookup API ─────────────────────────────────────────────────


def get_ayah(surah: int, ayah: int) -> str:
    """Get the Arabic text of a single ayah (with full diacritics).

    Tries the cached API index first, then falls back to PyQuran.

    Args:
        surah: 1-based surah number (1–114).
        ayah: 1-based ayah number.

    Returns:
        Ayah text string.
    """
    index = _get_index()
    if index is not None:
        surah_data = index.get(str(surah))
        if surah_data:
            text = surah_data["ayahs"].get(str(ayah))
            if text is not None:
                return text

    return _pyquran_get_verse(surah, ayah)


def get_surah_ayahs(surah: int) -> list[str]:
    """Get all ayah texts in a surah (0-indexed: index 0 = ayah 1).

    Args:
        surah: 1-based surah number.

    Returns:
        List of ayah strings.
    """
    index = _get_index()
    if index is not None:
        surah_data = index.get(str(surah))
        if surah_data:
            count = surah_data["ayah_count"]
            return [
                surah_data["ayahs"].get(str(i), "")
                for i in range(1, count + 1)
            ]

    return _pyquran_get_sura(surah)


def get_surah_name(surah: int) -> str:
    """Get the Arabic name of a surah (e.g. ``"الفاتحة"``)."""
    index = _get_index()
    if index is not None:
        surah_data = index.get(str(surah))
        if surah_data:
            return surah_data.get("name", "")

    return _pyquran_get_sura_name(surah)


def get_ayah_count(surah: int) -> int:
    """Return the number of ayahs in a surah."""
    index = _get_index()
    if index is not None:
        surah_data = index.get(str(surah))
        if surah_data:
            return surah_data["ayah_count"]

    return len(_pyquran_get_sura(surah))


def get_english(surah: int, ayah: int) -> str:
    """Get the English translation of an ayah (Sahih International).

    Returns an empty string if the translation is unavailable.
    """
    # Build / load translation index
    tr_index = load_cache("en-sahih-index")
    if tr_index is None:
        api_data = fetch_english_translation()
        if api_data is not None:
            tr_index = _build_index(api_data)
            save_cache("en-sahih-index", tr_index)

    if tr_index is not None:
        surah_data = tr_index.get(str(surah))
        if surah_data:
            return surah_data["ayahs"].get(str(ayah), "")

    return ""


def initialize() -> None:
    """Pre-fetch and cache Quran data.

    Called once at pipeline startup to ensure all data is available
    for offline use.
    """
    if not cache_exists("quran-uthmani"):
        print("  Downloading Quran text (Uthmani)...")
        fetch_quran_uthmani()

    if not cache_exists("quran-index"):
        print("  Building Quran index...")
        _get_index()

    if not cache_exists("en-sahih"):
        print("  Downloading English translation...")
        fetch_english_translation()
