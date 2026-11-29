"""
Stock backgrounds from Pexels and Pixabay (free API keys).

Set ``PEXELS_API_KEY`` and/or ``PIXABAY_API_KEY`` (or pass ``keys=``) to
search photos and videos.  Results are normalised to one shape; downloading
one saves the file under ``~/.qvp/backgrounds/stock/`` together with a
``.json`` sidecar holding the author, source page and licence, so credit can
be given in a video description.

Both licences allow free use in videos without attribution (attribution is
appreciated); they forbid reselling the media unaltered.  The sidecar keeps
the details either way.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass

PEXELS = "pexels"
PIXABAY = "pixabay"
PROVIDERS = (PEXELS, PIXABAY)

_LICENSES = {
    PEXELS: "Pexels License (https://www.pexels.com/license/)",
    PIXABAY: "Pixabay Content License (https://pixabay.com/service/license-summary/)",
}
_TIMEOUT = 20


@dataclass
class StockItem:
    provider: str
    id: str
    kind: str  # "image" | "video"
    thumb: str
    url: str  # file to download
    width: int
    height: int
    author: str
    page_url: str
    duration: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


def api_keys(keys: dict | None = None) -> dict[str, str]:
    keys = dict(keys or {})
    keys.setdefault(PEXELS, os.environ.get("PEXELS_API_KEY", ""))
    keys.setdefault(PIXABAY, os.environ.get("PIXABAY_API_KEY", ""))
    return {k: v for k, v in keys.items() if v}


def available_providers(keys: dict | None = None) -> list[str]:
    return [p for p in PROVIDERS if p in api_keys(keys)]


def search(
    query: str,
    kind: str = "image",
    *,
    providers: list[str] | None = None,
    keys: dict | None = None,
    per_page: int = 15,
    orientation: str = "landscape",
    session=None,
) -> list[StockItem]:
    """Search the configured providers; results interleaved by provider."""
    import requests

    session = session or requests
    keys = api_keys(keys)
    providers = [p for p in (providers or PROVIDERS) if p in keys]
    if not providers:
        raise RuntimeError(
            "No stock API key: set PEXELS_API_KEY or PIXABAY_API_KEY "
            "(both free) to search stock backgrounds."
        )
    per_provider = []
    for p in providers:
        fn = _pexels if p == PEXELS else _pixabay
        per_provider.append(fn(session, keys[p], query, kind, per_page, orientation))
    out: list[StockItem] = []
    for i in range(max((len(r) for r in per_provider), default=0)):
        out += [r[i] for r in per_provider if i < len(r)]
    return out


def _pexels(session, key, query, kind, per_page, orientation) -> list[StockItem]:
    headers = {"Authorization": key}
    params = {"query": query, "per_page": per_page, "orientation": orientation}
    if kind == "video":
        r = session.get(
            "https://api.pexels.com/videos/search",
            headers=headers,
            params=params,
            timeout=_TIMEOUT,
        )
        r.raise_for_status()
        items = []
        for v in r.json().get("videos", []):
            f = _best_video_file(v.get("video_files", []), "width", "height", "link")
            if not f:
                continue
            items.append(
                StockItem(
                    PEXELS,
                    str(v["id"]),
                    "video",
                    v.get("image", ""),
                    f["link"],
                    int(f.get("width") or v.get("width", 0)),
                    int(f.get("height") or v.get("height", 0)),
                    (v.get("user") or {}).get("name", ""),
                    v.get("url", ""),
                    float(v.get("duration", 0)),
                )
            )
        return items
    r = session.get(
        "https://api.pexels.com/v1/search",
        headers=headers,
        params=params,
        timeout=_TIMEOUT,
    )
    r.raise_for_status()
    return [
        StockItem(
            PEXELS,
            str(p["id"]),
            "image",
            p["src"].get("medium", ""),
            p["src"].get("large2x") or p["src"].get("original", ""),
            int(p.get("width", 0)),
            int(p.get("height", 0)),
            p.get("photographer", ""),
            p.get("url", ""),
        )
        for p in r.json().get("photos", [])
    ]


def _pixabay(session, key, query, kind, per_page, orientation) -> list[StockItem]:
    params = {
        "key": key,
        "q": query,
        "per_page": max(3, per_page),
        "safesearch": "true",
    }
    if kind == "video":
        r = session.get(
            "https://pixabay.com/api/videos/", params=params, timeout=_TIMEOUT
        )
        r.raise_for_status()
        items = []
        for v in r.json().get("hits", []):
            files = [dict(f, name=n) for n, f in (v.get("videos") or {}).items()]
            f = _best_video_file(files, "width", "height", "url")
            if not f:
                continue
            items.append(
                StockItem(
                    PIXABAY,
                    str(v["id"]),
                    "video",
                    f.get("thumbnail", ""),
                    f["url"],
                    int(f.get("width", 0)),
                    int(f.get("height", 0)),
                    v.get("user", ""),
                    v.get("pageURL", ""),
                    float(v.get("duration", 0)),
                )
            )
        return items
    params.update(
        {
            "image_type": "photo",
            "orientation": "horizontal" if orientation == "landscape" else "vertical",
        }
    )
    r = session.get("https://pixabay.com/api/", params=params, timeout=_TIMEOUT)
    r.raise_for_status()
    return [
        StockItem(
            PIXABAY,
            str(p["id"]),
            "image",
            p.get("webformatURL", ""),
            p.get("largeImageURL", ""),
            int(p.get("imageWidth", 0)),
            int(p.get("imageHeight", 0)),
            p.get("user", ""),
            p.get("pageURL", ""),
        )
        for p in r.json().get("hits", [])
    ]


def _best_video_file(files, wkey, hkey, urlkey, target_h: int = 1080):
    """The rendition closest to 1080p (prefer >= target, smallest such)."""
    files = [f for f in files if f.get(urlkey) and f.get(hkey)]
    if not files:
        return None
    big = [f for f in files if int(f[hkey]) >= target_h]
    if big:
        return min(big, key=lambda f: int(f[hkey]))
    return max(files, key=lambda f: int(f[hkey]))


def stock_dir() -> str:
    from qvp.overlay.backgrounds import backgrounds_dir

    return os.path.join(backgrounds_dir(), "stock")


def download(item: StockItem | dict, dest_dir: str | None = None, session=None) -> str:
    """Download *item*; returns the local file path (cached by id)."""
    import requests

    if isinstance(item, dict):
        item = StockItem(
            **{k: item[k] for k in StockItem.__dataclass_fields__ if k in item}
        )
    session = session or requests
    dest_dir = dest_dir or stock_dir()
    os.makedirs(dest_dir, exist_ok=True)
    ext = _ext_from_url(item.url, ".mp4" if item.kind == "video" else ".jpg")
    path = os.path.join(dest_dir, f"{item.provider}_{item.id}{ext}")
    if not (os.path.isfile(path) and os.path.getsize(path) > 0):
        r = session.get(item.url, stream=True, timeout=120)
        r.raise_for_status()
        tmp = path + ".part"
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(1 << 16):
                f.write(chunk)
        os.replace(tmp, path)
    meta = item.to_dict() | {"license": _LICENSES[item.provider], "file": path}
    with open(os.path.splitext(path)[0] + ".json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return path


def _ext_from_url(url: str, default: str) -> str:
    m = re.search(r"\.(jpe?g|png|webp|mp4|mov|webm)(?:\?|$)", url.lower())
    return f".{m.group(1)}" if m else default


def credits_for(path: str) -> str | None:
    """A one-line credit for a downloaded stock file, if it has a sidecar."""
    side = os.path.splitext(path)[0] + ".json"
    if not os.path.isfile(side):
        return None
    with open(side, encoding="utf-8") as f:
        m = json.load(f)
    who = m.get("author") or "unknown"
    return f"Background: {who} on {m['provider'].title()} ({m.get('page_url', '')})"
