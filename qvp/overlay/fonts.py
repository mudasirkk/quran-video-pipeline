"""
Font catalog: free (SIL OFL) fonts downloaded on demand, plus your own.

A style names a font either by catalog name ("Amiri Quran", "Inter") or by
a path to any ``.ttf`` / ``.otf``.  Catalog fonts are fetched from the
google/fonts repository the first time they are used and kept in
``fonts/`` (``QVP_FONTS_DIR`` overrides); custom fonts added through the
style editor land in ``fonts/custom/``.

Translations in other scripts get a matching Noto font automatically
(:func:`font_for_text`), so an Urdu or Bengali line never renders as boxes.
"""

from __future__ import annotations

import os
import shutil
import unicodedata

_GF = "https://raw.githubusercontent.com/google/fonts/main/ofl"

# name -> (repo path, local file, script, role)
CATALOG: dict[str, tuple[str, str, str]] = {
    # Arabic (Quran text)
    "Amiri": ("amiri/Amiri-Regular.ttf", "Amiri-Regular.ttf", "arabic"),
    "Amiri Quran": (
        "amiriquran/AmiriQuran-Regular.ttf",
        "AmiriQuran-Regular.ttf",
        "arabic",
    ),
    "Scheherazade New": (
        "scheherazadenew/ScheherazadeNew-Regular.ttf",
        "ScheherazadeNew-Regular.ttf",
        "arabic",
    ),
    "Noto Naskh Arabic": (
        "notonaskharabic/NotoNaskhArabic%5Bwght%5D.ttf",
        "NotoNaskhArabic.ttf",
        "arabic",
    ),
    "Noto Kufi Arabic": (
        "notokufiarabic/NotoKufiArabic%5Bwght%5D.ttf",
        "NotoKufiArabic.ttf",
        "arabic",
    ),
    "Reem Kufi": ("reemkufi/ReemKufi%5Bwght%5D.ttf", "ReemKufi.ttf", "arabic"),
    "Lateef": ("lateef/Lateef-Regular.ttf", "Lateef-Regular.ttf", "arabic"),
    "El Messiri": ("elmessiri/ElMessiri%5Bwght%5D.ttf", "ElMessiri.ttf", "arabic"),
    "Aref Ruqaa": (
        "arefruqaa/ArefRuqaa-Regular.ttf",
        "ArefRuqaa-Regular.ttf",
        "arabic",
    ),
    # Latin (translations / labels)
    "Inter": ("inter/Inter%5Bopsz,wght%5D.ttf", "Inter.ttf", "latin"),
    "Noto Sans": ("notosans/NotoSans%5Bwdth,wght%5D.ttf", "NotoSans.ttf", "latin"),
    "Noto Serif": ("notoserif/NotoSerif%5Bwdth,wght%5D.ttf", "NotoSerif.ttf", "latin"),
    "Lora": ("lora/Lora%5Bwght%5D.ttf", "Lora.ttf", "latin"),
    "Playfair Display": (
        "playfairdisplay/PlayfairDisplay%5Bwght%5D.ttf",
        "PlayfairDisplay.ttf",
        "latin",
    ),
    "Montserrat": ("montserrat/Montserrat%5Bwght%5D.ttf", "Montserrat.ttf", "latin"),
    # Other scripts (picked automatically for translations)
    "Noto Sans Bengali": (
        "notosansbengali/NotoSansBengali%5Bwdth,wght%5D.ttf",
        "NotoSansBengali.ttf",
        "bengali",
    ),
    "Noto Sans Devanagari": (
        "notosansdevanagari/NotoSansDevanagari%5Bwdth,wght%5D.ttf",
        "NotoSansDevanagari.ttf",
        "devanagari",
    ),
    "Noto Sans Tamil": (
        "notosanstamil/NotoSansTamil%5Bwdth,wght%5D.ttf",
        "NotoSansTamil.ttf",
        "tamil",
    ),
    "Noto Sans Malayalam": (
        "notosansmalayalam/NotoSansMalayalam%5Bwdth,wght%5D.ttf",
        "NotoSansMalayalam.ttf",
        "malayalam",
    ),
    "Noto Sans Thai": (
        "notosansthai/NotoSansThai%5Bwdth,wght%5D.ttf",
        "NotoSansThai.ttf",
        "thai",
    ),
    "Noto Sans SC": ("notosanssc/NotoSansSC%5Bwght%5D.ttf", "NotoSansSC.ttf", "cjk"),
    "Noto Sans KR": ("notosanskr/NotoSansKR%5Bwght%5D.ttf", "NotoSansKR.ttf", "korean"),
    "Noto Sans JP": (
        "notosansjp/NotoSansJP%5Bwght%5D.ttf",
        "NotoSansJP.ttf",
        "japanese",
    ),
}

# Default font per script when the style leaves it on "auto".
SCRIPT_DEFAULTS = {
    "arabic": "Amiri",
    "latin": "Noto Sans",
    "bengali": "Noto Sans Bengali",
    "devanagari": "Noto Sans Devanagari",
    "tamil": "Noto Sans Tamil",
    "malayalam": "Noto Sans Malayalam",
    "thai": "Noto Sans Thai",
    "cjk": "Noto Sans SC",
    "korean": "Noto Sans KR",
    "japanese": "Noto Sans JP",
}

FONT_EXTS = (".ttf", ".otf")


def fonts_dir() -> str:
    d = os.environ.get("QVP_FONTS_DIR") or os.path.join(
        os.path.dirname(__file__), "..", "..", "fonts"
    )
    return os.path.abspath(d)


def custom_dir() -> str:
    return os.path.join(fonts_dir(), "custom")


def _catalog_key(name: str) -> str | None:
    low = name.strip().lower()
    for key in CATALOG:
        if key.lower() == low:
            return key
    return None


def ensure_font(name: str, *, timeout: float = 60) -> str:
    """Local path of catalog font *name*, downloading it on first use."""
    key = _catalog_key(name)
    if key is None:
        raise ValueError(f"unknown font {name!r}")
    repo_path, filename, _ = CATALOG[key]
    path = os.path.join(fonts_dir(), filename)
    if os.path.isfile(path) and os.path.getsize(path) > 0:
        return path
    import requests

    os.makedirs(fonts_dir(), exist_ok=True)
    print(f"  Downloading font {key} ...")
    resp = requests.get(f"{_GF}/{repo_path}", timeout=timeout)
    resp.raise_for_status()
    tmp = path + ".part"
    with open(tmp, "wb") as f:
        f.write(resp.content)
    _check_font(tmp)
    os.replace(tmp, path)
    return path


def _check_font(path: str) -> None:
    from PIL import ImageFont

    try:
        ImageFont.truetype(path, 24)
    except OSError as exc:
        raise ValueError(f"not a usable font file: {os.path.basename(path)}") from exc


def resolve_font(spec: str | None, *, script: str = "arabic") -> str | None:
    """Turn a style's font setting into a file path.

    ``""`` / ``None`` / ``"auto"`` -> ``None`` (the renderer auto-discovers);
    an existing file path -> itself; a catalog name -> downloaded file; the
    name of a font in ``fonts/custom/`` -> that file.
    """
    if not spec or spec.strip().lower() == "auto":
        return None
    if os.path.isfile(spec):
        return os.path.abspath(spec)
    if _catalog_key(spec):
        return ensure_font(spec)
    for f in _custom_files():
        if os.path.splitext(f)[0].lower() == spec.strip().lower():
            return os.path.join(custom_dir(), f)
    raise ValueError(f"font not found: {spec!r} (use a catalog name or a file path)")


def _custom_files() -> list[str]:
    d = custom_dir()
    if not os.path.isdir(d):
        return []
    return sorted(f for f in os.listdir(d) if f.lower().endswith(FONT_EXTS))


def add_custom_font(src: str, filename: str | None = None) -> str:
    """Copy a font file into ``fonts/custom/``; returns its name."""
    filename = os.path.basename(filename or src)
    if not filename.lower().endswith(FONT_EXTS):
        raise ValueError("fonts must be .ttf or .otf")
    _check_font(src)
    os.makedirs(custom_dir(), exist_ok=True)
    dst = os.path.join(custom_dir(), filename)
    if os.path.abspath(src) != os.path.abspath(dst):
        shutil.copyfile(src, dst)
    return os.path.splitext(filename)[0]


def list_fonts() -> list[dict]:
    """Catalog + custom fonts: ``{name, script, installed, custom}``."""
    out = []
    for name, (_, filename, script) in CATALOG.items():
        installed = os.path.isfile(os.path.join(fonts_dir(), filename))
        out.append(
            {"name": name, "script": script, "installed": installed, "custom": False}
        )
    for f in _custom_files():
        out.append(
            {
                "name": os.path.splitext(f)[0],
                "script": "any",
                "installed": True,
                "custom": True,
            }
        )
    return out


# ---- Script detection for translation lines ----------------------------

_SCRIPT_RANGES = [
    ("arabic", 0x0600, 0x06FF),
    ("arabic", 0x0750, 0x077F),
    ("arabic", 0xFB50, 0xFEFF),
    ("devanagari", 0x0900, 0x097F),
    ("bengali", 0x0980, 0x09FF),
    ("tamil", 0x0B80, 0x0BFF),
    ("malayalam", 0x0D00, 0x0D7F),
    ("thai", 0x0E00, 0x0E7F),
    ("korean", 0xAC00, 0xD7AF),
    ("japanese", 0x3040, 0x30FF),
    ("cjk", 0x4E00, 0x9FFF),
]


def text_script(text: str) -> str:
    """Dominant script of *text* (``latin`` covers Latin/Cyrillic/Greek)."""
    counts: dict[str, int] = {}
    for ch in text:
        if not unicodedata.category(ch).startswith("L"):
            continue
        cp = ord(ch)
        script = next((s for s, lo, hi in _SCRIPT_RANGES if lo <= cp <= hi), "latin")
        counts[script] = counts.get(script, 0) + 1
    if not counts:
        return "latin"
    if counts.get("japanese"):
        return "japanese"  # kana + kanji -> Japanese, not Chinese
    return max(counts, key=counts.get)


def font_for_text(
    text: str, latin_font: str | None, arabic_font: str | None
) -> str | None:
    """Font file for a translation line in whatever script it is written in.

    The style's own font is used when it has every glyph the line needs
    (Urdu letters such as ٹ ڈ ے are missing from many Quran fonts); else
    the script's Noto font.
    """
    from qvp.overlay.textshape import has_glyphs

    script = text_script(text)
    preferred = {"latin": latin_font, "arabic": arabic_font}.get(script)
    if preferred and has_glyphs(text, preferred):
        return preferred
    fallback = SCRIPT_DEFAULTS["arabic" if script == "arabic" else script]
    if script == "arabic":
        fallback = "Noto Naskh Arabic"
    try:
        return ensure_font(fallback)
    except Exception:
        return preferred or latin_font
