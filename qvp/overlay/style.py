"""
Visual style for the ayah video: one JSON-serializable description of how
the text looks and what (if anything) sits behind it.

A :class:`Style` is what the style editor edits, what named presets store and
what ``--style style.json`` loads.  It is deliberately friendly to hand-edit
(hex colours, font names, aspect strings); :func:`to_render_options` turns it
into the renderer's :class:`~qvp.overlay.render.RenderOptions`.

Transparent stays the default: with ``background.kind == "none"`` the output
is the true-alpha overlay (``.mov`` / ``.webm``); any other background
produces an opaque H.264 ``.mp4`` (see :mod:`qvp.overlay.backgrounds`).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields

# Canvas sizes per aspect ratio (short side 1080).
ASPECTS: dict[str, tuple[int, int]] = {
    "16:9": (1920, 1080),
    "9:16": (1080, 1920),
    "1:1": (1080, 1080),
    "4:5": (1080, 1350),
}
POSITIONS = ("center", "lower", "top")
AYAH_MARKERS = ("label", "inline", "none")  # "2:255" above / ﴿٢٥٥﴾ / off
BACKGROUND_KINDS = ("none", "color", "gradient", "image", "video", "builtin")

DEFAULT_TRANSLATION = "en.sahih"


@dataclass
class Background:
    """What sits behind the text.

    ``kind`` / ``value``:
      * ``none``     -- transparent overlay (default)
      * ``color``    -- ``"#0b1a2a"``
      * ``gradient`` -- ``"#0b1a2a,#3a2a10"`` (top to bottom)
      * ``image``    -- path to a picture (scaled to cover)
      * ``video``    -- path to a clip (looped, scaled to cover)
      * ``builtin``  -- name of a generated background (``night-sky`` ...)
    """

    kind: str = "none"
    value: str = ""
    dim: float = 0.0  # 0..0.9 darkening, keeps text readable
    blur: float = 0.0  # gaussian sigma in px
    zoom: bool = False  # slow Ken Burns push-in/out (images)

    @property
    def enabled(self) -> bool:
        return self.kind != "none"


@dataclass
class Style:
    """Everything visual about the output video."""

    # Canvas & layout
    aspect: str = "16:9"
    position: str = "center"
    # Arabic text
    arabic_font: str = ""  # catalog name or file path; "" = auto
    arabic_size: int = 72
    arabic_color: str = "#e8d5a3"
    # Translations (alquran.cloud edition ids, shown in this order)
    translations: list[str] = field(default_factory=lambda: [DEFAULT_TRANSLATION])
    transliteration: bool = False
    translation_font: str = ""  # Latin-script lines; "" = auto
    translation_size: int = 30
    translation_color: str = "#d2dceb"
    # Effects
    shadow: bool = True
    outline_width: int = 0
    outline_color: str = "#000000"
    glow: int = 0  # blur radius of a soft glow behind the text (px)
    glow_color: str = "#f5d48a"
    # Panel behind the text block
    panel: bool = False
    panel_color: str = "#000000"
    panel_opacity: float = 0.45
    panel_radius: int = 24
    # Labels
    surah_header: bool = False
    ayah_marker: str = "label"
    # Timing
    fade_ms: int = 350
    # Background
    background: Background = field(default_factory=Background)

    # ---- (de)serialization --------------------------------------------

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict | None) -> Style:
        """Build a style, ignoring unknown keys and validating enums."""
        data = dict(data or {})
        bg = data.pop("background", None)
        known = {f.name for f in fields(cls)}
        style = cls(**{k: v for k, v in data.items() if k in known})
        if isinstance(bg, dict):
            bg_known = {f.name for f in fields(Background)}
            style.background = Background(
                **{k: v for k, v in bg.items() if k in bg_known}
            )
        elif isinstance(bg, str):
            style.background = parse_background(bg)
        style.validate()
        return style

    def validate(self) -> None:
        if self.aspect not in ASPECTS:
            raise ValueError(f"aspect must be one of {', '.join(ASPECTS)}")
        if self.position not in POSITIONS:
            raise ValueError(f"position must be one of {', '.join(POSITIONS)}")
        if self.ayah_marker not in AYAH_MARKERS:
            raise ValueError(f"ayah_marker must be one of {', '.join(AYAH_MARKERS)}")
        if self.background.kind not in BACKGROUND_KINDS:
            raise ValueError(
                f"background kind must be one of {', '.join(BACKGROUND_KINDS)}"
            )
        if isinstance(self.translations, str):
            self.translations = [
                t.strip() for t in self.translations.split(",") if t.strip()
            ]
        for name in (
            "arabic_color",
            "translation_color",
            "outline_color",
            "glow_color",
            "panel_color",
        ):
            hex_to_rgb(getattr(self, name))  # raises on a bad colour
        self.background.dim = max(0.0, min(0.9, float(self.background.dim)))
        self.background.blur = max(0.0, float(self.background.blur))
        self.panel_opacity = max(0.0, min(1.0, float(self.panel_opacity)))

    @property
    def size(self) -> tuple[int, int]:
        return ASPECTS[self.aspect]

    @property
    def output_ext(self) -> str:
        """Default container: alpha ``.mov`` without background, else ``.mp4``."""
        return ".mp4" if self.background.enabled else ".mov"


def parse_background(spec: str) -> Background:
    """Parse a CLI shortcut into a :class:`Background`.

    ``none`` | ``#hex`` | ``#hex,#hex`` | ``builtin:night-sky`` |
    ``kind:value`` | a path to an image or video file.
    """
    import os

    spec = (spec or "").strip()
    if not spec or spec == "none":
        return Background()
    if spec.startswith("#"):
        kind = "gradient" if "," in spec else "color"
        return Background(kind=kind, value=spec)
    head, sep, rest = spec.partition(":")
    if sep and head in BACKGROUND_KINDS and not os.path.exists(spec):
        return Background(kind=head, value=rest)
    ext = os.path.splitext(spec)[1].lower()
    kind = "video" if ext in VIDEO_EXTS else "image"
    return Background(kind=kind, value=spec)


VIDEO_EXTS = {".mp4", ".mov", ".webm", ".mkv", ".avi", ".m4v", ".gif"}


def hex_to_rgb(value: str) -> tuple[int, int, int]:
    v = (value or "").strip().lstrip("#")
    if len(v) == 3:
        v = "".join(c * 2 for c in v)
    if len(v) != 6:
        raise ValueError(f"not a hex colour: {value!r}")
    try:
        return int(v[0:2], 16), int(v[2:4], 16), int(v[4:6], 16)
    except ValueError as exc:
        raise ValueError(f"not a hex colour: {value!r}") from exc


def load_style(path: str) -> Style:
    with open(path, encoding="utf-8") as f:
        return Style.from_dict(json.load(f))


def save_style(style: Style, path: str) -> str:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(style.to_dict(), f, ensure_ascii=False, indent=2)
    return path


def to_render_options(style: Style):
    """The renderer's options for *style* (fonts resolved to files)."""
    from qvp.overlay.fonts import resolve_font
    from qvp.overlay.render import RenderOptions

    width, height = style.size
    # Sizes are authored for a 1080-px short side; narrow canvases (9:16)
    # wrap more instead of shrinking the type.
    block_h = {"center": 0.9, "lower": 0.42, "top": 0.42}[style.position]
    return RenderOptions(
        width=width,
        height=height,
        arabic_size=int(style.arabic_size),
        translation_size=int(style.translation_size),
        arabic_color=hex_to_rgb(style.arabic_color),
        translation_color=hex_to_rgb(style.translation_color),
        shadow=bool(style.shadow),
        show_translation=bool(style.translations or style.transliteration),
        show_ayah_number=style.ayah_marker == "label",
        font_path=resolve_font(style.arabic_font, script="arabic"),
        translation_font_path=resolve_font(style.translation_font, script="latin"),
        fade_ms=int(style.fade_ms),
        position=style.position,
        max_block_height=block_h,
        max_arabic_lines=4 if style.position == "center" else 3,
        outline_width=int(style.outline_width),
        outline_color=hex_to_rgb(style.outline_color),
        glow=int(style.glow),
        glow_color=hex_to_rgb(style.glow_color),
        panel=bool(style.panel),
        panel_color=hex_to_rgb(style.panel_color),
        panel_opacity=float(style.panel_opacity),
        panel_radius=int(style.panel_radius),
        surah_header=bool(style.surah_header),
        inline_ayah_marker=style.ayah_marker == "inline",
    )


def translation_editions(style: Style) -> list[str]:
    """Editions to fetch, in display order (transliteration last)."""
    eds = list(style.translations)
    if style.transliteration and "en.transliteration" not in eds:
        eds.append("en.transliteration")
    return eds
