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
# "2:255" above / ﴿٢٥٥﴾ after the last word / ۝ medallion after it / off
AYAH_MARKERS = ("label", "inline", "medallion", "none")
BACKGROUND_KINDS = ("none", "color", "gradient", "image", "video", "builtin")
LAYOUT_MODES = ("auto", "custom")
ALIGNS = ("left", "center", "right")
VALIGNS = ("top", "middle", "bottom")

DEFAULT_TRANSLATION = "en.sahih"
_MIN_BOX = 0.03  # smallest box side, as a fraction of the canvas


@dataclass
class Element:
    """One text element: where it sits (custom layout) and how it looks.

    ``x``/``y``/``w``/``h`` are the element's box as fractions of the canvas
    (top-left origin); they are only used with ``layout_mode == "custom"``,
    where text shrinks to fit inside its box -- so no ayah, however long, can
    push one element into another.  ``size`` (px, authored for a 1080-px
    short side) and ``color`` override the style-wide values; ``0`` / ``""``
    inherit them.
    """

    x: float | None = None  # None: no box yet (only style overrides)
    y: float | None = None
    w: float | None = None
    h: float | None = None
    size: int = 0
    color: str = ""
    align: str = "center"
    valign: str = "middle"

    @property
    def has_box(self) -> bool:
        return None not in (self.x, self.y, self.w, self.h)

    def validate(self) -> None:
        if self.align not in ALIGNS:
            raise ValueError(f"align must be one of {', '.join(ALIGNS)}")
        if self.valign not in VALIGNS:
            raise ValueError(f"valign must be one of {', '.join(VALIGNS)}")
        if self.color:
            hex_to_rgb(self.color)
        self.size = max(0, int(self.size or 0))
        if not self.has_box:
            self.x = self.y = self.w = self.h = None
            return
        self.w = min(1.0, max(_MIN_BOX, float(self.w)))
        self.h = min(1.0, max(_MIN_BOX, float(self.h)))
        self.x = min(1.0 - self.w, max(0.0, float(self.x)))
        self.y = min(1.0 - self.h, max(0.0, float(self.y)))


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
    # Opt-in: light up each word as it is recited
    word_highlight: bool = False
    highlight_color: str = "#ffd166"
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
    # Layout: "auto" stacks the elements at ``position``; "custom" places
    # each element in its own box (``elements[key]``, dragged in the editor).
    layout_mode: str = "auto"
    group_translations: bool = False  # one box for all translations
    elements: dict[str, Element] = field(default_factory=dict)

    # ---- (de)serialization --------------------------------------------

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict | None) -> Style:
        """Build a style, ignoring unknown keys and validating enums."""
        data = dict(data or {})
        bg = data.pop("background", None)
        els = data.pop("elements", None) or {}
        known = {f.name for f in fields(cls)}
        style = cls(**{k: v for k, v in data.items() if k in known})
        el_known = {f.name for f in fields(Element)}
        style.elements = {
            str(k): v
            if isinstance(v, Element)
            else Element(**{a: b for a, b in (v or {}).items() if a in el_known})
            for k, v in els.items()
        }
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
        if self.layout_mode not in LAYOUT_MODES:
            raise ValueError(f"layout_mode must be one of {', '.join(LAYOUT_MODES)}")
        for el in self.elements.values():
            el.validate()
        self.arabic_size = max(12, int(self.arabic_size))
        self.translation_size = max(10, int(self.translation_size))
        self.outline_width = max(0, int(self.outline_width))
        self.glow = max(0, int(self.glow))
        self.fade_ms = max(0, int(self.fade_ms))
        if isinstance(self.translations, str):
            self.translations = [
                t.strip() for t in self.translations.split(",") if t.strip()
            ]
        for name in (
            "arabic_color",
            "translation_color",
            "outline_color",
            "glow_color",
            "highlight_color",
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

    def element_keys(self) -> list[str]:
        """The visible text elements, top to bottom in the auto layout.

        ``header``, ``number`` (the "2:255" label), ``arabic``, then either
        ``translations`` (grouped) or one ``tr:<edition>`` per translation.
        """
        keys = []
        if self.surah_header:
            keys.append("header")
        if self.ayah_marker == "label":
            keys.append("number")
        keys.append("arabic")
        eds = translation_editions(self)
        if eds:
            if self.group_translations:
                keys.append("translations")
            else:
                keys += [f"tr:{e}" for e in eds]
        return keys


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
    from qvp.overlay.render import ElementSpec, RenderOptions

    width, height = style.size
    # Sizes are authored for a 1080-px short side; narrow canvases (9:16)
    # wrap more instead of shrinking the type.
    block_h = {"center": 0.9, "lower": 0.5, "top": 0.5}[style.position]
    specs = []
    defaults = default_elements(style) if style.layout_mode == "custom" else {}
    for key in style.element_keys():
        el = style.elements.get(key) or Element()
        box = None
        if style.layout_mode == "custom":
            src = el if el.has_box else defaults.get(key, Element(0.07, 0.1, 0.86, 0.3))
            box = (src.x, src.y, src.w, src.h)
        specs.append(
            ElementSpec(
                key=key,
                box=box,
                size=int(el.size),
                color=hex_to_rgb(el.color) if el.color else None,
                align=el.align,
                valign=el.valign,
            )
        )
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
        elements=tuple(specs),
        medallion_marker=style.ayah_marker == "medallion",
        outline_width=int(style.outline_width),
        outline_color=hex_to_rgb(style.outline_color),
        glow=int(style.glow),
        glow_color=hex_to_rgb(style.glow_color),
        word_highlight=bool(style.word_highlight),
        highlight_color=hex_to_rgb(style.highlight_color),
        panel=bool(style.panel),
        panel_color=hex_to_rgb(style.panel_color),
        panel_opacity=float(style.panel_opacity),
        panel_radius=int(style.panel_radius),
        surah_header=bool(style.surah_header),
        inline_ayah_marker=style.ayah_marker == "inline",
    )


def default_elements(style: Style) -> dict[str, Element]:
    """Boxes approximating the auto layout, for switching to custom layout.

    The editor refines this from the real rendered layout of the longest
    preview ayah; this is the fallback (and the box for an element that was
    added after the layout became custom).
    """
    top, bottom = {"center": (0.06, 0.94), "top": (0.05, 0.55), "lower": (0.45, 0.95)}[
        style.position
    ]
    keys = style.element_keys()
    weights = {"header": 0.09, "number": 0.06, "arabic": 0.5}
    tr_keys = [k for k in keys if k == "translations" or k.startswith("tr:")]
    if not tr_keys:
        weights["arabic"] = 0.85
    for k in tr_keys:
        weights[k] = 0.35 / len(tr_keys)
    total = sum(weights[k] for k in keys)
    out, y = {}, top
    for k in keys:
        h = (bottom - top) * weights[k] / total
        valign = (
            "bottom"
            if k in ("header", "number")
            else "top"
            if k in tr_keys
            else "middle"
        )
        out[k] = Element(x=0.07, y=round(y, 4), w=0.86, h=round(h, 4), valign=valign)
        y += h
    return out


def translation_editions(style: Style) -> list[str]:
    """Editions to fetch, in display order (transliteration last)."""
    eds = list(style.translations)
    if style.transliteration and "en.transliteration" not in eds:
        eds.append("en.transliteration")
    return eds
