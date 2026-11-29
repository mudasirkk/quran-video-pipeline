"""Style model, presets store, CLI style building, and font/script helpers."""

import argparse
import json

import pytest

from qvp.overlay.style import (
    Background,
    Style,
    hex_to_rgb,
    load_style,
    parse_background,
    save_style,
    translation_editions,
)


def test_style_round_trip(tmp_path):
    s = Style(
        aspect="9:16",
        translations=["en.sahih", "ur.jalandhry"],
        background=Background(kind="builtin", value="night-sky", dim=0.3),
    )
    path = save_style(s, str(tmp_path / "s.json"))
    back = load_style(path)
    assert back == s
    assert back.size == (1080, 1920)
    assert back.output_ext == ".mp4"
    assert Style().output_ext == ".mov"


def test_from_dict_ignores_unknown_and_validates():
    s = Style.from_dict(
        {"aspect": "1:1", "bogus": 1, "translations": "en.sahih, fr.hamidullah"}
    )
    assert s.aspect == "1:1" and s.translations == ["en.sahih", "fr.hamidullah"]
    with pytest.raises(ValueError):
        Style.from_dict({"aspect": "21:9"})
    with pytest.raises(ValueError):
        Style.from_dict({"arabic_color": "gold"})
    with pytest.raises(ValueError):
        Style.from_dict({"background": {"kind": "hologram"}})
    clamped = Style.from_dict(
        {"background": {"kind": "color", "value": "#000", "dim": 5}}
    )
    assert clamped.background.dim == 0.9


@pytest.mark.parametrize(
    "spec,kind,value",
    [
        ("none", "none", ""),
        ("#112233", "color", "#112233"),
        ("#112233,#445566", "gradient", "#112233,#445566"),
        ("builtin:geometric", "builtin", "geometric"),
        ("clip.mp4", "video", "clip.mp4"),
        ("photo.jpg", "image", "photo.jpg"),
    ],
)
def test_parse_background(spec, kind, value):
    bg = parse_background(spec)
    assert (bg.kind, bg.value) == (kind, value)


def test_hex_to_rgb():
    assert hex_to_rgb("#0a0B0c") == (10, 11, 12)
    assert hex_to_rgb("fff") == (255, 255, 255)


def test_translation_editions_adds_transliteration_last():
    s = Style(translations=["ur.jalandhry"], transliteration=True)
    assert translation_editions(s) == ["ur.jalandhry", "en.transliteration"]


def test_to_render_options_maps_layout(monkeypatch):
    import qvp.overlay.fonts as fonts
    from qvp.overlay.style import to_render_options

    monkeypatch.setattr(fonts, "resolve_font", lambda spec, script="arabic": None)
    o = to_render_options(
        Style(aspect="9:16", position="lower", ayah_marker="inline", panel=True)
    )
    assert (o.width, o.height) == (1080, 1920)
    assert o.position == "lower" and o.max_block_height < 0.5
    assert o.inline_ayah_marker and not o.show_ayah_number and o.panel
    none = to_render_options(Style(translations=[], ayah_marker="none"))
    assert not none.show_translation and not none.show_ayah_number


def test_presets_store(tmp_path, monkeypatch):
    from qvp.overlay import style_presets as sp

    monkeypatch.setenv("QVP_STYLE_PRESETS_FILE", str(tmp_path / "styles.json"))
    names = list(sp.list_styles())
    assert names[0] == "Transparent overlay" and "Night sky" in names
    for name in names:  # every built-in is a valid style
        assert isinstance(sp.get_style(name), Style)
    sp.save_style_preset("Mine", Style(aspect="1:1"))
    assert sp.get_style("Mine").aspect == "1:1"
    assert json.loads((tmp_path / "styles.json").read_text(encoding="utf-8"))
    with pytest.raises(ValueError):
        sp.save_style_preset("Night sky", Style())
    sp.delete_style_preset("Mine")
    assert sp.get_style("Mine") is None


def _cli_args(**kw):
    base = dict(
        style=None,
        style_preset=None,
        background=None,
        translation=None,
        transliteration=False,
        aspect=None,
        position=None,
        font=None,
        no_translation=False,
    )
    base.update(kw)
    return argparse.Namespace(**base)


def test_build_style_from_flags():
    from qvp.overlay.cli import _output_path, build_style

    assert build_style(_cli_args()) is None  # classic overlay
    s = build_style(
        _cli_args(
            background="builtin:emerald",
            translation="en.sahih,ur.jalandhry",
            aspect="9:16",
        )
    )
    assert s.background.kind == "builtin" and s.translations[1] == "ur.jalandhry"
    assert _output_path(None, False, s) == "overlay.mp4"
    assert _output_path(None, False, None) == "overlay.mov"
    assert _output_path("x.mov", True, None) == "x.webm"
    with pytest.raises(SystemExit):
        _output_path("x.mp4", False, None)
    p = build_style(_cli_args(style_preset="Night sky", no_translation=True))
    assert p.background.value == "night-sky" and p.translations == []
    with pytest.raises(SystemExit):
        build_style(_cli_args(style_preset="Nope"))


def test_text_script_detection():
    from qvp.overlay.fonts import text_script

    assert text_script("In the name of Allah") == "latin"
    assert text_script("Во имя Аллаха") == "latin"  # Cyrillic: Noto Sans covers it
    assert text_script("اللہ کے نام سے") == "arabic"
    assert text_script("পরম করুণাময়") == "bengali"
    assert text_script("奉至仁至慈的真主之名") == "cjk"
    assert text_script("慈悲あまねく") == "japanese"


def test_resolve_font(tmp_path, monkeypatch):
    from qvp.overlay import fonts

    monkeypatch.setenv("QVP_FONTS_DIR", str(tmp_path))
    assert fonts.resolve_font("") is None and fonts.resolve_font("auto") is None
    f = tmp_path / "x.ttf"
    f.write_bytes(b"0")
    assert fonts.resolve_font(str(f)) == str(f)
    with pytest.raises(ValueError):
        fonts.resolve_font("No Such Font")
    with pytest.raises(ValueError):
        fonts.add_custom_font(str(f))  # not a real font
