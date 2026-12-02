"""Text engine, styled rendering, backgrounds, stock search and the style editor."""

import io
import shutil

import numpy as np
import pytest

pytest.importorskip("uharfbuzz")
pytest.importorskip("freetype")

from qvp.overlay.render import RenderOptions, _default_arabic_font, render_ayah_layer
from qvp.overlay.spans import AyahSpan
from qvp.overlay.style import Background


def _span(surah=1, ayah=1, text="بسم الله الرحمن الرحيم"):
    return AyahSpan(surah, ayah, 0, 5000, confidence=1.0, word_count=4, text=text)


def _bbox(img):
    return img.getchannel("A").getbbox()


@pytest.fixture(scope="module")
def font():
    return _default_arabic_font()


# ---- text engine --------------------------------------------------------


def test_shape_and_blit(font):
    from qvp.overlay.textshape import blit, has_glyphs, ink_box, shape

    word = shape("بِسْمِ", font, 60)
    assert word.width > 0 and len(word.glyphs) >= 4  # letters + harakat
    left, top, right, bottom = ink_box(word)
    assert right > left and top < 0 < bottom + 40
    mask = np.zeros((120, 300), np.uint8)
    blit(mask, word, 20, 80)
    assert mask.max() > 200
    assert has_glyphs("بسم", font) and not has_glyphs("\U0001f600", font)


def test_digits_stay_left_to_right(font):
    from qvp.overlay.render import _shape_word
    from qvp.overlay.textshape import shape

    ltr = shape("255", font, 40, "ltr")
    assert _shape_word("255", font, 40).glyphs == ltr.glyphs


# ---- styled rendering ---------------------------------------------------


def test_positions_move_the_block(font):
    span = _span()
    opts = dict(width=640, height=360, translation_size=16, arabic_size=36)
    lower = _bbox(render_ayah_layer(span, RenderOptions(position="lower", **opts), "x"))
    top = _bbox(render_ayah_layer(span, RenderOptions(position="top", **opts), "x"))
    assert lower[1] > 180 and top[3] < 180


def test_panel_outline_glow_extend_the_layer(font):
    span = _span()
    base = RenderOptions(width=640, height=360, shadow=False)
    plain = _bbox(render_ayah_layer(span, base, "In the name of God"))
    for extra in ({"panel": True}, {"glow": 12}, {"outline_width": 4}):
        styled = RenderOptions(width=640, height=360, shadow=False, **extra)
        box = _bbox(render_ayah_layer(span, styled, "In the name of God"))
        assert box[0] < plain[0] and box[2] > plain[2], extra
    panel = render_ayah_layer(
        span, RenderOptions(width=640, height=360, panel=True, panel_opacity=0.5), ""
    )
    a = np.asarray(panel.getchannel("A"))
    assert (a == 127).sum() > 1000  # the panel itself: 50% opaque


def test_labels_and_several_translations_add_height(font):
    span = _span()
    opts = RenderOptions(width=1280, height=720, show_ayah_number=False)
    one = _bbox(render_ayah_layer(span, opts, ["In the name of God"]))
    two = _bbox(render_ayah_layer(span, opts, ["In the name of God", "Au nom de Dieu"]))
    assert (two[3] - two[1]) > (one[3] - one[1])
    marker = RenderOptions(
        width=1280, height=720, inline_ayah_marker=True, show_ayah_number=False
    )
    m = _bbox(render_ayah_layer(span, marker, ""))
    plain = _bbox(render_ayah_layer(span, opts, ""))
    assert (m[2] - m[0]) > (plain[2] - plain[0])  # ﴿١﴾ widens the line


def test_vertical_canvas(font):
    opts = RenderOptions(width=1080, height=1920)
    layer = render_ayah_layer(
        _span(2, 255, " ".join(["كلمة"] * 50)), opts, "word " * 120
    )
    left, top, right, bottom = _bbox(layer)
    assert layer.size == (1080, 1920)
    assert left > 0 and right < 1080 and top > 0 and bottom < 1920


# ---- backgrounds --------------------------------------------------------


def test_background_ffmpeg_command(tmp_path, monkeypatch):
    from qvp.overlay.encode import build_ffmpeg_cmd

    monkeypatch.setenv("QVP_BACKGROUNDS_DIR", str(tmp_path))
    img = tmp_path / "bg.png"
    from PIL import Image

    Image.new("RGB", (64, 36), (10, 20, 30)).save(img)
    bg = Background(kind="image", value=str(img), dim=0.4, blur=3, zoom=True)
    cmd = build_ffmpeg_cmd("out.mp4", 1920, 1080, 30, "a.wav", background=bg)
    fc = cmd[cmd.index("-filter_complex") + 1]
    assert "overlay" in fc and "zoompan" in fc and "gblur=sigma=3" in fc
    assert "colorchannelmixer=rr=0.600" in fc
    assert cmd[cmd.index("-map") + 1] == "[v]" and "2:a" in cmd and "libx264" in cmd
    assert str(img) in cmd and cmd[-1] == "out.mp4"
    color = build_ffmpeg_cmd(
        "o.mp4", 640, 360, 30, background=Background(kind="color", value="#102030")
    )
    assert any("color=c=0x102030:s=640x360" in c for c in color)
    with pytest.raises(ValueError):
        build_ffmpeg_cmd("o.mp4", 640, 360, 30)  # mp4 without background


def test_gradient_png_cached(tmp_path, monkeypatch):
    from qvp.overlay.backgrounds import gradient_png

    monkeypatch.setenv("QVP_BACKGROUNDS_DIR", str(tmp_path))
    p = gradient_png(["#000000", "#ffffff"], 32, 20)
    assert p == gradient_png(["#000000", "#ffffff"], 32, 20)
    from PIL import Image

    im = Image.open(p)
    assert im.size == (32, 20) and im.getpixel((5, 0))[0] < im.getpixel((5, 19))[0]


@pytest.mark.parametrize(
    "name", ["night-sky", "gradient-drift", "geometric", "soft-light"]
)
def test_generated_backgrounds_loop_seamlessly(name):
    from qvp.overlay.backgrounds import _GENERATORS

    gen = _GENERATORS[name](96, 54)
    first, last = gen(0.0).astype(int), gen(1.0).astype(int)
    assert first.shape == (54, 96, 3)
    assert np.abs(first - last).mean() < 1.0  # t=1 wraps to t=0


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")
def test_background_still_color():
    from qvp.overlay.backgrounds import background_still

    im = background_still(Background(kind="color", value="#204060", dim=0.5), 64, 36)
    r, g, b = im.getpixel((10, 10))
    assert abs(r - 16) <= 3 and abs(g - 32) <= 3 and abs(b - 48) <= 3


# ---- stock search (mocked HTTP) ----------------------------------------


class _Resp:
    def __init__(self, data=None, content=b""):
        self._data, self.content = data, content

    def raise_for_status(self):
        pass

    def json(self):
        return self._data

    def iter_content(self, n):
        yield self.content


class _Session:
    def __init__(self):
        self.calls = []

    def get(self, url, **kw):
        self.calls.append((url, kw))
        if "api.pexels.com/v1" in url:
            return _Resp(
                {
                    "photos": [
                        {
                            "id": 1,
                            "width": 4000,
                            "height": 3000,
                            "photographer": "Ann",
                            "url": "https://pexels.com/p/1",
                            "src": {
                                "medium": "m.jpg",
                                "large2x": "https://x/l.jpeg?w=1",
                            },
                        }
                    ]
                }
            )
        if "pixabay.com/api/videos" in url:
            vids = {
                "large": {"url": "https://x/big.mp4", "width": 3840, "height": 2160},
                "medium": {"url": "https://x/med.mp4", "width": 1920, "height": 1080},
                "small": {"url": "https://x/sm.mp4", "width": 1280, "height": 720},
            }
            return _Resp(
                {"hits": [{"id": 9, "user": "Bo", "pageURL": "p", "videos": vids}]}
            )
        if "pixabay.com/api" in url:
            return _Resp(
                {
                    "hits": [
                        {
                            "id": 2,
                            "user": "Cy",
                            "webformatURL": "t",
                            "largeImageURL": "u.jpg",
                        }
                    ]
                }
            )
        return _Resp(content=b"filedata")


def test_stock_search_and_download(tmp_path, monkeypatch):
    from qvp.overlay import stock

    monkeypatch.setenv("QVP_BACKGROUNDS_DIR", str(tmp_path / "bg"))
    keys = {"pexels": "k1", "pixabay": "k2"}
    s = _Session()
    items = stock.search("mosque", "image", keys=keys, session=s)
    assert [i.provider for i in items] == ["pexels", "pixabay"]
    assert s.calls[0][1]["headers"]["Authorization"] == "k1"
    vids = stock.search("clouds", "video", keys={"pixabay": "k2"}, session=s)
    assert vids[0].url == "https://x/med.mp4"  # closest rendition >= 1080p
    path = stock.download(items[0], str(tmp_path), session=s)
    assert path.endswith("pexels_1.jpeg")
    with open(path, "rb") as f:
        assert f.read() == b"filedata"
    assert "Ann" in stock.credits_for(path)
    with pytest.raises(RuntimeError):
        stock.search("x", keys={"pexels": ""}, session=s)


def test_stock_search_is_cached_for_a_day(tmp_path, monkeypatch):
    import os
    import time

    from qvp.overlay import stock

    monkeypatch.setenv("QVP_BACKGROUNDS_DIR", str(tmp_path))
    keys = {"pixabay": "secret-key"}
    s = _Session()
    first = stock.search("Night  Sky", "image", keys=keys, session=s)
    again = stock.search("night sky", "image", keys=keys, session=s)
    assert again == first and len(s.calls) == 1  # served from the cache
    files = os.listdir(os.path.join(stock.stock_dir(), "search-cache"))
    assert len(files) == 1
    with open(os.path.join(stock.stock_dir(), "search-cache", files[0])) as f:
        assert "secret-key" not in f.read()
    stock.search("night sky", "video", keys=keys, session=s)  # different kind
    assert len(s.calls) == 2
    stock.search("night sky", "image", keys=keys, session=s, cache=False)
    assert len(s.calls) == 3
    old = time.time() - stock.CACHE_TTL - 60
    for name in files:
        os.utime(os.path.join(stock.stock_dir(), "search-cache", name), (old, old))
    stock.search("night sky", "image", keys=keys, session=s)  # expired
    assert len(s.calls) == 4


# ---- translations ------------------------------------------------------


def test_translations_cached_and_offline_fallback(tmp_path, monkeypatch):
    import qvp.quran.cache as cache
    from qvp.quran import translations as tr

    monkeypatch.setattr(cache, "_DATA_DIR", str(tmp_path))
    tr._edition_index.cache_clear()
    api = {
        "data": {
            "surahs": [{"number": 1, "ayahs": [{"numberInSurah": 1, "text": "Au nom"}]}]
        }
    }
    calls = []
    monkeypatch.setattr(tr, "_fetch_edition", lambda ed: calls.append(ed) or api)
    assert tr.get_translation("fr.test", 1, 1) == "Au nom"
    tr._edition_index.cache_clear()
    assert tr.get_translation("fr.test", 1, 1) == "Au nom" and calls == ["fr.test"]
    assert tr.get_translation("fr.test", 9, 9) == ""

    import requests

    def boom(*a, **k):
        raise requests.ConnectionError("offline")

    monkeypatch.setattr(tr.requests, "get", boom)
    eds = tr.list_editions()
    assert any(e["id"] == "ur.jalandhry" for e in eds)
    tr._edition_index.cache_clear()


# ---- style editor (Flask test client) -----------------------------------


@pytest.fixture
def editor(tmp_path, monkeypatch):
    pytest.importorskip("flask")
    import qvp.quran.translations as tr
    from qvp.overlay import style_editor

    monkeypatch.setenv("QVP_STYLE_PRESETS_FILE", str(tmp_path / "styles.json"))
    monkeypatch.setenv("QVP_FONTS_DIR", str(tmp_path / "fonts"))
    monkeypatch.setattr(
        tr,
        "list_editions",
        lambda: [{"id": "en.sahih", "language": "en", "name": "Sahih"}],
    )
    monkeypatch.setattr(tr, "get_translation", lambda ed, s, a: "In the name of God")
    span = _span()
    monkeypatch.setattr(style_editor, "sample_spans", lambda out_dir, limit=6: [span])
    result, event = {}, __import__("threading").Event()
    app = style_editor.create_app(None, finish_event=event, result=result)
    return app.test_client(), result, event


def test_style_editor_preview_presets_finish(editor, font):
    client, result, event = editor
    assert b"Style editor" in client.get("/").data
    for asset in ("editor.js", "editor.css", "tour.js"):
        assert client.get(f"/static/{asset}").status_code == 200
    opts = client.get("/api/options").get_json()
    assert "9:16" in opts["aspects"] and opts["samples"][0]["ref"] == "1:1"
    assert "medallion" in opts["markers"] and opts["finish_label"] == "Save style"
    assert opts["samples"][0]["longest"] is True
    r = client.post("/api/preview", json={"style": {"aspect": "1:1"}, "ref": "1:1"})
    assert r.status_code == 200 and r.mimetype == "image/jpeg"
    from PIL import Image

    assert Image.open(io.BytesIO(r.data)).size == (960, 960)
    bad = client.post("/api/preview", json={"style": {"aspect": "7:3"}})
    assert bad.status_code == 400 and "aspect" in bad.get_json()["error"]
    saved = client.post(
        "/api/styles", json={"name": "Mine", "style": {"aspect": "4:5"}}
    ).get_json()
    assert "Mine" in saved["styles"] and "Mine" not in saved["builtin"]
    assert "Night sky" in saved["builtin"]
    assert (
        client.post("/api/styles", json={"name": "Night sky", "style": {}}).status_code
        == 400
    )
    assert client.delete("/api/styles/Night%20sky").status_code == 400
    assert "Mine" not in client.delete("/api/styles/Mine").get_json()["styles"]
    assert client.post("/api/finish", json={"style": {"position": "top"}}).get_json()[
        "ok"
    ]
    assert event.is_set() and result["style"].position == "top"
    assert opts["finish_redirect"] is None


def test_style_editor_mountable_under_prefix(monkeypatch):
    """Relative URLs + finish_redirect let a website host one editor per project."""
    from werkzeug.middleware.dispatcher import DispatcherMiddleware
    from werkzeug.test import Client

    from qvp.overlay import style_editor

    monkeypatch.setattr(
        style_editor, "sample_spans", lambda out_dir, limit=6: [_span()]
    )
    sub = style_editor.create_app(None, finish_redirect="/p/abc/")
    outer = DispatcherMiddleware(
        lambda env, start: start("404 NOT FOUND", []) or [b""], {"/p/abc/style": sub}
    )
    client = Client(outer)
    page = client.get("/p/abc/style/").get_data(as_text=True)
    assert 'src="static/editor.js"' in page and '"/static/' not in page
    assert client.get("/p/abc/style/static/editor.js").status_code == 200
    js = client.get("/p/abc/style/static/editor.js").get_data(as_text=True)
    assert "'/api/" not in js and '"/api/' not in js and "`/api/" not in js
    opts = client.get("/p/abc/style/api/options").get_json()
    assert opts["finish_redirect"] == "/p/abc/"


def test_style_editor_layers_layout_and_checks(editor, font):
    client, _, _ = editor
    style = {"surah_header": True, "translations": ["en.sahih"]}
    r = client.post("/api/render", json={"style": style, "ref": "1:1", "scale": 0.5})
    data = r.get_json()
    assert r.status_code == 200 and (data["width"], data["height"]) == (1920, 1080)
    keys = [e["key"] for e in data["elements"]]
    assert keys == ["header", "number", "arabic", "tr:en.sahih"]
    for e in data["elements"]:
        assert e["src"].startswith("data:image/png;base64,") and e["box"] is None
    # Switching to the custom layout: stacked, non-overlapping boxes in order
    els = client.post("/api/layout/custom", json={"style": style}).get_json()[
        "elements"
    ]
    assert list(els) == keys
    tops = [els[k]["y"] for k in keys]
    assert tops == sorted(tops)
    for a, b in zip(keys, keys[1:], strict=False):
        assert els[a]["y"] + els[a]["h"] <= els[b]["y"] + 1e-6
    assert els["arabic"]["valign"] == "bottom" and els["tr:en.sahih"]["valign"] == "top"
    assert els["header"]["w"] < 0.86  # compact label box
    custom = {**style, "layout_mode": "custom", "elements": els}
    r = client.post("/api/render", json={"style": custom, "ref": "1:1"}).get_json()
    assert all(e["box"] for e in r["elements"])
    assert (
        client.post("/api/check", json={"style": custom}).get_json()["warnings"] == []
    )
    # A box far too small for its text is reported
    tiny = {
        **custom,
        "elements": {**els, "arabic": {**els["arabic"], "h": 0.03, "w": 0.05}},
    }
    warn = client.post("/api/check", json={"style": tiny}).get_json()["warnings"]
    assert warn and warn[0]["key"] == "arabic" and warn[0]["ref"] == "1:1"
    one = client.post(
        "/api/layout/default-element", json={"style": custom, "key": "arabic"}
    ).get_json()
    assert 0 < one["h"] <= 1
    # Transparent background: nothing to fetch; media is sandboxed
    assert client.post("/api/background", json={"style": style}).status_code == 204
    assert client.get("/api/media?path=C:/Windows/win.ini").status_code == 404
    thumb = client.get("/api/thumb/template/Transparent%20overlay")
    assert thumb.status_code == 200 and thumb.mimetype == "image/jpeg"
    assert client.get("/api/thumb/template/Nope").status_code == 404


def test_style_editor_rejects_bad_background_upload(editor):
    client, _, _ = editor
    r = client.post(
        "/api/backgrounds/upload",
        data={"file": (io.BytesIO(b"hello"), "notes.txt")},
        content_type="multipart/form-data",
    )
    assert r.status_code == 400 and ".txt" in r.get_json()["error"]


def test_style_editor_font_upload(editor, font):
    client, _, _ = editor
    with open(font, "rb") as f:
        r = client.post(
            "/api/fonts/upload",
            data={"file": (f, "MyFont.ttf")},
            content_type="multipart/form-data",
        )
    assert r.get_json()["name"] == "MyFont"
    bad = client.post(
        "/api/fonts/upload",
        data={"file": (io.BytesIO(b"nope"), "x.ttf")},
        content_type="multipart/form-data",
    )
    assert bad.status_code == 400


def _ink_rows(placed):
    """(ink_top, ink_bottom) of every line, top to bottom, in canvas px."""
    rows = []
    for p in placed:
        for line, _, base in p.line_xs():
            rows.append((base + line.ink_top, base + line.ink_bottom))
    return rows


def test_header_never_touches_the_arabic(font):
    """Stacked marks on the first line must not reach into the surah header."""
    from qvp.overlay.render import _place_elements

    opts = RenderOptions(surah_header=True, show_ayah_number=True)
    placed = _place_elements(_span(2, 80, " ".join(["قُلْ"] * 20)), opts, ())
    assert [p.key for p in placed] == ["header", "number", "arabic"]
    rows = _ink_rows(placed)
    for (_, prev_bottom), (cur_top, _) in zip(rows, rows[1:], strict=False):
        assert cur_top >= prev_bottom


def test_long_ayah_keeps_translation_legible(font):
    """2:282-length ayahs shrink, but the translation stays readable and
    the translation size no longer decides the Arabic size."""
    from qvp.overlay.render import _place_elements

    long_span = _span(2, 282, " ".join(["وَٱللَّهُ"] * 128))
    text = "word " * 260
    opts = RenderOptions(translation_size=30)
    placed = {p.key: p for p in _place_elements(long_span, opts, (text,))}
    assert placed["translations"].size >= 22  # legible floor at 1080p
    big = RenderOptions(translation_size=60)
    placed_big = {p.key: p for p in _place_elements(long_span, big, (text,))}
    assert placed_big["translations"].size > placed["translations"].size


def test_tall_canvas_uses_its_height(font):
    from qvp.overlay.render import _place_elements

    span = _span(2, 102, " ".join(["كَلِمَةٌ"] * 70))
    tall = _place_elements(span, RenderOptions(width=1080, height=1920), ("x " * 80,))
    size = {p.key: p.size for p in tall}
    assert size["arabic"] >= 50  # the old 4-line cap shrank it to ~34
    top = min(p.rect[1] for p in tall)
    bottom = max(p.rect[3] for p in tall)
    assert bottom - top > 1920 * 0.45  # fills a good share of the canvas


def test_custom_boxes_contain_their_text(font):
    from qvp.overlay.render import ElementSpec, _place_elements, render_element_layers

    els = (
        ElementSpec("number", box=(0.05, 0.02, 0.3, 0.08), align="left"),
        ElementSpec("arabic", box=(0.1, 0.12, 0.8, 0.45), valign="bottom"),
        ElementSpec("translations", box=(0.1, 0.6, 0.8, 0.35), valign="top"),
    )
    opts = RenderOptions(width=1280, height=720, elements=els)
    for span in (_span(), _span(2, 282, " ".join(["وَٱللَّهُ"] * 128))):
        for p in _place_elements(span, opts, ("In the name of God " * 30,)):
            bx, by, bw, bh = p.box
            x0, y0, x1, y1 = p.rect
            assert x0 >= bx - 1 and x1 <= bx + bw + 1, p.key
            assert y0 >= by - 1 and (p.overflow or y1 <= by + bh + 1), p.key
    number = _place_elements(_span(), opts, ())[0]
    assert number.rect[0] <= 0.05 * 1280 + 1  # left-aligned in its box
    layers, panel = render_element_layers(_span(), opts, ("God",))
    assert [layer.key for layer in layers] == ["number", "arabic", "translations"]
    assert panel is None and all(layer.image.mode == "RGBA" for layer in layers)
    # compositing the layers reproduces the full frame
    full = render_ayah_layer(_span(), opts, ("God",))
    from PIL import Image

    rebuilt = Image.new("RGBA", full.size, (0, 0, 0, 0))
    for layer in layers:
        rebuilt.alpha_composite(layer.image, dest=(layer.x, layer.y))
    assert np.array_equal(np.asarray(rebuilt), np.asarray(full))


def test_separate_translation_boxes_follow_edition_order(font):
    from qvp.overlay.render import ElementSpec, _place_elements

    els = (
        ElementSpec("arabic"),
        ElementSpec("tr:en.sahih"),
        ElementSpec("tr:ur.jalandhry"),
    )
    placed = _place_elements(
        _span(), RenderOptions(elements=els), ("In the name of God", "اللہ کے نام سے")
    )
    assert [p.key for p in placed] == ["arabic", "tr:en.sahih", "tr:ur.jalandhry"]
    missing = _place_elements(_span(), RenderOptions(elements=els), ("", "اللہ"))
    assert [p.key for p in missing] == ["arabic", "tr:ur.jalandhry"]


def test_ayah_markers(font):
    from qvp.overlay.render import _ayah_marker, _medallion_marker
    from qvp.overlay.textshape import ink_box, sized_font

    br = _ayah_marker(102, font, 60)
    f = sized_font(font, 60)
    first, last = br.glyphs[0][0], br.glyphs[-1][0]
    assert first == f.ft.get_char_index(0xFD3E)  # drawn like "(" on the left
    assert last == f.ft.get_char_index(0xFD3F)
    med = _medallion_marker(102, font, 60)
    ring = max(med.glyphs, key=lambda g: f.glyph(g[0])[0].shape[1])
    arr, gl, _ = f.glyph(ring[0])
    r0, r1 = ring[1] + gl, ring[1] + gl + arr.shape[1]
    for g, x, _ in med.glyphs:
        if g != ring[0]:
            a, left, _ = f.glyph(g)
            assert r0 <= x + left + a.shape[1] / 2 <= r1  # digits inside the ring
    assert ink_box(med)[0] >= 0


def test_green_screen_preset_keys_cleanly():
    from qvp.overlay.style import Style
    from qvp.overlay.style_presets import BUILTIN_STYLES

    st = Style.from_dict(BUILTIN_STYLES["Green screen (for editing apps)"])
    assert st.background.enabled and st.background.kind == "color"
    assert st.background.value.lower() == "#00b140"
    assert not st.shadow and st.glow == 0  # soft edges would leave a green fringe
