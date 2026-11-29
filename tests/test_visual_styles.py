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
    assert b"Style the video" in client.get("/").data
    opts = client.get("/api/options").get_json()
    assert "9:16" in opts["aspects"] and opts["samples"][0]["ref"] == "1:1"
    r = client.post("/api/preview", json={"style": {"aspect": "1:1"}, "ref": "1:1"})
    assert r.status_code == 200 and r.mimetype == "image/jpeg"
    from PIL import Image

    assert Image.open(io.BytesIO(r.data)).size == (960, 960)
    bad = client.post("/api/preview", json={"style": {"aspect": "7:3"}})
    assert bad.status_code == 400 and "aspect" in bad.get_json()["error"]
    saved = client.post(
        "/api/styles", json={"name": "Mine", "style": {"aspect": "4:5"}}
    )
    assert "Mine" in saved.get_json()
    assert (
        client.post("/api/styles", json={"name": "Night sky", "style": {}}).status_code
        == 400
    )
    assert "Mine" not in client.delete("/api/styles/Mine").get_json()
    assert client.post("/api/finish", json={"style": {"position": "top"}}).get_json()[
        "ok"
    ]
    assert event.is_set() and result["style"].position == "top"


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


def test_header_never_touches_the_arabic(font):
    """Stacked marks on the first line must not reach into the surah header."""
    from qvp.overlay.render import _layout_block

    opts = RenderOptions(surah_header=True, show_ayah_number=True)
    block = _layout_block(_span(2, 80, " ".join(["قُلْ"] * 20)), (), opts, 1.0)
    for i in range(1, len(block.lines)):
        prev, cur = block.lines[i - 1], block.lines[i]
        between = (prev.height - prev.baseline) + block.spacing[i] + cur.baseline
        assert between >= prev.ink_bottom - cur.ink_top
