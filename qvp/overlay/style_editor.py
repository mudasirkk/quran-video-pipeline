"""The visual style editor -- a local single-page app (Flask + vanilla JS).

Canvas-first, like Canva / CapCut: every text element (surah header, ayah
number, Arabic, each translation) is drawn on a live canvas where it can be
selected, dragged, resized and nudged; a contextual panel shows the
selected element's settings, and side tabs hold templates, background, text
and effects.  ``serve_until_finish`` blocks the CLI until the user saves
and returns the chosen :class:`~qvp.overlay.style.Style`.

Preview fidelity: elements are rendered by the same renderer as the final
encode (one PNG per element, so dragging is instant in the browser), over
one frame of the same ffmpeg background filter chain.

The page lives in ``qvp/overlay/editor_static/``.
"""

from __future__ import annotations

import base64
import io
import json
import os
import threading

from qvp.overlay import style_presets as presets_mod
from qvp.overlay.spans import AyahSpan
from qvp.overlay.style import (
    ASPECTS,
    AYAH_MARKERS,
    POSITIONS,
    Element,
    Style,
    default_elements,
)

STATIC_DIR = os.path.join(os.path.dirname(__file__), "editor_static")
_DEFAULT_SAMPLES = [(1, 1), (2, 255), (112, 1), (2, 2)]
_PREVIEW_MAX_W = 960
_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
_VIDEO_EXTS = {".mp4", ".mov", ".webm", ".mkv", ".m4v"}


def sample_spans(out_dir: str | None, limit: int = 6) -> list[AyahSpan]:
    """A few ayahs to preview: from the run's ``spans.json`` when present.

    Always includes the run's longest and shortest ayah, so a layout can be
    checked against both extremes.
    """
    from qvp.quran.api import get_ayah

    spans: list[AyahSpan] = []
    path = os.path.join(out_dir, "spans.json") if out_dir else None
    if path and os.path.isfile(path):
        with open(path, encoding="utf-8") as f:
            kept = [AyahSpan.from_dict(d) for d in json.load(f) if not d.get("drop")]
        if kept:
            longest = max(kept, key=lambda s: s.word_count)
            shortest = min(kept, key=lambda s: s.word_count)
            seen, picks = set(), [kept[0], longest, shortest, *kept[1:]]
            for s in picks:
                if s.ref not in seen:
                    seen.add(s.ref)
                    spans.append(s)
                if len(spans) >= limit:
                    break
    if not spans:
        for s, a in _DEFAULT_SAMPLES:
            try:
                text = get_ayah(s, a)
            except Exception:
                text = ""
            spans.append(
                AyahSpan(
                    s,
                    a,
                    0,
                    10_000,
                    confidence=1.0,
                    text=text,
                    word_count=len(text.split()),
                )
            )
    return spans


def _word_count(span: AyahSpan) -> int:
    from qvp.overlay.render import display_words

    return span.word_count or len(display_words(span))


def _encode(img, fmt: str = "PNG", quality: int = 88) -> bytes:
    buf = io.BytesIO()
    if fmt == "PNG":
        img.save(buf, "PNG", compress_level=1)
    else:
        img.convert("RGB").save(buf, "JPEG", quality=quality)
    return buf.getvalue()


def _data_url(img) -> str:
    return "data:image/png;base64," + base64.b64encode(_encode(img)).decode("ascii")


class Previewer:
    """Renders preview layers; caches background stills (ffmpeg is slow-ish)."""

    def __init__(self):
        self._bg_cache: dict[str, object] = {}
        self._thumbs: dict[str, bytes] = {}
        self._lock = threading.Lock()

    def background(self, style: Style):
        from qvp.overlay.backgrounds import background_still

        w, h = style.size
        bg = style.background
        key = json.dumps([bg.kind, bg.value, bg.dim, bg.blur, w, h])
        with self._lock:
            img = self._bg_cache.get(key)
        if img is None:
            img = background_still(bg, w, h, t=1.0)
            with self._lock:
                if len(self._bg_cache) > 24:
                    self._bg_cache.clear()
                self._bg_cache[key] = img
        return img

    def translations(self, style: Style, span: AyahSpan) -> tuple[str, ...]:
        from qvp.overlay.pipeline import _translations
        from qvp.overlay.spans import RecitationRun
        from qvp.overlay.style import translation_editions

        eds = translation_editions(style)
        if not eds:
            return ()
        return _translations(
            [RecitationRun(span.start_ms, span.end_ms, [span])], eds
        ).get(span.ref, ())

    def render(self, style: Style, span: AyahSpan) -> bytes:
        """One flattened JPEG frame (background + text), max 960 px wide."""
        from PIL import Image

        from qvp.overlay.render import render_ayah_layer
        from qvp.overlay.style import to_render_options

        opts = to_render_options(style)
        tr = self.translations(style, span) if opts.show_translation else ()
        layer = render_ayah_layer(span, opts, tr)
        if style.background.enabled:
            frame = self.background(style).convert("RGBA")
        else:
            frame = _checkerboard(*layer.size)
        frame.alpha_composite(layer)
        if frame.width > _PREVIEW_MAX_W:
            ratio = _PREVIEW_MAX_W / frame.width
            frame = frame.resize(
                (_PREVIEW_MAX_W, int(frame.height * ratio)), Image.LANCZOS
            )
        return _encode(frame, "JPEG")

    def layers(self, style: Style, span: AyahSpan, scale: float) -> dict:
        """Each element as its own PNG + geometry, for the live canvas."""
        from PIL import Image

        from qvp.overlay.render import render_element_layers
        from qvp.overlay.style import to_render_options

        opts = to_render_options(style)
        tr = self.translations(style, span) if opts.show_translation else ()
        layers, panel = render_element_layers(span, opts, tr)

        def item(el):
            img = el.image
            if scale < 1:
                img = img.resize(
                    (
                        max(1, round(img.width * scale)),
                        max(1, round(img.height * scale)),
                    ),
                    Image.LANCZOS,
                )
            return {
                "key": el.key,
                "src": _data_url(img),
                "x": el.x,
                "y": el.y,
                "w": el.image.width,
                "h": el.image.height,
                "rect": list(el.rect),
                "box": list(el.box) if el.box else None,
                "overflow": el.overflow,
                "size": el.size,
            }

        return {
            "width": opts.width,
            "height": opts.height,
            "ref": span.ref,
            "custom": style.layout_mode == "custom",
            "elements": [item(e) for e in layers],
            "panel": item(panel) if panel else None,
        }

    def thumbnail(self, key: str, make) -> bytes:
        with self._lock:
            hit = self._thumbs.get(key)
        if hit is None:
            hit = make()
            with self._lock:
                if len(self._thumbs) > 64:
                    self._thumbs.clear()
                self._thumbs[key] = hit
        return hit


def _checkerboard(w: int, h: int, cell: int = 24):
    """Grey checkerboard standing in for 'transparent' in the preview."""
    import numpy as np
    from PIL import Image

    yy, xx = np.mgrid[0:h, 0:w]
    board = (((yy // cell) + (xx // cell)) % 2).astype(np.uint8)
    grey = np.where(board[..., None] == 1, 52, 40).astype(np.uint8)
    rgb = np.repeat(grey, 3, axis=2)
    return Image.fromarray(rgb, "RGB").convert("RGBA")


# ---- layout helpers ----------------------------------------------------


def custom_layout(style: Style, spans: list[AyahSpan], previewer: Previewer) -> dict:
    """Boxes for switching *style* from the auto to the custom layout.

    Taken from the auto layout of the longest sample ayah, so every ayah in
    the run still fits once the boxes are fixed; neighbouring boxes meet
    halfway between their texts.  Existing per-element size / colour /
    alignment are kept.
    """
    from qvp.overlay.render import _place_elements, _translation_lines
    from qvp.overlay.style import to_render_options

    auto = Style.from_dict({**style.to_dict(), "layout_mode": "auto"})
    opts = to_render_options(auto)
    longest = max(spans, key=_word_count)
    tr = previewer.translations(auto, longest) if opts.show_translation else ()
    placed = _place_elements(longest, opts, _translation_lines(tr))
    H = opts.height
    fallback = default_elements(style)
    out: dict[str, Element] = {}
    keys = style.element_keys()
    rects = {p.key: p.rect for p in placed}
    ordered = [k for k in keys if k in rects]
    for i, k in enumerate(ordered):
        r = rects[k]
        top = r[1] - 10 if i == 0 else (rects[ordered[i - 1]][3] + r[1]) / 2
        bottom = (
            r[3] + 10
            if i == len(ordered) - 1
            else (r[3] + rects[ordered[i + 1]][1]) / 2
        )
        old = style.elements.get(k) or Element()
        # Shorter ayahs leave room in boxes sized for the longest one: keep
        # the Arabic against its translation (and labels against the Arabic).
        has_tr = any(
            x == "translations" or x.startswith("tr:") for x in ordered[i + 1 :]
        )
        if k in ("header", "number"):
            valign = "bottom"
        elif k == "arabic":
            valign = "bottom" if has_tr else "middle"
        else:
            valign = "top"
        x, w = opts.margin_x, 1 - 2 * opts.margin_x
        if k in ("header", "number"):
            # One-line labels get a compact box around their text (with room
            # for longer surah names), so dragging puts them where dropped.
            W = opts.width
            tw = (r[2] - r[0]) / W
            w = min(
                1 - 2 * opts.margin_x, max(0.12 if k == "number" else 0.28, tw * 1.5)
            )
            x = (r[0] + r[2]) / 2 / W - w / 2
        out[k] = Element(
            x=x,
            y=max(0.0, top / H),
            w=w,
            h=max(0.03, (bottom - top) / H),
            size=old.size,
            color=old.color,
            align=old.align,
            valign=valign,
        )
    for k in keys:  # elements with no text on the longest ayah
        if k not in out:
            out[k] = fallback.get(k, Element())
    for el in out.values():
        el.validate()
    return {k: v.__dict__ for k, v in out.items()}


def layout_warnings(style: Style, spans: list[AyahSpan], previewer: Previewer):
    """Elements that do not fit on some sample ayah (checked without drawing)."""
    from qvp.overlay.render import _place_elements, _translation_lines
    from qvp.overlay.style import to_render_options

    opts = to_render_options(style)
    out = []
    for span in spans:
        tr = previewer.translations(style, span) if opts.show_translation else ()
        for p in _place_elements(span, opts, _translation_lines(tr)):
            if p.overflow:
                out.append({"ref": span.ref, "key": p.key, "size": p.size})
    return out


# ---- Flask app ---------------------------------------------------------


def create_app(
    out_dir: str | None = None,
    style: Style | None = None,
    *,
    account: str = presets_mod.LOCAL_ACCOUNT,
    finish_event=None,
    result=None,
    previewer: Previewer | None = None,
    finish_label: str = "Save style",
    finish_redirect: str | None = None,
):
    """Build the editor app.  ``result['style']`` receives the final style.

    URLs in the page are relative, so the app can be mounted under a prefix
    (e.g. ``/p/<project>/style/``).  ``finish_redirect``, if given, is where the
    page goes after a successful save instead of showing "you can close this tab".
    """
    from flask import Flask

    app = Flask(__name__, static_folder=STATIC_DIR, static_url_path="/static")
    app.json.sort_keys = False  # keep built-in styles first, in their order
    style = style or Style()
    state = {
        "style": style,
        "samples": sample_spans(out_dir),
        "keys": {},  # stock API keys entered in the page (memory only)
        "previewer": previewer or Previewer(),
        "finish_label": finish_label,
        "finish_redirect": finish_redirect,
        "media": {style.background.value} if style.background.value else set(),
    }
    _register_core_routes(app, state)
    _register_render_routes(app, state)
    _register_layout_routes(app, state)
    _register_asset_routes(app, state)
    _register_thumb_routes(app, state)
    _register_stock_routes(app, state)
    _register_preset_routes(app, state, account)
    _register_finish_route(app, finish_event, result)
    return app


def _parse_style(payload) -> Style:
    return Style.from_dict((payload or {}).get("style") or {})


def _span_for(state, ref) -> AyahSpan:
    return next((s for s in state["samples"] if s.ref == ref), state["samples"][0])


def _bad(exc) -> tuple:
    from flask import jsonify

    return jsonify({"error": str(exc)}), 400


def _register_core_routes(app, state) -> None:
    from flask import jsonify, send_from_directory

    @app.get("/")
    def index():
        return send_from_directory(STATIC_DIR, "index.html")

    @app.get("/api/style")
    def get_style():
        return jsonify(state["style"].to_dict())

    @app.get("/api/options")
    def options():
        from qvp.overlay.backgrounds import builtin_list
        from qvp.overlay.fonts import list_fonts
        from qvp.overlay.stock import available_providers
        from qvp.quran.translations import list_editions

        samples = state["samples"]
        counts = [_word_count(s) for s in samples]
        longest = samples[counts.index(max(counts))].ref
        return jsonify(
            {
                "aspects": list(ASPECTS),
                "positions": list(POSITIONS),
                "markers": list(AYAH_MARKERS),
                "builtins": builtin_list(),
                "fonts": list_fonts(),
                "editions": list_editions(),
                "stock": available_providers(state["keys"]),
                "samples": [
                    {"ref": s.ref, "words": n, "longest": s.ref == longest}
                    for s, n in zip(samples, counts, strict=True)
                ],
                "finish_label": state["finish_label"],
                "finish_redirect": state["finish_redirect"],
            }
        )


def _register_render_routes(app, state) -> None:
    from flask import Response, jsonify, request

    @app.post("/api/preview")
    def preview():
        """One flattened JPEG (kept for scripts and tests)."""
        payload = request.get_json(silent=True) or {}
        try:
            style = _parse_style(payload)
            span = _span_for(state, payload.get("ref"))
            jpg = state["previewer"].render(style, span)
        except Exception as exc:  # surface bad settings to the page
            return _bad(exc)
        return Response(jpg, mimetype="image/jpeg")

    @app.post("/api/render")
    def render_layers():
        payload = request.get_json(silent=True) or {}
        try:
            style = _parse_style(payload)
            span = _span_for(state, payload.get("ref"))
            scale = min(1.0, max(0.1, float(payload.get("scale") or 0.5)))
            data = state["previewer"].layers(style, span, scale)
        except Exception as exc:
            return _bad(exc)
        return jsonify(data)

    @app.post("/api/background")
    def background():
        """The background still (JPEG, ≤1280 px wide); 204 when transparent."""
        from PIL import Image

        try:
            style = _parse_style(request.get_json(silent=True))
            if not style.background.enabled:
                return Response(status=204)
            img = state["previewer"].background(style)
        except Exception as exc:
            return _bad(exc)
        if img.width > 1280:
            img = img.resize(
                (1280, round(img.height * 1280 / img.width)), Image.LANCZOS
            )
        return Response(_encode(img, "JPEG", 85), mimetype="image/jpeg")

    @app.get("/api/media")
    def media():
        """Stream a background file (for the moving preview while playing)."""
        from flask import abort, send_file

        from qvp.overlay.backgrounds import backgrounds_dir

        path = os.path.abspath(request.args.get("path", ""))
        root = os.path.abspath(backgrounds_dir())
        allowed = path in {os.path.abspath(p) for p in state["media"]} or (
            os.path.commonpath([path, root]) == root
        )
        if not allowed or not os.path.isfile(path):
            abort(404)
        return send_file(path, conditional=True)


def _register_layout_routes(app, state) -> None:
    from flask import jsonify, request

    @app.post("/api/layout/custom")
    def to_custom():
        try:
            style = _parse_style(request.get_json(silent=True))
            els = custom_layout(style, state["samples"], state["previewer"])
        except Exception as exc:
            return _bad(exc)
        return jsonify({"elements": els})

    @app.post("/api/layout/default-element")
    def default_element():
        payload = request.get_json(silent=True) or {}
        try:
            style = _parse_style(payload)
            el = default_elements(style).get(payload.get("key", ""), Element())
        except Exception as exc:
            return _bad(exc)
        return jsonify(el.__dict__)

    @app.post("/api/check")
    def check():
        try:
            style = _parse_style(request.get_json(silent=True))
            warnings = layout_warnings(style, state["samples"], state["previewer"])
        except Exception as exc:
            return _bad(exc)
        return jsonify({"warnings": warnings})


def _register_asset_routes(app, state) -> None:
    from flask import jsonify, request

    from qvp.overlay.backgrounds import backgrounds_dir

    @app.post("/api/fonts/upload")
    def upload_font():
        from qvp.overlay.fonts import add_custom_font, custom_dir

        f = request.files.get("file")
        if f is None or not f.filename:
            return jsonify({"error": "no file"}), 400
        name = os.path.basename(f.filename)
        os.makedirs(custom_dir(), exist_ok=True)
        tmp = os.path.join(custom_dir(), name + ".upload")
        f.save(tmp)
        try:
            font = add_custom_font(tmp, name)
        except ValueError as exc:
            return _bad(exc)
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)
        return jsonify({"name": font})

    @app.post("/api/backgrounds/upload")
    def upload_background():
        f = request.files.get("file")
        if f is None or not f.filename:
            return jsonify({"error": "no file"}), 400
        name = os.path.basename(f.filename)
        ext = os.path.splitext(name)[1].lower()
        if ext not in _IMAGE_EXTS | _VIDEO_EXTS | {".gif"}:
            return jsonify({"error": f"unsupported file type {ext or '(none)'}"}), 400
        d = os.path.join(backgrounds_dir(), "uploads")
        os.makedirs(d, exist_ok=True)
        path = os.path.join(d, name)
        f.save(path)
        state["media"].add(path)
        kind = "image" if ext in _IMAGE_EXTS else "video"
        return jsonify({"kind": kind, "value": path})


def _register_thumb_routes(app, state) -> None:
    from flask import Response, jsonify

    @app.get("/api/thumb/builtin/<name>")
    def builtin_thumb(name):
        from qvp.overlay.backgrounds import background_still
        from qvp.overlay.style import Background

        def make():
            img = background_still(
                Background(kind="builtin", value=name), 320, 180, t=1.0
            )
            return _encode(img, "JPEG", 80)

        try:
            data = state["previewer"].thumbnail("bg:" + name, make)
        except Exception as exc:
            return _bad(exc)
        return Response(data, mimetype="image/jpeg")

    @app.get("/api/thumb/template/<path:name>")
    def template_thumb(name):
        from PIL import Image

        styles = presets_mod.list_styles()
        if name not in styles:
            return jsonify({"error": "unknown template"}), 404
        style = Style.from_dict(styles[name])
        span = min(state["samples"], key=_word_count)

        def make():
            jpg = state["previewer"].render(style, span)
            img = Image.open(io.BytesIO(jpg))
            img.thumbnail((360, 360))
            return _encode(img, "JPEG", 80)

        key = "tpl:" + json.dumps(styles[name], sort_keys=True) + span.ref
        try:
            data = state["previewer"].thumbnail(key, make)
        except Exception as exc:
            return _bad(exc)
        return Response(data, mimetype="image/jpeg")


def _register_stock_routes(app, state) -> None:
    from flask import jsonify, request

    @app.post("/api/stock/keys")
    def stock_keys():
        payload = request.get_json(silent=True) or {}
        for p in ("pexels", "pixabay"):
            if payload.get(p):
                state["keys"][p] = payload[p].strip()
        from qvp.overlay.stock import available_providers

        return jsonify({"stock": available_providers(state["keys"])})

    @app.get("/api/stock/search")
    def stock_search():
        from qvp.overlay.stock import search

        q = (request.args.get("q") or "").strip()
        kind = request.args.get("kind", "image")
        orientation = request.args.get("orientation", "landscape")
        if not q:
            return jsonify([])
        try:
            items = search(q, kind, keys=state["keys"], orientation=orientation)
        except Exception as exc:
            return _bad(exc)
        return jsonify([i.to_dict() for i in items])

    @app.post("/api/stock/download")
    def stock_download():
        from qvp.overlay.stock import credits_for, download

        item = (request.get_json(silent=True) or {}).get("item") or {}
        try:
            path = download(item)
        except Exception as exc:
            return _bad(exc)
        state["media"].add(path)
        return jsonify(
            {
                "kind": item.get("kind", "image"),
                "value": path,
                "credit": credits_for(path),
            }
        )


def _register_preset_routes(app, state, account: str) -> None:
    from flask import jsonify, request

    @app.get("/api/styles")
    def list_styles():
        styles = presets_mod.list_styles(account)
        return jsonify(
            {
                "styles": styles,
                "builtin": [n for n in styles if n in presets_mod.BUILTIN_STYLES],
            }
        )

    @app.post("/api/styles")
    def save_style():
        payload = request.get_json(silent=True) or {}
        try:
            presets_mod.save_style_preset(
                payload.get("name", ""), payload.get("style") or {}, account
            )
        except ValueError as exc:
            return _bad(exc)
        return list_styles()

    @app.delete("/api/styles/<path:name>")
    def delete_style(name):
        try:
            presets_mod.delete_style_preset(name, account)
        except ValueError as exc:
            return _bad(exc)
        return list_styles()


def _register_finish_route(app, finish_event, result) -> None:
    from flask import jsonify, request

    @app.post("/api/finish")
    def finish():
        try:
            style = _parse_style(request.get_json(silent=True))
        except (ValueError, TypeError) as exc:
            return _bad(exc)
        if result is not None:
            result["style"] = style
        if finish_event is not None:
            finish_event.set()
        return jsonify({"ok": True})


def serve_until_finish(
    out_dir: str | None = None,
    style: Style | None = None,
    port: int = 5057,
    *,
    account: str = presets_mod.LOCAL_ACCOUNT,
    open_browser: bool = True,
    finish_label: str = "Save & render",
) -> Style | None:
    """Serve the editor and block until the user saves; returns the style.

    Returns ``None`` if interrupted (Ctrl-C) so the caller keeps its style.
    """
    from werkzeug.serving import make_server

    finished = threading.Event()
    result: dict = {}
    app = create_app(
        out_dir,
        style,
        account=account,
        finish_event=finished,
        result=result,
        finish_label=finish_label,
    )
    server = make_server("127.0.0.1", port, app, threaded=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    url = f"http://127.0.0.1:{port}/"
    print(f"  Style editor: {url}")
    print(f"  Design the look, then click '{finish_label}' (or Ctrl-C to skip).")
    if open_browser:
        import webbrowser

        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        finished.wait()
    except KeyboardInterrupt:
        print("  Style editor interrupted — keeping the current style.")
        return None
    finally:
        server.shutdown()
        thread.join(timeout=5)
    return result.get("style")
