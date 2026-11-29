"""The visual style editor — one Flask page (mirrors ``qvp/audio/editor.py``).

Pick fonts, colours, layout, translations and a background with a live,
server-rendered preview of a real ayah from the run, save named styles,
then Finish.  ``serve_until_finish`` blocks the CLI until Finish and returns
the chosen :class:`~qvp.overlay.style.Style` so rendering can continue.

Preview fidelity: the preview uses the same renderer and the same ffmpeg
background filter chain as the final encode (one frame of it).
"""

from __future__ import annotations

import io
import json
import os
import threading

from qvp.overlay import style_presets as presets_mod
from qvp.overlay.spans import AyahSpan
from qvp.overlay.style import ASPECTS, AYAH_MARKERS, POSITIONS, Style

_DEFAULT_SAMPLES = [(1, 1), (2, 255), (112, 1), (2, 2)]
_PREVIEW_MAX_W = 960
_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def sample_spans(out_dir: str | None, limit: int = 6) -> list[AyahSpan]:
    """A few ayahs to preview: from the run's ``spans.json`` when present."""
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
            spans.append(AyahSpan(s, a, 0, 10_000, confidence=1.0, text=text))
    return spans


class Previewer:
    """Renders preview frames; caches background stills (ffmpeg is slow-ish)."""

    def __init__(self):
        self._bg_cache: dict[str, object] = {}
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

    def render(self, style: Style, span: AyahSpan) -> bytes:
        from PIL import Image

        from qvp.overlay.pipeline import _translations
        from qvp.overlay.render import render_ayah_layer
        from qvp.overlay.spans import RecitationRun
        from qvp.overlay.style import to_render_options, translation_editions

        opts = to_render_options(style)
        tr = _translations(
            [RecitationRun(span.start_ms, span.end_ms, [span])],
            translation_editions(style),
        ).get(span.ref, ())
        layer = render_ayah_layer(span, opts, tr if opts.show_translation else ())
        if style.background.enabled:
            frame = self.background(style).convert("RGBA")
        else:
            frame = _checkerboard(*layer.size)
        frame.alpha_composite(layer)
        frame = frame.convert("RGB")
        if frame.width > _PREVIEW_MAX_W:
            ratio = _PREVIEW_MAX_W / frame.width
            frame = frame.resize(
                (_PREVIEW_MAX_W, int(frame.height * ratio)), Image.LANCZOS
            )
        buf = io.BytesIO()
        frame.save(buf, "JPEG", quality=88)
        return buf.getvalue()


def _checkerboard(w: int, h: int, cell: int = 24):
    """Grey checkerboard standing in for 'transparent' in the preview."""
    import numpy as np
    from PIL import Image

    yy, xx = np.mgrid[0:h, 0:w]
    board = (((yy // cell) + (xx // cell)) % 2).astype(np.uint8)
    grey = np.where(board[..., None] == 1, 52, 40).astype(np.uint8)
    rgb = np.repeat(grey, 3, axis=2)
    return Image.fromarray(rgb, "RGB").convert("RGBA")


# ---- Flask app ---------------------------------------------------------


def create_app(
    out_dir: str | None = None,
    style: Style | None = None,
    *,
    account: str = presets_mod.LOCAL_ACCOUNT,
    finish_event=None,
    result=None,
    previewer: Previewer | None = None,
):
    """Build the editor app.  ``result['style']`` receives the final style."""
    from flask import Flask

    app = Flask(__name__)
    app.json.sort_keys = False  # keep built-in styles first, in their order
    state = {
        "style": style or Style(),
        "samples": sample_spans(out_dir),
        "keys": {},  # stock API keys entered in the page (memory only)
        "previewer": previewer or Previewer(),
    }
    _register_core_routes(app, state)
    _register_asset_routes(app, state)
    _register_stock_routes(app, state)
    _register_preset_routes(app, account)
    _register_finish_route(app, finish_event, result)
    return app


def _parse_style(payload) -> Style:
    return Style.from_dict((payload or {}).get("style") or {})


def _register_core_routes(app, state) -> None:
    from flask import Response, jsonify, request

    @app.get("/")
    def index():
        return Response(_PAGE, mimetype="text/html")

    @app.get("/api/style")
    def get_style():
        return jsonify(state["style"].to_dict())

    @app.get("/api/options")
    def options():
        from qvp.overlay.backgrounds import builtin_list
        from qvp.overlay.fonts import list_fonts
        from qvp.overlay.stock import available_providers
        from qvp.quran.translations import list_editions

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
                    {"ref": s.ref, "words": s.word_count} for s in state["samples"]
                ],
            }
        )

    @app.post("/api/preview")
    def preview():
        payload = request.get_json(silent=True) or {}
        try:
            style = _parse_style(payload)
            ref = payload.get("ref")
            span = next(
                (s for s in state["samples"] if s.ref == ref), state["samples"][0]
            )
            jpg = state["previewer"].render(style, span)
        except Exception as exc:  # surface bad settings to the page
            return jsonify({"error": str(exc)}), 400
        return Response(jpg, mimetype="image/jpeg")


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
            return jsonify({"error": str(exc)}), 400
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
        d = os.path.join(backgrounds_dir(), "uploads")
        os.makedirs(d, exist_ok=True)
        path = os.path.join(d, name)
        f.save(path)
        ext = os.path.splitext(name)[1].lower()
        kind = "image" if ext in _IMAGE_EXTS else "video"
        return jsonify({"kind": kind, "value": path})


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
            return jsonify({"error": str(exc)}), 400
        return jsonify([i.to_dict() for i in items])

    @app.post("/api/stock/download")
    def stock_download():
        from qvp.overlay.stock import download

        item = (request.get_json(silent=True) or {}).get("item") or {}
        try:
            path = download(item)
        except Exception as exc:
            return jsonify({"error": str(exc)}), 400
        return jsonify({"kind": item.get("kind", "image"), "value": path})


def _register_preset_routes(app, account: str) -> None:
    from flask import jsonify, request

    @app.get("/api/styles")
    def list_styles():
        return jsonify(presets_mod.list_styles(account))

    @app.post("/api/styles")
    def save_style():
        payload = request.get_json(silent=True) or {}
        try:
            styles = presets_mod.save_style_preset(
                payload.get("name", ""), payload.get("style") or {}, account
            )
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        return jsonify(styles)

    @app.delete("/api/styles/<path:name>")
    def delete_style(name):
        return jsonify(presets_mod.delete_style_preset(name, account))


def _register_finish_route(app, finish_event, result) -> None:
    from flask import jsonify, request

    @app.post("/api/finish")
    def finish():
        try:
            style = _parse_style(request.get_json(silent=True))
        except (ValueError, TypeError) as exc:
            return jsonify({"error": str(exc)}), 400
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
) -> Style | None:
    """Serve the editor and block until Finish; returns the chosen style.

    Returns ``None`` if interrupted (Ctrl-C) so the caller keeps its style.
    """
    from werkzeug.serving import make_server

    finished = threading.Event()
    result: dict = {}
    app = create_app(
        out_dir, style, account=account, finish_event=finished, result=result
    )
    server = make_server("127.0.0.1", port, app, threaded=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    url = f"http://127.0.0.1:{port}/"
    print(f"  Style editor: {url}")
    print("  Design the look, then click 'Finish & render' (or Ctrl-C to skip).")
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


_PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>QVP — Style</title>
<style>
  :root{--bg:#0b1018;--panel:#101826;--line:#22303f;--text:#e7eef7;--muted:#8fa1b6;--accent:#1f6feb}
  *{box-sizing:border-box}
  body{margin:0;background:var(--bg);color:var(--text);font:14px/1.45 system-ui,sans-serif}
  header{padding:12px 20px;border-bottom:1px solid var(--line);display:flex;
    justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap}
  h1{font-size:17px;margin:0}
  .layout{display:grid;grid-template-columns:380px 1fr;min-height:calc(100vh - 56px)}
  @media(max-width:900px){.layout{grid-template-columns:1fr}}
  aside{border-right:1px solid var(--line);overflow:auto;max-height:calc(100vh - 56px);padding:8px 14px 40px}
  main{padding:18px;display:flex;flex-direction:column;align-items:center;gap:10px}
  details{border-bottom:1px solid var(--line);padding:6px 0}
  summary{cursor:pointer;font-weight:600;padding:6px 0}
  label{display:flex;justify-content:space-between;align-items:center;gap:10px;margin:7px 0;color:var(--muted)}
  label>span{flex:1}
  input[type=range]{width:150px}
  select,input[type=text],input[type=password]{background:#0c141f;color:var(--text);
    border:1px solid var(--line);border-radius:5px;padding:5px 7px;max-width:200px}
  input[type=color]{width:42px;height:26px;border:none;background:none;padding:0}
  button{background:#1b2736;color:var(--text);border:1px solid #2b3b50;border-radius:6px;
    padding:6px 11px;cursor:pointer;font-size:13px}
  button.primary{background:var(--accent);border-color:var(--accent)}
  .row{display:flex;gap:6px;flex-wrap:wrap;align-items:center;margin:6px 0}
  .tiles{display:grid;grid-template-columns:repeat(2,1fr);gap:6px;margin:6px 0}
  .tile{border:1px solid var(--line);border-radius:6px;padding:6px;cursor:pointer;font-size:12px}
  .tile.on{border-color:var(--accent);background:#14223a}
  .stock{display:grid;grid-template-columns:repeat(3,1fr);gap:6px;margin-top:6px}
  .stock img{width:100%;aspect-ratio:16/10;object-fit:cover;border-radius:5px;cursor:pointer;border:2px solid transparent}
  .stock img:hover{border-color:var(--accent)}
  #preview{max-width:100%;max-height:calc(100vh - 140px);border-radius:8px;border:1px solid var(--line);background:#000}
  .muted{color:var(--muted);font-size:12px}
  .err{color:#ff8b8b}
  .chips{display:flex;flex-wrap:wrap;gap:4px;margin:4px 0}
  .chip{background:#14223a;border:1px solid #2b3b50;border-radius:12px;padding:2px 8px;font-size:12px}
  .chip b{cursor:pointer;margin-left:6px;color:var(--muted)}
</style></head><body>
<header>
  <h1>Style the video</h1>
  <div class="row">
    <select id="presetSel"></select>
    <button id="applyPreset">Apply</button>
    <input type="text" id="presetName" placeholder="Save as…">
    <button id="savePreset">Save</button>
    <button id="delPreset">Delete</button>
    <button class="primary" id="finish">Finish &amp; render</button>
  </div>
</header>
<div class="layout">
<aside id="controls">
  <details open><summary>Canvas &amp; layout</summary>
    <label><span>Aspect</span><select data-k="aspect" id="aspect"></select></label>
    <label><span>Text position</span><select data-k="position" id="position"></select></label>
    <label><span>Preview ayah</span><select id="sample"></select></label>
  </details>
  <details open><summary>Background</summary>
    <label><span>Type</span><select id="bgKind">
      <option value="none">None (transparent overlay)</option>
      <option value="builtin">Built-in</option><option value="color">Solid colour</option>
      <option value="gradient">Gradient</option><option value="image">My image</option>
      <option value="video">My video</option></select></label>
    <div id="bgBuiltin" class="tiles"></div>
    <div id="bgColor"><label><span>Colour</span><input type="color" id="bgC1" value="#0b1a2a"></label>
      <label id="bgC2wrap"><span>Second colour</span><input type="color" id="bgC2" value="#3a2a10"></label></div>
    <div id="bgFile"><div class="row"><input type="file" id="bgUpload" accept="image/*,video/*">
      </div><div class="muted" id="bgPath"></div></div>
    <label><span>Darken</span><input type="range" min="0" max="0.9" step="0.05" id="bgDim"></label>
    <label><span>Blur</span><input type="range" min="0" max="30" step="1" id="bgBlur"></label>
    <label><span>Slow zoom (images)</span><input type="checkbox" id="bgZoom"></label>
    <details><summary class="muted">Stock photos &amp; videos (Pexels / Pixabay)</summary>
      <div id="stockKeys"><div class="muted">Free API keys: pexels.com/api, pixabay.com/api/docs. Kept in memory only.</div>
        <label><span>Pexels key</span><input type="password" id="kPexels"></label>
        <label><span>Pixabay key</span><input type="password" id="kPixabay"></label>
        <button id="saveKeys">Use keys</button></div>
      <div class="row"><input type="text" id="stockQ" placeholder="mosque, night sky, clouds…">
        <select id="stockKind"><option value="image">Photos</option><option value="video">Videos</option></select>
        <button id="stockGo">Search</button></div>
      <div class="muted" id="stockMsg"></div><div class="stock" id="stockRes"></div>
    </details>
  </details>
  <details open><summary>Arabic text</summary>
    <label><span>Font</span><select data-k="arabic_font" class="fontSel" data-script="arabic"></select></label>
    <div class="row"><input type="file" id="fontUpload" accept=".ttf,.otf"><span class="muted">add your own font</span></div>
    <label><span>Size</span><input type="range" min="34" max="120" data-k="arabic_size" data-num></label>
    <label><span>Colour</span><input type="color" data-k="arabic_color"></label>
  </details>
  <details open><summary>Translations</summary>
    <div class="chips" id="trChips"></div>
    <div class="row"><select id="trAdd"></select><button id="trAddBtn">Add</button></div>
    <label><span>Transliteration</span><input type="checkbox" data-k="transliteration"></label>
    <label><span>Font (Latin)</span><select data-k="translation_font" class="fontSel" data-script="latin"></select></label>
    <label><span>Size</span><input type="range" min="16" max="60" data-k="translation_size" data-num></label>
    <label><span>Colour</span><input type="color" data-k="translation_color"></label>
  </details>
  <details><summary>Effects</summary>
    <label><span>Shadow</span><input type="checkbox" data-k="shadow"></label>
    <label><span>Outline width</span><input type="range" min="0" max="8" data-k="outline_width" data-num></label>
    <label><span>Outline colour</span><input type="color" data-k="outline_color"></label>
    <label><span>Glow</span><input type="range" min="0" max="30" data-k="glow" data-num></label>
    <label><span>Glow colour</span><input type="color" data-k="glow_color"></label>
    <label><span>Panel behind text</span><input type="checkbox" data-k="panel"></label>
    <label><span>Panel colour</span><input type="color" data-k="panel_color"></label>
    <label><span>Panel opacity</span><input type="range" min="0" max="1" step="0.05" data-k="panel_opacity" data-num></label>
    <label><span>Panel corners</span><input type="range" min="0" max="60" data-k="panel_radius" data-num></label>
    <label><span>Fade (ms)</span><input type="range" min="0" max="1000" step="50" data-k="fade_ms" data-num></label>
  </details>
  <details open><summary>Labels</summary>
    <label><span>Surah name header</span><input type="checkbox" data-k="surah_header"></label>
    <label><span>Ayah number</span><select data-k="ayah_marker" id="marker"></select></label>
  </details>
</aside>
<main>
  <img id="preview" alt="preview">
  <div class="muted" id="status">Loading…</div>
</main>
</div>
<script>
const $=s=>document.querySelector(s);
let style={}, opts={}, timer=null, seq=0;
const MARKER_LABELS={label:'Above ("2:255")',inline:'Inline (﴿٢٥٥﴾)',none:'Hidden'};
async function j(url,o){const r=await fetch(url,o);const d=await r.json().catch(()=>({}));if(!r.ok)throw new Error(d.error||r.statusText);return d}
function fill(sel,items,label){sel.innerHTML='';for(const it of items){const o=document.createElement('option');
  o.value=typeof it==='string'?it:it.value;o.textContent=label?label(it):(typeof it==='string'?it:it.label);sel.appendChild(o)}}
function bindInputs(){
  document.querySelectorAll('[data-k]').forEach(el=>{
    const k=el.dataset.k, v=style[k];
    if(el.type==='checkbox') el.checked=!!v; else el.value=(v??'');
    el.oninput=el.onchange=()=>{style[k]=el.type==='checkbox'?el.checked:(el.dataset.num!==undefined?Number(el.value):el.value);schedule()};
  });
  const bg=style.background; $('#bgKind').value=bg.kind; $('#bgDim').value=bg.dim; $('#bgBlur').value=bg.blur; $('#bgZoom').checked=bg.zoom;
  if(bg.kind==='color') $('#bgC1').value=bg.value||'#0b1a2a';
  if(bg.kind==='gradient'){const [a,b]=(bg.value||'#0b1a2a,#3a2a10').split(',');$('#bgC1').value=a;$('#bgC2').value=b}
  showBg(); renderChips();
}
function showBg(){const k=style.background.kind;
  $('#bgBuiltin').style.display=k==='builtin'?'grid':'none';
  $('#bgColor').style.display=(k==='color'||k==='gradient')?'block':'none';
  $('#bgC2wrap').style.display=k==='gradient'?'flex':'none';
  $('#bgFile').style.display=(k==='image'||k==='video')?'block':'none';
  $('#bgPath').textContent=(k==='image'||k==='video')?(style.background.value||'Choose a file'):'';
  document.querySelectorAll('#bgBuiltin .tile').forEach(t=>t.classList.toggle('on',k==='builtin'&&t.dataset.v===style.background.value));
}
function setBg(patch){Object.assign(style.background,patch);showBg();schedule()}
$('#bgKind').onchange=e=>{const k=e.target.value;const p={kind:k};
  if(k==='builtin')p.value=opts.builtins[0].name; if(k==='color')p.value=$('#bgC1').value;
  if(k==='gradient')p.value=$('#bgC1').value+','+$('#bgC2').value; if(k==='image'||k==='video'||k==='none')p.value='';
  setBg(p)};
$('#bgC1').oninput=$('#bgC2').oninput=()=>{const k=style.background.kind;
  setBg({value:k==='gradient'?$('#bgC1').value+','+$('#bgC2').value:$('#bgC1').value})};
$('#bgDim').oninput=e=>setBg({dim:Number(e.target.value)});
$('#bgBlur').oninput=e=>setBg({blur:Number(e.target.value)});
$('#bgZoom').onchange=e=>setBg({zoom:e.target.checked});
$('#bgUpload').onchange=async e=>{const f=e.target.files[0];if(!f)return;const fd=new FormData();fd.append('file',f);
  status('Uploading…');try{const r=await j('/api/backgrounds/upload',{method:'POST',body:fd});$('#bgKind').value=r.kind;setBg(r)}catch(x){status(x.message,true)}};
$('#fontUpload').onchange=async e=>{const f=e.target.files[0];if(!f)return;const fd=new FormData();fd.append('file',f);
  try{const r=await j('/api/fonts/upload',{method:'POST',body:fd});opts.fonts.push({name:r.name,script:'any',custom:true,installed:true});
    fillFonts();style.arabic_font=r.name;bindInputs();schedule()}catch(x){status(x.message,true)}};
function fillFonts(){document.querySelectorAll('.fontSel').forEach(sel=>{const script=sel.dataset.script;
  const list=opts.fonts.filter(f=>f.script===script||f.custom||(script==='latin'&&f.script==='arabic'));
  fill(sel,[{value:'',label:'Auto'},...list.map(f=>({value:f.name,label:f.name+(f.custom?' (yours)':f.installed?'':' ↓')}))]);
  sel.value=style[sel.dataset.k]||''})}
function edName(id){const e=opts.editions.find(e=>e.id===id);return e?`${e.language.toUpperCase()} · ${e.name}`:id}
function renderChips(){const c=$('#trChips');c.innerHTML='';(style.translations||[]).forEach((id,i)=>{
  const s=document.createElement('span');s.className='chip';s.textContent=edName(id);const b=document.createElement('b');b.textContent='×';
  b.onclick=()=>{style.translations.splice(i,1);renderChips();schedule()};s.appendChild(b);c.appendChild(s)});
  if(!(style.translations||[]).length)c.innerHTML='<span class="muted">No translation</span>'}
$('#trAddBtn').onclick=()=>{const id=$('#trAdd').value;style.translations=style.translations||[];
  if(id&&!style.translations.includes(id)){style.translations.push(id);renderChips();schedule()}};
async function saveKeys(){try{const r=await j('/api/stock/keys',{method:'POST',headers:{'Content-Type':'application/json'},
  body:JSON.stringify({pexels:$('#kPexels').value,pixabay:$('#kPixabay').value})});opts.stock=r.stock;stockMsg()}catch(x){$('#stockMsg').textContent=x.message}}
function stockMsg(){$('#stockMsg').textContent=opts.stock.length?'Searching: '+opts.stock.join(', '):'Add a free API key to search stock media.'}
$('#saveKeys').onclick=saveKeys;
$('#stockGo').onclick=async()=>{const q=$('#stockQ').value.trim();if(!q)return;$('#stockMsg').textContent='Searching…';
  const orient=(style.aspect==='9:16'||style.aspect==='4:5')?'portrait':'landscape';
  try{const items=await j(`/api/stock/search?q=${encodeURIComponent(q)}&kind=${$('#stockKind').value}&orientation=${orient}`);
    const box=$('#stockRes');box.innerHTML='';$('#stockMsg').textContent=items.length+' results — click one to use it';
    for(const it of items){const im=document.createElement('img');im.src=it.thumb;im.title=`${it.author} · ${it.provider}`;
      im.onclick=async()=>{$('#stockMsg').textContent='Downloading…';try{const r=await j('/api/stock/download',{method:'POST',
        headers:{'Content-Type':'application/json'},body:JSON.stringify({item:it})});$('#bgKind').value=r.kind;setBg(r);
        $('#stockMsg').textContent='Using '+it.provider+' media by '+it.author}catch(x){$('#stockMsg').textContent=x.message}};box.appendChild(im)}
  }catch(x){$('#stockMsg').textContent=x.message}};
function status(t,err){const s=$('#status');s.textContent=t;s.className=err?'err':'muted'}
function schedule(){clearTimeout(timer);timer=setTimeout(preview,250)}
async function preview(){const my=++seq;status('Rendering…');
  try{const r=await fetch('/api/preview',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({style,ref:$('#sample').value})});
    if(!r.ok){const d=await r.json();throw new Error(d.error)}
    const b=await r.blob();if(my!==seq)return;$('#preview').src=URL.createObjectURL(b);
    status(style.background.kind==='none'?'Transparent overlay (.mov) — checkerboard = see-through':'Video with background (.mp4)')
  }catch(x){if(my===seq)status(x.message,true)}}
async function loadPresets(){const p=await j('/api/styles');opts.presets=p;fill($('#presetSel'),Object.keys(p))}
$('#applyPreset').onclick=()=>{const p=opts.presets[$('#presetSel').value];if(!p)return;style=JSON.parse(JSON.stringify(p));fillFonts();bindInputs();schedule()};
$('#savePreset').onclick=async()=>{const name=$('#presetName').value.trim();if(!name)return status('Enter a name to save',true);
  try{opts.presets=await j('/api/styles',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({name,style})});
    fill($('#presetSel'),Object.keys(opts.presets));$('#presetSel').value=name;status('Saved "'+name+'"')}catch(x){status(x.message,true)}};
$('#delPreset').onclick=async()=>{const name=$('#presetSel').value;opts.presets=await j('/api/styles/'+encodeURIComponent(name),{method:'DELETE'});
  fill($('#presetSel'),Object.keys(opts.presets))};
$('#finish').onclick=async()=>{try{await j('/api/finish',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({style})});
  document.body.innerHTML='<div style="padding:40px;font:16px system-ui">Style saved — rendering in the terminal. You can close this tab.</div>'}catch(x){status(x.message,true)}};
(async()=>{opts=await j('/api/options');style=await j('/api/style');
  fill($('#aspect'),opts.aspects);fill($('#position'),opts.positions);fill($('#marker'),opts.markers.map(m=>({value:m,label:MARKER_LABELS[m]})));
  fill($('#sample'),opts.samples.map(s=>({value:s.ref,label:s.ref+' ('+s.words+' words)'})));
  fill($('#trAdd'),opts.editions.map(e=>({value:e.id,label:edName(e.id)})));
  const tiles=$('#bgBuiltin');for(const b of opts.builtins){const t=document.createElement('div');t.className='tile';t.dataset.v=b.name;
    t.innerHTML=`<b>${b.name}</b><br><span class="muted">${b.description}</span>`;t.onclick=()=>setBg({kind:'builtin',value:b.name});tiles.appendChild(t)}
  $('#sample').onchange=schedule;fillFonts();bindInputs();stockMsg();await loadPresets();preview()})();
</script></body></html>
"""
