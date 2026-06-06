"""Phase 3 — the single review screen.

One Flask page that loads the detected ayah spans (``spans.json``) for an
output directory and lets a human verify them before the final render:

* a proportional **timeline** of spans over the recording, coloured by
  confidence (low-confidence spans pre-flagged);
* an editable **table** — fix ``surah:ayah``, nudge start/end, or drop a
  false positive;
* per-span **playback** of the source audio to check boundaries by ear;
* **submit** persists the edits and re-derives ``runs.json`` / ``cuts.json``.

Confidence-gated: :func:`needs_review` lets the pipeline skip this screen
entirely when every span is already confident.

Run it against an existing output directory::

    python -m qvp.overlay.review --out-dir output --port 5055
"""

from __future__ import annotations

import json
import os

from qvp.overlay.montage import assign_rakats, merge_spans_into_runs
from qvp.overlay.spans import AyahSpan, build_edl

DEFAULT_THRESHOLD = 0.80


# ---- Persistence helpers (pure, unit-testable) ------------------------


def load_spans(out_dir: str) -> list[AyahSpan]:
    """Read ``spans.json`` from ``out_dir`` into :class:`AyahSpan` objects."""
    path = os.path.join(out_dir, "spans.json")
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    return [_span_from_dict(d) for d in raw]


# Single source of truth for span (de)serialization lives on the dataclass.
_span_from_dict = AyahSpan.from_dict


def needs_review(spans: list[AyahSpan], threshold: float = DEFAULT_THRESHOLD) -> bool:
    """True if any kept span is below ``threshold`` (so a human should look).

    An empty span list also returns True — nothing was detected, which is
    itself worth a look.
    """
    kept = [s for s in spans if not s.drop]
    if not kept:
        return True
    return any(s.confidence < threshold for s in kept)


def apply_edits(out_dir: str, edited: list[dict]) -> dict:
    """Persist edited spans and re-derive ``runs.json`` + ``cuts.json``.

    For each edited span the canonical Arabic text and word count are
    refreshed from the corpus (so a corrected ``surah:ayah`` renders the
    right verse), and confidence is set to 1.0 to mark it human-verified.

    Returns a summary dict (``n_spans`` kept, ``n_runs``, ``total_recitation``).
    """
    spans = [_span_from_dict(d) for d in edited]
    _refresh_from_corpus(spans)

    # Persist the full edited list (including dropped, so re-runs are stable).
    _save(os.path.join(out_dir, "spans.json"), [s.to_dict() for s in spans])

    runs = merge_spans_into_runs(spans)  # drops excluded inside
    assign_rakats(runs)
    _save(os.path.join(out_dir, "runs.json"), [r.to_dict() for r in runs])

    source = _source_audio(out_dir)
    edl = build_edl(source, runs)
    _save(os.path.join(out_dir, "cuts.json"), edl)

    return {
        "n_spans": sum(1 for s in spans if not s.drop),
        "n_runs": len(runs),
        "total_recitation": edl["total_recitation"],
    }


def _refresh_from_corpus(spans: list[AyahSpan]) -> None:
    """Refresh canonical text/word_count for human-edited spans, in place."""
    from qvp.overlay.corpus import load_corpus
    from qvp.quran.text_utils import normalize_arabic

    corpus = load_corpus()
    for s in spans:
        text = corpus.verse_text.get((s.surah, s.ayah))
        if text is not None:
            s.text = text
            s.word_count = len(normalize_arabic(text).split()) or s.word_count
            s.confidence = 1.0  # human-verified


def _source_audio(out_dir: str) -> str:
    """Best-effort source audio path: from cuts.json, else a known fallback."""
    cuts = os.path.join(out_dir, "cuts.json")
    if os.path.exists(cuts):
        with open(cuts, encoding="utf-8") as f:
            src = json.load(f).get("source")
        if src:
            return src
    return os.path.join(out_dir, "recitation_audio.m4a")


def _save(path: str, data) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


# ---- Flask app --------------------------------------------------------


def create_app(out_dir: str, threshold: float = DEFAULT_THRESHOLD, finish_event=None):
    """Build the Flask review app bound to ``out_dir``.

    ``finish_event`` (a ``threading.Event``) is set when the user clicks
    "Finish & render", so :func:`serve_until_finish` can return control to a
    waiting CLI.
    """
    from flask import Flask, abort, jsonify, render_template_string, request, send_file

    app = Flask(__name__)
    app.config["OUT_DIR"] = out_dir
    app.config["THRESHOLD"] = threshold

    @app.get("/")
    def index():
        return render_template_string(_PAGE, threshold=threshold)

    @app.get("/api/state")
    def state():
        spans = load_spans(out_dir)
        total = max((s.end_ms for s in spans), default=0)
        return jsonify(
            {
                "spans": [s.to_dict() for s in spans],
                "duration_ms": total,
                "threshold": threshold,
                "needs_review": needs_review(spans, threshold),
            }
        )

    @app.post("/api/spans")
    def save():
        payload = request.get_json(silent=True) or {}
        edited = payload.get("spans")
        if not isinstance(edited, list):
            abort(400, "expected JSON body with a 'spans' list")
        return jsonify(apply_edits(out_dir, edited))

    @app.post("/api/finish")
    def finish():
        if finish_event is not None:
            finish_event.set()
        return jsonify({"ok": True})

    @app.get("/audio")
    def audio():
        path = _source_audio(out_dir)
        if not os.path.isfile(path):
            abort(404, "source audio not available")
        return send_file(path)

    return app


def serve_until_finish(
    out_dir: str,
    port: int = 5055,
    threshold: float = DEFAULT_THRESHOLD,
    open_browser: bool = True,
) -> None:
    """Serve the review screen and block until the user clicks Finish.

    Runs the Flask app on a background thread so the main thread can wait on
    the finish event, then shuts the server down and returns — letting a CLI
    continue to the render stage. Ctrl-C also returns (keeping current spans).
    """
    import threading

    from werkzeug.serving import make_server

    finished = threading.Event()
    app = create_app(out_dir, threshold, finish_event=finished)
    server = make_server("127.0.0.1", port, app)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    url = f"http://127.0.0.1:{port}/"
    print(f"  Review screen: {url}")
    print("  Edit spans, then click 'Finish & render' (or Ctrl-C to skip).")
    if open_browser:
        import webbrowser

        threading.Timer(0.6, lambda: webbrowser.open(url)).start()

    try:
        finished.wait()
    except KeyboardInterrupt:
        print("  Review interrupted — continuing with current spans.")
    finally:
        server.shutdown()
        thread.join(timeout=5)


def serve(
    out_dir: str,
    port: int = 5055,
    threshold: float = DEFAULT_THRESHOLD,
    open_browser: bool = True,
) -> None:
    """Launch the review server standalone (blocking, no finish signal)."""
    app = create_app(out_dir, threshold)
    url = f"http://127.0.0.1:{port}/"
    print(f"  Review screen: {url}  (Ctrl-C to stop)")
    if open_browser:
        import threading
        import webbrowser

        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    app.run(port=port)


# Single-file page: timeline + editable table + per-span playback.
_PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>QVP — Review recitation</title>
<style>
  body{margin:0;background:#0b1018;color:#e7eef7;font:15px/1.5 system-ui,sans-serif}
  header{padding:16px 22px;border-bottom:1px solid #22303f;display:flex;
    justify-content:space-between;align-items:center;gap:12px}
  h1{font-size:18px;margin:0}
  .wrap{padding:18px 22px;max-width:1100px;margin:0 auto}
  #timeline{position:relative;height:54px;background:#0f1722;border:1px solid #22303f;
    border-radius:8px;overflow:hidden;margin:12px 0 20px}
  .blk{position:absolute;top:6px;height:42px;border-radius:4px;cursor:pointer;
    font-size:11px;color:#04181f;padding:2px 4px;overflow:hidden;white-space:nowrap}
  table{width:100%;border-collapse:collapse;font-size:14px}
  th,td{border:1px solid #22303f;padding:6px 8px;text-align:left}
  th{background:#0f1722}
  input{background:#0c141f;color:#e7eef7;border:1px solid #22303f;border-radius:5px;
    padding:4px 6px;width:6.5em}
  tr.flag td{background:#2a230f}
  tr.drop td{opacity:.45;text-decoration:line-through}
  button{background:#1b2736;color:#e7eef7;border:1px solid #2b3b50;border-radius:6px;
    padding:7px 14px;cursor:pointer}
  button.primary{background:#1f6feb;border-color:#1f6feb}
  .pill{font-size:12px;color:#9fb0c4}
  #status{margin-left:10px;color:#3ddc84}
</style></head><body>
<header>
  <h1>Review recitation spans</h1>
  <div><span class="pill">conf &lt; {{threshold}} flagged</span>
    <button onclick="save()">Save &amp; re-derive</button>
    <button class="primary" onclick="finish()">Finish &amp; render</button>
    <span id="status"></span></div>
</header>
<div class="wrap">
  <div id="timeline"></div>
  <audio id="au" src="/audio" preload="none"></audio>
  <table><thead><tr><th>#</th><th>surah:ayah</th><th>start (s)</th><th>end (s)</th>
    <th>conf</th><th>play</th><th>drop</th></tr></thead>
    <tbody id="rows"></tbody></table>
</div>
<script>
let SPANS=[], DUR=1, TH={{threshold}};
const $=s=>document.querySelector(s), rows=$('#rows'), tl=$('#timeline'), au=$('#au');
const col=c=>c>=0.8?'#3ddc84':c>=0.5?'#f5b94a':'#ff6b6b';
async function load(){
  const r=await fetch('/api/state'); const d=await r.json();
  SPANS=d.spans; DUR=d.duration_ms||1; TH=d.threshold; render();
}
function render(){
  tl.innerHTML=''; rows.innerHTML='';
  SPANS.forEach((s,i)=>{
    const b=document.createElement('div'); b.className='blk';
    b.style.left=(100*s.start_ms/DUR)+'%';
    b.style.width=Math.max(0.4,100*(s.end_ms-s.start_ms)/DUR)+'%';
    b.style.background=col(s.confidence); b.style.opacity=s.drop?0.3:1;
    b.title=s.ref+'  ('+s.confidence+')'; b.textContent=s.ref;
    b.onclick=()=>play(i); tl.appendChild(b);
    const tr=document.createElement('tr');
    tr.className=(s.drop?'drop ':'')+(s.confidence<TH?'flag':'');
    tr.innerHTML=`<td>${i+1}</td>
      <td><input value="${s.surah}:${s.ayah}" onchange="edRef(${i},this.value)"></td>
      <td><input value="${(s.start_ms/1000).toFixed(2)}" onchange="edMs(${i},'start_ms',this.value)"></td>
      <td><input value="${(s.end_ms/1000).toFixed(2)}" onchange="edMs(${i},'end_ms',this.value)"></td>
      <td style="color:${col(s.confidence)}">${s.confidence}</td>
      <td><button onclick="play(${i})">▶</button></td>
      <td><input type="checkbox" ${s.drop?'checked':''} onchange="SPANS[${i}].drop=this.checked;render()"></td>`;
    rows.appendChild(tr);
  });
}
function edRef(i,v){const m=v.split(':');if(m.length===2){SPANS[i].surah=+m[0];SPANS[i].ayah=+m[1];}}
function edMs(i,k,v){const ms=Math.round(parseFloat(v)*1000);if(!isNaN(ms))SPANS[i][k]=ms;render();}
let stopAt=0;
function play(i){const s=SPANS[i];au.currentTime=s.start_ms/1000;stopAt=s.end_ms/1000;au.play();}
au.ontimeupdate=()=>{if(au.currentTime>=stopAt)au.pause();};
async function save(){
  $('#status').textContent='saving…';
  const r=await fetch('/api/spans',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({spans:SPANS})});
  const d=await r.json();
  $('#status').textContent=`saved · ${d.n_runs} runs · ${d.total_recitation}`;
  load();
}
async function finish(){
  await save();
  await fetch('/api/finish',{method:'POST'});
  $('#status').textContent='rendering… you can close this tab';
}
load();
</script></body></html>"""


def main(argv: list[str] | None = None) -> int:
    import argparse

    p = argparse.ArgumentParser(prog="qvp review", description=__doc__)
    p.add_argument("--out-dir", default="output", help="pipeline output directory")
    p.add_argument("--port", type=int, default=5055)
    p.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    p.add_argument("--no-browser", action="store_true")
    args = p.parse_args(argv)
    serve(args.out_dir, args.port, args.threshold, open_browser=not args.no_browser)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
