"""The interactive audio editor — one Flask page (mirrors ``overlay/review.py``).

Replaces the manual Audacity step: load a recording, tune the cleanup effects
with a live waveform and exact server-rendered A/B preview, save/apply named
presets, then Finish. ``serve_until_finish`` blocks the CLI until the user
clicks Finish and returns the chosen ``{effects, noise_region}`` so the pipeline
can clean the full file and continue.

Preview fidelity: the ``/api/preview`` endpoint renders a short selected window
through the *same* :func:`process_audio` used for the final clean, so what you
hear is what you get (modulo whole-file LUFS, approximate on a window).
"""

from __future__ import annotations

import io
import os
from pathlib import Path

from qvp.audio import presets as presets_mod
from qvp.audio.effects_chain import (
    audio_to_numpy,
    default_effects,
    load_audio,
    process_audio,
    resolve_effects,
)

_AUDIO_MIMETYPES = {
    ".wav": "audio/wav",
    ".mp3": "audio/mpeg",
    ".m4a": "audio/mp4",
    ".aac": "audio/aac",
    ".ogg": "audio/ogg",
    ".opus": "audio/opus",
    ".flac": "audio/flac",
    ".webm": "audio/webm",
}


def _render_window(
    source: str, start_ms: int, end_ms: int, effects: dict, noise_region
):
    """Render one window of *source* through the real chain → in-memory WAV."""
    audio = load_audio(source)
    if end_ms <= start_ms:
        end_ms = len(audio)
    start_ms = max(0, start_ms)
    end_ms = min(len(audio), end_ms)

    profile = None
    if noise_region and (effects.get("noise_reduction") or {}).get("enabled"):
        ns = max(0, int(noise_region.get("start_ms", 0)))
        ne = min(len(audio), int(noise_region.get("end_ms", 0)))
        if ne > ns:
            profile, _ = audio_to_numpy(audio[ns:ne])

    processed = process_audio(audio[start_ms:end_ms], resolve_effects(effects), profile)
    buf = io.BytesIO()
    processed.export(buf, format="wav")
    buf.seek(0)
    return buf


def create_app(
    source: str,
    *,
    account: str = presets_mod.LOCAL_ACCOUNT,
    finish_event=None,
    result=None,
):
    """Build the Flask editor app bound to a single *source* recording.

    ``result`` (a dict) receives the chosen ``effects`` / ``noise_region`` when
    the user clicks Finish; ``finish_event`` is set so the CLI can resume.
    """
    from flask import Flask

    app = Flask(__name__)
    app.config["SOURCE"] = source
    _register_audio_routes(app, source)
    _register_preset_routes(app, account)
    _register_session_routes(app, source, account, finish_event, result)
    return app


def _register_audio_routes(app, source: str) -> None:
    """Waveform peaks, range-served raw audio, and exact windowed preview."""
    from flask import jsonify, request, send_file

    @app.get("/api/audio/peaks")
    def peaks():
        from qvp.audio.peaks import compute_peaks

        try:
            pps = max(1, min(int(request.args.get("pps", 20)), 200))
        except (TypeError, ValueError):
            pps = 20
        return jsonify(compute_peaks(source, pixels_per_second=pps))

    @app.get("/api/audio/raw")
    def raw():
        mime = _AUDIO_MIMETYPES.get(
            Path(source).suffix.lower(), "application/octet-stream"
        )
        return send_file(source, mimetype=mime, conditional=True)

    @app.post("/api/preview")
    def preview():
        payload = request.get_json(silent=True) or {}
        buf = _render_window(
            source,
            int(payload.get("start_ms", 0)),
            int(payload.get("end_ms", 0)),
            payload.get("effects") or {},
            payload.get("noise_region"),
        )
        return send_file(buf, mimetype="audio/wav", download_name="preview.wav")


def _register_preset_routes(app, account: str) -> None:
    """List / save / delete named presets for *account*."""
    from flask import abort, jsonify, request

    @app.get("/api/presets")
    def get_presets():
        return jsonify(presets_mod.list_presets(account))

    @app.post("/api/presets")
    def save_preset():
        payload = request.get_json(silent=True) or {}
        try:
            updated = presets_mod.save_preset(
                payload.get("name", ""), payload.get("effects") or {}, account
            )
        except ValueError as exc:
            abort(400, str(exc))
        return jsonify(updated)

    @app.post("/api/presets/delete")
    def delete_preset():
        payload = request.get_json(silent=True) or {}
        return jsonify(presets_mod.delete_preset(payload.get("name", ""), account))


def _register_session_routes(app, source, account, finish_event, result) -> None:
    """The page, initial state, and Finish (records chosen settings)."""
    from flask import jsonify, render_template_string, request

    @app.get("/")
    def index():
        return render_template_string(_PAGE)

    @app.get("/api/state")
    def state():
        return jsonify(
            {
                "name": os.path.basename(source),
                "effects": default_effects(),
                "presets": presets_mod.list_presets(account),
                "builtins": list(presets_mod.BUILTIN_PRESETS),
            }
        )

    @app.post("/api/finish")
    def finish():
        payload = request.get_json(silent=True) or {}
        if result is not None:
            result["effects"] = payload.get("effects") or {}
            result["noise_region"] = payload.get("noise_region")
        if finish_event is not None:
            finish_event.set()
        return jsonify({"ok": True})


def serve_until_finish(
    source: str,
    port: int = 5056,
    *,
    account: str = presets_mod.LOCAL_ACCOUNT,
    open_browser: bool = True,
) -> dict | None:
    """Serve the editor and block until Finish. Returns the chosen settings.

    Returns ``{"effects": ..., "noise_region": ...}`` on Finish, or ``None`` if
    interrupted (Ctrl-C) so the caller can fall back to defaults / skip.
    """
    import threading

    from werkzeug.serving import make_server

    finished = threading.Event()
    result: dict = {}
    app = create_app(source, account=account, finish_event=finished, result=result)
    server = make_server("127.0.0.1", port, app)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    url = f"http://127.0.0.1:{port}/"
    print(f"  Audio editor: {url}")
    print("  Tune effects, then click 'Finish & clean' (or Ctrl-C to skip).")
    if open_browser:
        import webbrowser

        threading.Timer(0.6, lambda: webbrowser.open(url)).start()

    try:
        finished.wait()
    except KeyboardInterrupt:
        print("  Editor interrupted — skipping audio cleanup.")
        return None
    finally:
        server.shutdown()
        thread.join(timeout=5)

    return result or None


# Single-file page: waveform + effect sliders + exact A/B preview + presets.
_PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>QVP — Edit audio</title>
<script src="https://unpkg.com/wavesurfer.js@7.8.10/dist/wavesurfer.min.js"></script>
<script src="https://unpkg.com/wavesurfer.js@7.8.10/dist/plugins/regions.min.js"></script>
<script src="https://unpkg.com/wavesurfer.js@7.8.10/dist/plugins/timeline.min.js"></script>
<style>
  body{margin:0;background:#0b1018;color:#e7eef7;font:15px/1.5 system-ui,sans-serif}
  header{padding:14px 22px;border-bottom:1px solid #22303f;display:flex;
    justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap}
  h1{font-size:18px;margin:0}
  .wrap{padding:16px 22px;max-width:1100px;margin:0 auto}
  #wave{background:#0f1722;border:1px solid #22303f;border-radius:8px;padding:4px}
  .bar{display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin:12px 0}
  button{background:#1b2736;color:#e7eef7;border:1px solid #2b3b50;border-radius:6px;
    padding:7px 12px;cursor:pointer;font-size:13px}
  button.primary{background:#1f6feb;border-color:#1f6feb}
  button:disabled{opacity:.5;cursor:default}
  select,input[type=text]{background:#0c141f;color:#e7eef7;border:1px solid #22303f;
    border-radius:5px;padding:5px 7px}
  .pill{font-size:12px;color:#9fb0c4}
  #status{color:#3ddc84;font-size:13px}
  .fx{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-top:8px}
  @media(max-width:760px){.fx{grid-template-columns:1fr}}
  .card{background:#0f1722;border:1px solid #22303f;border-radius:10px;padding:11px 13px}
  .card.off{opacity:.5}
  .card h3{margin:0;font-size:14px;display:flex;align-items:center;gap:8px}
  .row{display:flex;justify-content:space-between;font-size:12.5px;color:#b8c4d2;margin:7px 0 2px}
  .row b{color:#7fb3ff;font-weight:600}
  input[type=range]{width:100%;accent-color:#1f6feb}
  .note{font-size:11px;color:#9fb0c4}
</style></head><body>
<header>
  <h1>Edit audio — <span id="fname" class="pill"></span></h1>
  <div class="bar" style="margin:0">
    <span class="pill">Preset</span>
    <select id="presets"></select>
    <button onclick="applyPreset()">Apply</button>
    <button onclick="savePreset()">Save as…</button>
    <button onclick="delPreset()">Delete</button>
  </div>
</header>
<div class="wrap">
  <div id="wave"></div>
  <div class="bar">
    <button onclick="playWin()">▶ Play window</button>
    <button onclick="playOriginal()">▶ Original</button>
    <button class="primary" onclick="renderExact()" id="rbtn">⟳ Render &amp; play preview</button>
    <span id="win" class="pill"></span>
    <span class="note">gold region = noise sample (drag it over a silent gap)</span>
    <span id="status"></span>
  </div>
  <div id="fx" class="fx"></div>
  <div class="bar" style="margin-top:18px">
    <button class="primary" onclick="finish()">Finish &amp; clean →</button>
    <span class="note">applies these effects to the whole recording, then continues the pipeline</span>
  </div>
  <audio id="exact" style="display:none"></audio>
</div>
<script>
const $=s=>document.querySelector(s);
let FX={}, PRESETS={}, BUILTINS=[], ws, regions, audition, noiseR, ready=false;

const DEFS=[
 {k:'noise_reduction',label:'Noise reduction',
   bools:[['stationary','Stationary (constant hum)']],
   sl:[['prop_decrease','Amount',0,1,0.05]]},
 {k:'highpass_filter',label:'High-pass',sl:[['cutoff_hz','Cutoff Hz',20,300,1]]},
 {k:'bass',label:'Bass (low shelf)',sl:[['gain_db','Gain dB',-15,15,0.5],['cutoff_hz','Freq Hz',50,500,5]]},
 {k:'treble',label:'Treble (high shelf)',sl:[['gain_db','Gain dB',-15,15,0.5],['cutoff_hz','Freq Hz',1000,12000,100]]},
 {k:'compressor',label:'Compressor',sl:[['threshold_db','Threshold dB',-60,0,1],['ratio','Ratio',1,20,0.5],['attack_ms','Attack ms',0,200,1],['release_ms','Release ms',10,1000,10]]},
 {k:'eq',label:'Parametric EQ',sl:[['presence_boost_db','Presence dB',-12,12,0.5],['presence_boost_hz','Presence Hz',1000,8000,100],['warmth_boost_db','Warmth dB',-12,12,0.5],['warmth_boost_hz','Warmth Hz',100,500,10]]},
 {k:'reverb',label:'Reverb',sl:[['room_size','Room',0,1,0.05],['wet_level','Wet',0,1,0.05],['dry_level','Dry',0,1,0.05]]},
 {k:'limiter',label:'Limiter',sl:[['threshold_db','Threshold dB',-12,0,0.5]]},
 {k:'normalize',label:'Normalize (peak)',sl:[['target_db','Target dBFS',-12,0,0.5]]},
 {k:'loudness',label:'Loudness (LUFS)',sl:[['target_lufs','Target',-24,-9,0.5]]},
];

async function init(){
  const d=await (await fetch('/api/state')).json();
  FX=d.effects; PRESETS=d.presets; BUILTINS=d.builtins;
  $('#fname').textContent=d.name;
  renderPresets(); renderFx(); initWave();
}
function renderPresets(){
  const sel=$('#presets'); sel.innerHTML='';
  Object.keys(PRESETS).forEach(n=>{const o=document.createElement('option');o.value=n;o.textContent=n;sel.appendChild(o);});
}
function renderFx(){
  const root=$('#fx'); root.innerHTML='';
  DEFS.forEach(def=>{
    const c=FX[def.k]||{}, on=c.enabled!==false;
    const card=document.createElement('div'); card.className='card'+(on?'':' off');
    let html=`<h3><input type=checkbox ${on?'checked':''} onchange="tog('${def.k}',this.checked)"> ${def.label}</h3>`;
    if(on){
      (def.bools||[]).forEach(([p,lab])=>{html+=`<label class=note><input type=checkbox ${c[p]!==false?'checked':''} onchange="setP('${def.k}','${p}',this.checked)"> ${lab}</label>`;});
      (def.sl||[]).forEach(([p,lab,mn,mx,st])=>{
        const v=c[p]??mn;
        html+=`<div class=row><span>${lab}</span><b id="v_${def.k}_${p}">${(+v).toFixed(st<1?2:0)}</b></div>
          <input type=range min=${mn} max=${mx} step=${st} value=${v} oninput="setP('${def.k}','${p}',+this.value)">`;
      });
    }
    card.innerHTML=html; root.appendChild(card);
  });
}
function tog(k,on){FX[k]={...(FX[k]||{}),enabled:on};renderFx();}
function setP(k,p,v){FX[k]={...(FX[k]||{}),[p]:v};const el=document.getElementById(`v_${k}_${p}`);if(el&&typeof v==='number')el.textContent=v.toFixed(v%1?2:0);}

function initWave(){
  ws=WaveSurfer.create({container:'#wave',height:96,waveColor:'#3a4660',
    progressColor:'#7fb3ff',cursorColor:'#e8d5a3',url:'/api/audio/raw',normalize:true});
  regions=ws.registerPlugin(WaveSurfer.Regions.create());
  if(WaveSurfer.Timeline) ws.registerPlugin(WaveSurfer.Timeline.create());
  fetch('/api/audio/peaks?pps=20').then(r=>r.json()).then(p=>{
    if(p.peaks) ws.load('/api/audio/raw',[p.peaks],p.duration);
  }).catch(()=>{});
  ws.on('ready',()=>{
    const dur=ws.getDuration();
    audition=regions.addRegion({start:0,end:Math.min(dur,15),color:'rgba(127,179,255,0.15)',drag:true,resize:true,id:'aud'});
    noiseR=regions.addRegion({start:0,end:Math.min(dur,2),color:'rgba(240,184,74,0.22)',drag:true,resize:true,id:'noise'});
    upWin(); ready=true;
  });
  regions.on('region-updated',r=>{if(r.id==='aud')upWin();});
}
function upWin(){if(audition)$('#win').textContent=`window ${audition.start.toFixed(1)}–${audition.end.toFixed(1)}s`;}
function playWin(){if(ws&&audition)ws.play(audition.start,audition.end);}
function playOriginal(){playWin();}
function noiseMs(){return noiseR?{start_ms:Math.round(noiseR.start*1000),end_ms:Math.round(noiseR.end*1000)}:null;}

async function renderExact(){
  if(!ready)return; const b=$('#rbtn'); b.disabled=true; $('#status').textContent='rendering…';
  try{
    const r=await fetch('/api/preview',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({start_ms:Math.round(audition.start*1000),end_ms:Math.round(audition.end*1000),effects:FX,noise_region:noiseMs()})});
    if(!r.ok)throw new Error('HTTP '+r.status);
    const url=URL.createObjectURL(await r.blob());
    const a=$('#exact'); a.src=url; a.play(); $('#status').textContent='▶ exact preview';
  }catch(e){$('#status').textContent='preview failed: '+e;}
  finally{b.disabled=false;}
}
function applyPreset(){const n=$('#presets').value;if(PRESETS[n]){FX=JSON.parse(JSON.stringify(PRESETS[n]));renderFx();$('#status').textContent='applied: '+n;}}
async function savePreset(){
  const n=prompt('Preset name:'); if(!n)return;
  if(BUILTINS.includes(n)){alert('That name is a built-in preset.');return;}
  const r=await fetch('/api/presets',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({name:n,effects:FX})});
  if(!r.ok){alert('Save failed: '+(await r.text()));return;}
  PRESETS=await r.json(); renderPresets(); $('#presets').value=n; $('#status').textContent='saved: '+n;
}
async function delPreset(){
  const n=$('#presets').value; if(!n)return;
  if(BUILTINS.includes(n)){alert('Built-in presets cannot be deleted.');return;}
  PRESETS=await (await fetch('/api/presets/delete',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({name:n})})).json();
  renderPresets(); $('#status').textContent='deleted: '+n;
}
async function finish(){
  await fetch('/api/finish',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({effects:FX,noise_region:noiseMs()})});
  $('#status').textContent='cleaning… you can close this tab';
}
init();
</script></body></html>"""


def main(argv: list[str] | None = None) -> int:
    import argparse

    p = argparse.ArgumentParser(prog="qvp audio-edit", description=__doc__)
    p.add_argument("audio", help="recording to edit")
    p.add_argument("--port", type=int, default=5056)
    p.add_argument("--no-browser", action="store_true")
    args = p.parse_args(argv)
    result = serve_until_finish(args.audio, args.port, open_browser=not args.no_browser)
    print("  Chosen effects:", "(skipped)" if result is None else "saved")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
