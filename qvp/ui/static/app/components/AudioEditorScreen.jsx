// Checkpoint 1.5: Interactive Audio Editor (replaces the Audacity step).
// Waveform + live (approximate) Web Audio preview + exact server-rendered A/B.
const { useState: useAEState, useEffect: useAEEffect, useRef: useAERef } = React;

// Default effect parameters (mirror config.example.yaml audio_effects.universal).
const AE_DEFAULT_FX = {
  noise_reduction: { enabled: true, stationary: true, prop_decrease: 0.8 },
  highpass_filter: { enabled: true, cutoff_hz: 80 },
  bass:            { enabled: false, cutoff_hz: 200, gain_db: 0.0, q: 0.707 },
  treble:          { enabled: false, cutoff_hz: 4000, gain_db: 0.0, q: 0.707 },
  compressor:      { enabled: true, threshold_db: -20, ratio: 3.0, attack_ms: 10, release_ms: 100 },
  eq:              { enabled: true, presence_boost_hz: 3000, presence_boost_db: 2.0, warmth_boost_hz: 250, warmth_boost_db: 1.5 },
  reverb:          { enabled: true, room_size: 0.3, wet_level: 0.15, dry_level: 0.85 },
  limiter:         { enabled: true, threshold_db: -1.0 },
  normalize:       { enabled: false, target_db: -1.0 },
  loudness:        { enabled: true, target_lufs: -16 },
};

// Control surface definition. `approx` marks effects the live preview can only
// approximate (truth via "Render exact").
const AE_EFFECT_DEFS = [
  { key: 'noise_reduction', label: 'Noise reduction', approx: true, noiseRegion: true,
    bools: [{ p: 'stationary', label: 'Stationary (constant hum)' }],
    sliders: [{ p: 'prop_decrease', label: 'Amount', min: 0, max: 1, step: 0.05 }] },
  { key: 'highpass_filter', label: 'High-pass',
    sliders: [{ p: 'cutoff_hz', label: 'Cutoff', unit: 'Hz', min: 20, max: 300, step: 1 }] },
  { key: 'bass', label: 'Bass (low shelf)',
    sliders: [{ p: 'gain_db', label: 'Gain', unit: 'dB', min: -15, max: 15, step: 0.5 },
              { p: 'cutoff_hz', label: 'Freq', unit: 'Hz', min: 50, max: 500, step: 5 }] },
  { key: 'treble', label: 'Treble (high shelf)',
    sliders: [{ p: 'gain_db', label: 'Gain', unit: 'dB', min: -15, max: 15, step: 0.5 },
              { p: 'cutoff_hz', label: 'Freq', unit: 'Hz', min: 1000, max: 12000, step: 100 }] },
  { key: 'compressor', label: 'Compressor', approx: true,
    sliders: [{ p: 'threshold_db', label: 'Threshold', unit: 'dB', min: -60, max: 0, step: 1 },
              { p: 'ratio', label: 'Ratio', min: 1, max: 20, step: 0.5 },
              { p: 'attack_ms', label: 'Attack', unit: 'ms', min: 0, max: 200, step: 1 },
              { p: 'release_ms', label: 'Release', unit: 'ms', min: 10, max: 1000, step: 10 }] },
  { key: 'eq', label: 'Parametric EQ',
    sliders: [{ p: 'presence_boost_db', label: 'Presence', unit: 'dB', min: -12, max: 12, step: 0.5 },
              { p: 'presence_boost_hz', label: 'Presence freq', unit: 'Hz', min: 1000, max: 8000, step: 100 },
              { p: 'warmth_boost_db', label: 'Warmth', unit: 'dB', min: -12, max: 12, step: 0.5 },
              { p: 'warmth_boost_hz', label: 'Warmth freq', unit: 'Hz', min: 100, max: 500, step: 10 }] },
  { key: 'reverb', label: 'Reverb', approx: true,
    sliders: [{ p: 'room_size', label: 'Room', min: 0, max: 1, step: 0.05 },
              { p: 'wet_level', label: 'Wet', min: 0, max: 1, step: 0.05 },
              { p: 'dry_level', label: 'Dry', min: 0, max: 1, step: 0.05 }] },
  { key: 'limiter', label: 'Limiter',
    sliders: [{ p: 'threshold_db', label: 'Threshold', unit: 'dB', min: -12, max: 0, step: 0.5 }] },
  { key: 'normalize', label: 'Normalize (peak)',
    sliders: [{ p: 'target_db', label: 'Target peak', unit: 'dBFS', min: -12, max: 0, step: 0.5 }] },
  { key: 'loudness', label: 'Loudness (LUFS)', approx: true,
    sliders: [{ p: 'target_lufs', label: 'Target', unit: 'LUFS', min: -24, max: -9, step: 0.5 }] },
];

function _aeMergeFx(base) {
  // Deep-merge incoming effects over the defaults so every control is populated.
  const out = JSON.parse(JSON.stringify(AE_DEFAULT_FX));
  if (base && typeof base === 'object') {
    for (const k of Object.keys(out)) {
      if (base[k] && typeof base[k] === 'object') out[k] = { ...out[k], ...base[k] };
    }
  }
  return out;
}

function _aeClock(sec) {
  if (sec == null || isNaN(sec)) return '0:00';
  const s = Math.round(sec);
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`;
}

function AudioEditorScreen({ setScreen, setStageState }) {
  const { data, loading, error } = useCheckpoint('audio_editor', setScreen);

  const recordings = (data?.data?.recordings) || [];
  const primary = data?.data?.primary;
  const silenceRegions = (data?.data?.silence_regions) || [];

  const [activePath, setActivePath] = useAEState(null);
  const [fxByPath, setFxByPath] = useAEState({});      // { path: fx }
  const [noiseByPath, setNoiseByPath] = useAEState({}); // { path: {start_ms,end_ms} }
  const [hist, setHist] = useAEState({});               // { path: {stack:[], idx} }
  const [playing, setPlaying] = useAEState(false);
  const [bypass, setBypass] = useAEState(false);
  const [ready, setReady] = useAEState(false);
  const [rendering, setRendering] = useAEState(false);
  const [exactUrl, setExactUrl] = useAEState(null);
  const [submitting, setSubmitting] = useAEState(false);
  const [region, setRegion] = useAEState({ start: 0, end: 0 });

  const waveRef = useAERef(null);
  const wsRef = useAERef(null);
  const ctxRef = useAERef(null);
  const graphRef = useAERef(null);
  const auditionRef = useAERef(null);
  const noiseRef = useAERef(null);
  const exactAudioRef = useAERef(null);

  // Initialize per-recording state once data arrives.
  useAEEffect(() => {
    if (!data || !recordings.length) return;
    const fx = {}, noise = {}, h = {};
    recordings.forEach((r, i) => {
      fx[r.path] = _aeMergeFx(r.path === primary ? data.data.effects : null);
      if (silenceRegions[0]) noise[r.path] = { ...silenceRegions[0] };
      h[r.path] = { stack: [JSON.stringify(fx[r.path])], idx: 0 };
    });
    setFxByPath(fx);
    setNoiseByPath(noise);
    setHist(h);
    setActivePath(primary || recordings[0].path);
  }, [data]);

  const fx = (activePath && fxByPath[activePath]) || null;

  // (Re)build the waveform + Web Audio graph whenever the active recording changes.
  useAEEffect(() => {
    if (!activePath || !waveRef.current) return;
    if (!window.WaveSurfer) return;  // CDN not loaded
    setReady(false);
    setExactUrl(null);

    let cancelled = false;
    const rawUrl = `/api/audio/raw?path=${encodeURIComponent(activePath)}`;

    const build = async () => {
      let peaks = null, duration = undefined;
      try {
        const pr = await fetch(`/api/audio/peaks?path=${encodeURIComponent(activePath)}&pps=20`);
        const pj = await pr.json();
        if (pj.peaks) { peaks = [pj.peaks]; duration = pj.duration; }
      } catch (e) {}
      if (cancelled) return;

      const ws = window.WaveSurfer.create({
        container: waveRef.current,
        height: 96,
        waveColor: '#3a4660',
        progressColor: '#7fb3ff',
        cursorColor: '#e8d5a3',
        url: rawUrl,
        peaks: peaks || undefined,
        duration: duration,
        normalize: true,
      });
      wsRef.current = ws;

      const regions = ws.registerPlugin(window.WaveSurfer.Regions.create());
      if (window.WaveSurfer.Timeline) {
        ws.registerPlugin(window.WaveSurfer.Timeline.create());
      }

      ws.on('ready', () => {
        if (cancelled) return;
        const dur = ws.getDuration();
        // Audition window: first 15s (or whole file if shorter).
        const aEnd = Math.min(dur, 15);
        auditionRef.current = regions.addRegion({
          start: 0, end: aEnd, color: 'rgba(127,179,255,0.15)', drag: true, resize: true, id: 'audition',
        });
        // Noise-sample region seeded from the longest silence.
        const ns = noiseByPath[activePath];
        if (ns) {
          noiseRef.current = regions.addRegion({
            start: ns.start_ms / 1000, end: ns.end_ms / 1000,
            color: 'rgba(240,184,74,0.22)', drag: true, resize: true, id: 'noise',
          });
        }
        setRegion({ start: 0, end: aEnd });
        setReady(true);

        // Tap the media element into the live effect graph.
        try {
          const Ctx = window.AudioContext || window.webkitAudioContext;
          if (!ctxRef.current) ctxRef.current = new Ctx();
          const mediaEl = ws.getMediaElement();
          const src = ctxRef.current.createMediaElementSource(mediaEl);
          graphRef.current = new window.QVPAudioGraph.EffectGraph(ctxRef.current, src);
          graphRef.current.update(bypass ? {} : (fxByPath[activePath] || {}));
        } catch (e) { /* effects preview unavailable */ }
      });

      regions.on('region-updated', (r) => {
        if (r.id === 'audition') setRegion({ start: r.start, end: r.end });
        if (r.id === 'noise') {
          setNoiseByPath(prev => ({ ...prev, [activePath]: { start_ms: Math.round(r.start * 1000), end_ms: Math.round(r.end * 1000) } }));
        }
      });
      ws.on('play', () => setPlaying(true));
      ws.on('pause', () => setPlaying(false));
      ws.on('finish', () => setPlaying(false));
    };

    build();
    return () => {
      cancelled = true;
      if (graphRef.current) { graphRef.current.destroy(); graphRef.current = null; }
      if (wsRef.current) { try { wsRef.current.destroy(); } catch (e) {} wsRef.current = null; }
      auditionRef.current = null; noiseRef.current = null;
    };
  }, [activePath]);

  // Push live param changes into the graph.
  useAEEffect(() => {
    if (graphRef.current) graphRef.current.update(bypass ? {} : (fx || {}));
  }, [fx, bypass]);

  if (loading) return <Placeholder title="Loading audio editor…" />;
  if (error) return <Placeholder title="Error" detail={error} />;
  if (!window.WaveSurfer) return <Placeholder title="Waveform library unavailable" detail="wavesurfer.js failed to load (offline?). You can still continue with the configured effects." />;

  // ── Param mutation with undo history ────────────────────────────
  const commit = (nextFx) => {
    setFxByPath(prev => ({ ...prev, [activePath]: nextFx }));
    setHist(prev => {
      const h = prev[activePath] || { stack: [], idx: -1 };
      const stack = h.stack.slice(0, h.idx + 1);
      stack.push(JSON.stringify(nextFx));
      return { ...prev, [activePath]: { stack, idx: stack.length - 1 } };
    });
  };
  const setParam = (key, param, value) => {
    const next = { ...fx, [key]: { ...fx[key], [param]: value } };
    commit(next);
  };
  const toggleEffect = (key) => setParam(key, 'enabled', !(fx[key]?.enabled));

  const undo = () => setHist(prev => {
    const h = prev[activePath]; if (!h || h.idx <= 0) return prev;
    const idx = h.idx - 1;
    setFxByPath(f => ({ ...f, [activePath]: JSON.parse(h.stack[idx]) }));
    return { ...prev, [activePath]: { ...h, idx } };
  });
  const redo = () => setHist(prev => {
    const h = prev[activePath]; if (!h || h.idx >= h.stack.length - 1) return prev;
    const idx = h.idx + 1;
    setFxByPath(f => ({ ...f, [activePath]: JSON.parse(h.stack[idx]) }));
    return { ...prev, [activePath]: { ...h, idx } };
  });
  const resetFx = () => commit(_aeMergeFx(activePath === primary ? data.data.effects : null));

  // ── Playback ────────────────────────────────────────────────────
  const playPause = () => {
    const ws = wsRef.current; if (!ws) return;
    if (ctxRef.current && ctxRef.current.state === 'suspended') ctxRef.current.resume();
    if (ws.isPlaying()) { ws.pause(); }
    else {
      const a = auditionRef.current;
      if (a) ws.play(a.start, a.end); else ws.play();
    }
  };

  const renderExact = async () => {
    setRendering(true); setExactUrl(null);
    try {
      const r = await fetch('/api/audio/preview', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          path: activePath,
          start_ms: Math.round(region.start * 1000),
          end_ms: Math.round(region.end * 1000),
          effects: fx,
          noise_region: noiseByPath[activePath] || null,
        }),
      });
      if (!r.ok) throw new Error(`HTTP ${r.status}`);
      const blob = await r.blob();
      const url = URL.createObjectURL(blob);
      setExactUrl(url);
      setTimeout(() => { if (exactAudioRef.current) { exactAudioRef.current.src = url; exactAudioRef.current.play(); } }, 50);
    } catch (e) {
      alert('Exact render failed: ' + e);
    } finally { setRendering(false); }
  };

  // ── Submit ──────────────────────────────────────────────────────
  const confirm = async () => {
    setSubmitting(true);
    const per_recording = {};
    recordings.forEach(r => {
      per_recording[r.path] = { effects: fxByPath[r.path], noise_region: noiseByPath[r.path] || null };
    });
    await _submit({ data: {
      effects: fxByPath[primary] || fx,
      noise_region: noiseByPath[primary] || null,
      per_recording,
    }});
    setStageState(p => ({ ...p, pausedForReview: null }));
    setScreen('process');
  };

  const h = hist[activePath] || { stack: [], idx: 0 };

  return (
    <div className="page page--wide">
      <div className="page__kicker">Checkpoint 1.5 · Pipeline paused</div>
      <h1 className="page__title">Edit your audio</h1>
      <p className="page__subtitle">
        Tune effects with live preview, then render the polished audio. Replaces the manual Audacity step.
      </p>

      {recordings.length > 1 && (
        <div className="ae-tabs">
          {recordings.map(r => (
            <button key={r.path}
              className={'ae-tab' + (r.path === activePath ? ' ae-tab--active' : '')}
              onClick={() => setActivePath(r.path)}>
              ♪ {r.name}{r.path === primary ? ' ·primary' : ''}
            </button>
          ))}
        </div>
      )}

      <div className="card" style={{ marginBottom: 14 }}>
        <div ref={waveRef} className="ae-wave" />
        <div className="row" style={{ gap: 8, marginTop: 10, alignItems: 'center', flexWrap: 'wrap' }}>
          <button className="btn btn--sm" onClick={playPause} disabled={!ready}>{playing ? '❚❚ Pause' : '▶ Play window'}</button>
          <button className={'btn btn--sm' + (bypass ? ' btn--primary' : '')} onClick={() => setBypass(b => !b)} disabled={!ready}>
            {bypass ? 'A/B: Original' : 'A/B: Processed'}
          </button>
          <button className="btn btn--sm" onClick={renderExact} disabled={!ready || rendering}>
            {rendering ? 'Rendering…' : '⟳ Render exact'}
          </button>
          <span className="mono muted" style={{ fontSize: 12 }}>
            window {_aeClock(region.start)}–{_aeClock(region.end)}
          </span>
          <div className="grow" />
          <button className="btn btn--sm" onClick={undo} disabled={h.idx <= 0}>↶ Undo</button>
          <button className="btn btn--sm" onClick={redo} disabled={h.idx >= h.stack.length - 1}>↷ Redo</button>
          <button className="btn btn--sm" onClick={resetFx}>Reset</button>
        </div>
        <audio ref={exactAudioRef} style={{ display: 'none' }} />
        {exactUrl && <div className="mono muted" style={{ fontSize: 12, marginTop: 6 }}>▶ playing exact (server-rendered) preview</div>}
      </div>

      <div className="ae-fx-grid">
        {AE_EFFECT_DEFS.map(def => {
          const cfg = fx?.[def.key] || {};
          const on = cfg.enabled !== false;
          return (
            <div key={def.key} className={'ae-fx' + (on ? '' : ' ae-fx--off')}>
              <div className="ae-fx__head">
                <label className="ae-switch">
                  <input type="checkbox" checked={on} onChange={() => toggleEffect(def.key)} />
                  <span>{def.label}</span>
                </label>
                {def.approx && <span className="ae-badge" title="Live preview is approximate — use Render exact for truth">≈ approx</span>}
              </div>
              {on && (
                <div className="ae-fx__body">
                  {(def.bools || []).map(b => (
                    <label key={b.p} className="ae-check">
                      <input type="checkbox" checked={cfg[b.p] !== false} onChange={e => setParam(def.key, b.p, e.target.checked)} />
                      {b.label}
                    </label>
                  ))}
                  {(def.sliders || []).map(s => (
                    <div key={s.p} className="ae-slider">
                      <div className="ae-slider__row">
                        <span>{s.label}</span>
                        <span className="mono">{Number(cfg[s.p]).toFixed(s.step < 1 ? 2 : 0)}{s.unit ? ' ' + s.unit : ''}</span>
                      </div>
                      <input type="range" min={s.min} max={s.max} step={s.step}
                        value={cfg[s.p] ?? s.min}
                        onChange={e => setParam(def.key, s.p, parseFloat(e.target.value))} />
                    </div>
                  ))}
                  {def.noiseRegion && (
                    <div className="mono muted" style={{ fontSize: 11 }}>
                      Drag the gold region on the waveform to pick the noise sample.
                    </div>
                  )}
                </div>
              )}
            </div>
          );
        })}
      </div>

      <div className="row" style={{ marginTop: 20 }}>
        <button className="btn" onClick={() => setScreen('process')}>← Back</button>
        <div className="grow" />
        <button className="btn btn--primary btn--lg" onClick={confirm} disabled={submitting}>
          {submitting ? 'Applying…' : 'Confirm & render full audio →'}
        </button>
      </div>
    </div>
  );
}

window.AudioEditorScreen = AudioEditorScreen;
