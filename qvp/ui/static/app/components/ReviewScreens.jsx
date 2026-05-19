// Review screens — wired to /api/checkpoint/{data,submit}
const { useState: useRevState, useEffect: useRevEffect } = React;

function _msToClock(ms) {
  if (ms == null) return '—';
  const s = Math.round(ms / 1000);
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`;
}

function _fmtDur(ms) {
  if (ms == null) return '—';
  return `${(ms / 1000).toFixed(1)}s`;
}

function useCheckpoint(expectedType, setScreen) {
  const [data, setData] = useRevState(null);
  const [loading, setLoading] = useRevState(true);
  const [error, setError] = useRevState(null);

  useRevEffect(() => {
    let cancelled = false;
    const fetchOnce = async () => {
      try {
        const r = await fetch('/api/checkpoint/data');
        const j = await r.json();
        if (cancelled) return;
        if (!j.type) {
          // No active checkpoint; bounce back to process
          setTimeout(() => setScreen('process'), 300);
          return;
        }
        if (j.type !== expectedType) {
          // Wrong screen — let App redirect via SSE. Bounce.
          setTimeout(() => setScreen('process'), 300);
          return;
        }
        setData(j);
      } catch (e) {
        if (!cancelled) setError(String(e));
      } finally {
        if (!cancelled) setLoading(false);
      }
    };
    fetchOnce();
    return () => { cancelled = true; };
  }, []);

  return { data, loading, error };
}

async function _submit(payload) {
  const r = await fetch('/api/checkpoint/submit', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  return r.json();
}

// ─── Checkpoint 1: Segments ────────────────────────────────────────────

function ReviewSegmentsScreen({ setScreen, setStageState }) {
  const { data, loading, error } = useCheckpoint('segments', setScreen);
  const [segments, setSegments] = useRevState([]);

  useRevEffect(() => {
    if (!data) return;
    // data.data may be a list of classified segment dicts.
    const raw = Array.isArray(data.data) ? data.data : (data.data?.segments || []);
    setSegments(raw.map((s, i) => ({
      id: i + 1,
      type: s.type || s.classification || 'unknown',
      start_ms: s.start_ms ?? s.start ?? 0,
      end_ms: s.end_ms ?? s.end ?? 0,
      text: s.text || s.arabic || '',
      keep: s.keep !== false,
      _raw: s,
    })));
  }, [data]);

  if (loading) return <Placeholder title="Loading checkpoint…" />;
  if (error) return <Placeholder title="Error" detail={error} />;

  const kept = segments.filter(s => s.keep).length;
  const counts = segments.reduce((acc, s) => { acc[s.type] = (acc[s.type] || 0) + 1; return acc; }, {});
  const discarded = segments.filter(s => !s.keep).length;

  const toggle = (id) => setSegments(prev => prev.map(s => s.id === id ? { ...s, keep: !s.keep } : s));

  const approve = async () => {
    // Persist keep flags back into the raw segment list.
    const out = segments.map(s => ({ ...s._raw, keep: s.keep, type: s.type }));
    await _submit({ data: out });
    setStageState(p => ({ ...p, pausedForReview: null }));
    setScreen('process');
  };

  return (
    <div className="page page--wide">
      <div className="page__kicker">Checkpoint 1 · Pipeline paused</div>
      <h1 className="page__title">Review segment classifications</h1>
      <p className="page__subtitle">
        Tarteel split and labeled your recording. Toggle what to keep, fix any misclassifications, then continue.
      </p>

      <div className="metrics" style={{ gridTemplateColumns: 'repeat(5, 1fr)' }}>
        <div className="metric"><div className="metric__label">Segments</div><div className="metric__value">{segments.length}</div></div>
        <div className="metric"><div className="metric__label">Recitation</div><div className="metric__value" style={{ color: 'var(--green)' }}>{counts.recitation || 0}</div></div>
        <div className="metric"><div className="metric__label">Takbeer</div><div className="metric__value" style={{ color: 'var(--blue)' }}>{counts.takbeer || 0}</div></div>
        <div className="metric"><div className="metric__label">Other</div><div className="metric__value" style={{ color: 'var(--orange)' }}>{Object.entries(counts).filter(([k]) => !['recitation','takbeer','silence'].includes(k)).reduce((a, [,v]) => a + v, 0)}</div></div>
        <div className="metric"><div className="metric__label">Discarded</div><div className="metric__value muted">{discarded}</div></div>
      </div>

      <div className="card card--flush" style={{ marginBottom: 20 }}>
        <div style={{ padding: '12px 16px', borderBottom: '1px solid var(--border)', display: 'flex', gap: 8 }}>
          <button className="btn btn--sm" onClick={() => setSegments(prev => prev.map(s => s.type === 'recitation' ? { ...s, keep: true } : s))}>Keep all recitation</button>
          <button className="btn btn--sm" onClick={() => setSegments(prev => prev.map(s => s.type === 'silence' ? { ...s, keep: false } : s))}>Drop all silence</button>
        </div>
        <table className="seg-table">
          <thead>
            <tr>
              <th style={{ width: 40 }}>#</th>
              <th style={{ width: 120 }}>Type</th>
              <th style={{ width: 70 }}>Start</th>
              <th style={{ width: 70 }}>End</th>
              <th style={{ width: 70 }}>Duration</th>
              <th>Transcribed text</th>
              <th style={{ width: 60, textAlign: 'center' }}>Keep</th>
            </tr>
          </thead>
          <tbody>
            {segments.map(s => (
              <tr key={s.id}>
                <td className="mono muted">{String(s.id).padStart(2, '0')}</td>
                <td><span className={'seg-type seg-type--' + s.type}>{s.type}</span></td>
                <td className="mono">{_msToClock(s.start_ms)}</td>
                <td className="mono">{_msToClock(s.end_ms)}</td>
                <td className="mono muted">{_fmtDur(s.end_ms - s.start_ms)}</td>
                <td className="seg-arabic">{s.text || <span className="faint" style={{ fontFamily: 'var(--font-sans)', fontSize: 12 }}>—</span>}</td>
                <td style={{ textAlign: 'center' }}>
                  <input type="checkbox" checked={s.keep} onChange={() => toggle(s.id)} style={{ width: 16, height: 16 }} />
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <div className="row">
        <button className="btn" onClick={() => setScreen('process')}>← Back to processing</button>
        <div className="grow" />
        <span className="muted" style={{ fontSize: 13, marginRight: 10 }}>{kept} of {segments.length} segments kept</span>
        <button className="btn btn--primary btn--lg" onClick={approve}>Approve &amp; continue →</button>
      </div>
    </div>
  );
}

// ─── Checkpoint 2: Ayahs ───────────────────────────────────────────────

function ReviewAyahsScreen({ setScreen, setStageState }) {
  const { data, loading, error } = useCheckpoint('ayahs', setScreen);
  const [ayahs, setAyahs] = useRevState([]);
  const [timeline, setTimeline] = useRevState(null);

  useRevEffect(() => {
    if (!data) return;
    const tl = data.data || {};
    setTimeline(tl);
    setAyahs(tl.ayahs || []);
  }, [data]);

  if (loading) return <Placeholder title="Loading checkpoint…" />;
  if (error) return <Placeholder title="Error" detail={error} />;

  const high = ayahs.filter(a => (a.confidence ?? 0) >= 0.85).length;
  const warn = ayahs.filter(a => (a.confidence ?? 0) >= 0.7 && (a.confidence ?? 0) < 0.85).length;
  const low  = ayahs.filter(a => (a.confidence ?? 0) < 0.7).length;

  const approve = async () => {
    await _submit({ data: { ...timeline, ayahs } });
    setStageState(p => ({ ...p, pausedForReview: null }));
    setScreen('process');
  };

  const removeAyah = (idx) => setAyahs(prev => prev.filter((_, i) => i !== idx));

  return (
    <div className="page page--wide">
      <div className="page__kicker">Checkpoint 2 · Pipeline paused</div>
      <h1 className="page__title">Review ayah &amp; word alignment</h1>
      <p className="page__subtitle">Each ayah shows word-level timing and any mistakes Tarteel flagged. Fix boundaries if the confidence is low.</p>

      <div className="metrics" style={{ gridTemplateColumns: 'repeat(4, 1fr)' }}>
        <div className="metric"><div className="metric__label">Ayahs detected</div><div className="metric__value">{ayahs.length}</div></div>
        <div className="metric"><div className="metric__label">High confidence</div><div className="metric__value" style={{ color: 'var(--green)' }}>{high}</div></div>
        <div className="metric"><div className="metric__label">Needs review</div><div className="metric__value" style={{ color: 'var(--orange)' }}>{warn}</div></div>
        <div className="metric"><div className="metric__label">Low confidence</div><div className="metric__value" style={{ color: 'var(--red)' }}>{low}</div></div>
      </div>

      {ayahs.map((a, i) => {
        const conf = a.confidence ?? 0;
        const status = conf >= 0.85 ? 'ok' : conf >= 0.7 ? 'warn' : 'err';
        const words = a.words || a.aligned || [];
        return (
          <div key={i} className={'ayah-card ayah-card--' + status}>
            <div className="ayah-card__header">
              <span className="ayah-card__ref">Surah {a.surah}:{a.ayah}</span>
              <span className={'chip chip--' + status}>{Math.round(conf * 100)}%</span>
              <span className="chip chip--muted mono">{a.duration_s ? `${a.duration_s}s` : _fmtDur((a.end_ms ?? 0) - (a.start_ms ?? 0))}</span>
              <div className="grow" />
              <button className="btn btn--sm btn--ghost" style={{ color: 'var(--red)' }} onClick={() => removeAyah(i)}>Remove</button>
            </div>
            <div className="words">
              {words.slice(0, 25).map((w, j) => {
                const wt = w.word || w.text || w.t || '';
                const state = w.state || w.s || 'clean';
                return <span key={j} className={'word word--' + state}>{wt}</span>;
              })}
              {words.length > 25 && <span className="muted" style={{ alignSelf: 'center' }}>+{words.length - 25} more</span>}
            </div>
            {a.english && <div className="muted" style={{ marginTop: 10, fontSize: 13 }}>{a.english}</div>}
          </div>
        );
      })}

      <div className="row" style={{ marginTop: 20 }}>
        <button className="btn" onClick={() => setScreen('process')}>← Back to processing</button>
        <div className="grow" />
        <span className="muted" style={{ fontSize: 13, marginRight: 10 }}>{ayahs.length} ayahs kept</span>
        <button className="btn btn--primary btn--lg" onClick={approve}>Approve &amp; continue →</button>
      </div>
    </div>
  );
}

// ─── Checkpoint 3: Theme ───────────────────────────────────────────────

function ReviewThemeScreen({ setScreen, setStageState }) {
  const { data, loading, error } = useCheckpoint('theme', setScreen);
  const [themes, setThemes] = useRevState([]);
  const [selected, setSelected] = useRevState(null);

  useRevEffect(() => {
    fetch('/api/themes').then(r => r.json()).then(list => {
      const mapped = (list || []).map(t => ({
        id: t._filename || (t.name || 'theme').toLowerCase().replace(/\s+/g, '-'),
        name: t.name || t._filename,
        bg: t.colors?.background_gradient
          ? `linear-gradient(135deg, ${t.colors.background_gradient.join(', ')})`
          : (t.colors?.background || '#0d1f3c'),
        fg: t.colors?.accent || t.colors?.text || '#e8d5a3',
        raw: t,
      }));
      setThemes(mapped.length ? mapped : _FALLBACK_REVIEW_THEMES);
      setSelected(prev => prev || mapped[0]?.id || 'midnight-navy');
    }).catch(() => { setThemes(_FALLBACK_REVIEW_THEMES); setSelected('midnight-navy'); });
  }, []);

  if (loading) return <Placeholder title="Loading checkpoint…" />;
  if (error) return <Placeholder title="Error" detail={error} />;

  const active = themes.find(t => t.id === selected) || themes[0];

  const approve = async () => {
    await _submit({ data: data?.data, theme_name: selected });
    setStageState(p => ({ ...p, pausedForReview: null }));
    setScreen('process');
  };

  return (
    <div className="page page--wide">
      <div className="page__kicker">Checkpoint 3 · Pipeline paused</div>
      <h1 className="page__title">Confirm theme</h1>
      <p className="page__subtitle">Last checkpoint. Frames will render in this theme.</p>

      <div style={{ display: 'grid', gridTemplateColumns: '1fr 1.4fr', gap: 20 }}>
        <div>
          <div className="card__title" style={{ marginBottom: 10, fontSize: 12, letterSpacing: 1, textTransform: 'uppercase', color: 'var(--text-dim)' }}>Themes</div>
          <div className="theme-grid" style={{ gridTemplateColumns: 'repeat(2, 1fr)' }}>
            {themes.map(t => (
              <div key={t.id} className={'theme-swatch ' + (selected === t.id ? 'theme-swatch--active' : '')} onClick={() => setSelected(t.id)}>
                <div className="theme-swatch__preview" style={{ background: t.bg, color: t.fg }}>بِسْمِ</div>
                <div className="theme-swatch__name">{t.name}</div>
              </div>
            ))}
          </div>
        </div>

        <div>
          <div className="card__title" style={{ marginBottom: 10, fontSize: 12, letterSpacing: 1, textTransform: 'uppercase', color: 'var(--text-dim)' }}>Preview</div>
          <div style={{
            aspectRatio: '16/9', borderRadius: 'var(--radius)',
            background: active?.bg || '#0d1f3c', color: active?.fg || '#e8d5a3',
            display: 'flex', flexDirection: 'column', alignItems: 'center', justifyContent: 'center',
            fontFamily: 'var(--font-arabic)', padding: 40, border: '1px solid var(--border)',
          }}>
            <div style={{ fontSize: 13, fontFamily: 'var(--font-sans)', opacity: 0.7, marginBottom: 12 }}>Surah Al-Fatiha · 1:2</div>
            <div style={{ fontSize: 48, textAlign: 'center', marginBottom: 16, direction: 'rtl', lineHeight: 1.5 }}>
              الْحَمْدُ لِلَّهِ رَبِّ الْعَالَمِينَ
            </div>
            <div style={{ fontSize: 15, fontFamily: 'var(--font-sans)', opacity: 0.8, textAlign: 'center', maxWidth: 500 }}>
              All praise is due to Allah, Lord of the worlds.
            </div>
          </div>
        </div>
      </div>

      <div className="row" style={{ marginTop: 24 }}>
        <button className="btn" onClick={() => setScreen('process')}>← Back to processing</button>
        <div className="grow" />
        <button className="btn btn--primary btn--lg" onClick={approve}>Approve &amp; render frames →</button>
      </div>
    </div>
  );
}

// ─── Done screen ──────────────────────────────────────────────────────

function DoneScreen({ setScreen, resetPipeline }) {
  const [videos, setVideos] = useRevState([]);
  const [outputDir, setOutputDir] = useRevState('');

  useRevEffect(() => {
    fetch('/api/output/videos').then(r => r.json()).then(j => {
      setVideos(j.videos || []);
      setOutputDir(j.directory || '');
    });
  }, []);

  const openFolder = () => fetch('/api/output/open-folder', {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ path: outputDir || 'output' }),
  });

  const totalSize = videos.reduce((a, v) => a + (v.size || 0), 0);

  return (
    <div className="page page--wide">
      <div className="page__kicker" style={{ color: 'var(--green)' }}>✓ Complete</div>
      <h1 className="page__title">Your videos are ready.</h1>
      <p className="page__subtitle">{videos.length} video{videos.length !== 1 ? 's' : ''} · {_humanSize(totalSize)} total.</p>

      <div className="metrics">
        <div className="metric"><div className="metric__label">Videos</div><div className="metric__value">{videos.length}</div></div>
        <div className="metric"><div className="metric__label">Total size</div><div className="metric__value">{_humanSize(totalSize)}</div></div>
        <div className="metric"><div className="metric__label">Output folder</div><div className="metric__value mono" style={{ fontSize: 14 }}>{outputDir.split(/[\\/]/).slice(-1)[0] || 'output'}</div></div>
        <div className="metric"><div className="metric__label">Format</div><div className="metric__value">mp4</div></div>
      </div>

      <div className="row" style={{ marginBottom: 16 }}>
        <button className="btn btn--primary" onClick={openFolder}>Open output folder</button>
        <div className="grow" />
        <button className="btn btn--ghost" onClick={() => { if (resetPipeline) resetPipeline(); setScreen('project'); }}>+ New project</button>
      </div>

      <div className="output-grid">
        {videos.map((v, i) => (
          <div key={i} className="output-card">
            <div className="output-card__thumb">بِسْمِ اللَّهِ</div>
            <div className="output-card__body">
              <div className="output-card__title mono">{v.name}</div>
              <div className="output-card__meta">{_humanSize(v.size)} · mp4</div>
              <div className="output-card__actions">
                <button className="btn btn--sm" onClick={() => window.open(`/static/../../../${v.name}`, '_blank')}>Play</button>
              </div>
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}

function _humanSize(bytes) {
  if (!bytes) return '0 B';
  const units = ['B', 'KB', 'MB', 'GB'];
  let n = bytes, i = 0;
  while (n >= 1024 && i < units.length - 1) { n /= 1024; i++; }
  return `${n.toFixed(n >= 10 ? 0 : 1)} ${units[i]}`;
}

function Placeholder({ title, detail }) {
  return (
    <div className="page">
      <div className="page__kicker">Please wait</div>
      <h1 className="page__title">{title}</h1>
      {detail && <p className="page__subtitle">{detail}</p>}
    </div>
  );
}

const _FALLBACK_REVIEW_THEMES = [
  { id: 'midnight-navy',  name: 'Midnight Navy',  bg: 'linear-gradient(135deg, #0d1f3c, #1a3566)', fg: '#e8d5a3' },
  { id: 'emerald-garden', name: 'Emerald Garden', bg: 'linear-gradient(135deg, #0a3d2e, #1a5d48)', fg: '#f0e6c8' },
  { id: 'deep-space',     name: 'Deep Space',     bg: 'linear-gradient(135deg, #0a0818, #232050)', fg: '#d4c8f0' },
  { id: 'desert-gold',    name: 'Desert Gold',    bg: 'linear-gradient(135deg, #3a2a10, #6b5028)', fg: '#f5e6b8' },
];

window.ReviewSegmentsScreen = ReviewSegmentsScreen;
window.ReviewAyahsScreen = ReviewAyahsScreen;
window.ReviewThemeScreen = ReviewThemeScreen;
window.DoneScreen = DoneScreen;
