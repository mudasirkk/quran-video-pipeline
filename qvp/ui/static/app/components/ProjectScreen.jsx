// New project config — wired to /api/upload and /api/pipeline/start
const { useState: useProjState, useEffect: useProjEffect } = React;

function ProjectScreen({ setScreen }) {
  const [files, setFiles] = useProjState([]);   // [{ name, size, path }] — one per recording
  const [uploading, setUploading] = useProjState(false);
  const [prayerType, setPrayerType] = useProjState('taraweeh');
  const [rakat, setRakat] = useProjState(20);
  const [theme, setTheme] = useProjState('midnight-navy');
  const [effects, setEffects] = useProjState('recommended');
  const [themes, setThemes] = useProjState([]);
  const [outputDir, setOutputDir] = useProjState('');
  const [startError, setStartError] = useProjState(null);
  const [starting, setStarting] = useProjState(false);

  // Fetch default output directory on mount
  useProjEffect(() => {
    fetch('/api/default-output-dir').then(r => r.json()).then(j => {
      if (j.path) setOutputDir(j.path);
    }).catch(() => {});
  }, []);

  useProjEffect(() => {
    fetch('/api/themes').then(r => r.json()).then(list => {
      if (Array.isArray(list) && list.length) {
        setThemes(list.map(t => ({
          id: t._filename || t.name?.toLowerCase().replace(/\s+/g, '-'),
          name: t.name || t._filename,
          bg: (t.colors?.background_gradient && `linear-gradient(135deg, ${t.colors.background_gradient.join(', ')})`)
              || t.colors?.background || '#0d1f3c',
          fg: t.colors?.accent || t.colors?.text || '#e8d5a3',
        })));
      } else {
        setThemes(_FALLBACK_THEMES);
      }
    }).catch(() => setThemes(_FALLBACK_THEMES));
  }, []);

  const onPickFile = async (e) => {
    const picked = Array.from(e.target.files || []);
    if (!picked.length) return;
    setUploading(true);
    setStartError(null);
    try {
      const uploaded = [];
      for (const f of picked) {
        const fd = new FormData();
        fd.append('file', f);
        const r = await fetch('/api/upload', { method: 'POST', body: fd });
        const j = await r.json();
        if (!j.ok) throw new Error(j.message || 'Upload failed');
        uploaded.push({ name: j.name, size: j.size, path: j.path });
      }
      setFiles(prev => [...prev, ...uploaded]);
    } catch (err) {
      setStartError(String(err));
    } finally {
      setUploading(false);
    }
  };

  const removeFile = (path) => setFiles(prev => prev.filter(f => f.path !== path));

  const browseOutputDir = async () => {
    try {
      const r = await fetch('/api/browse-folder', { method: 'POST' });
      const j = await r.json();
      if (j.path) setOutputDir(j.path);
    } catch (err) {}
  };

  const startProcessing = async () => {
    if (!files.length) { setStartError('Please choose at least one audio file.'); return; }
    if (!outputDir.trim()) { setStartError('Please choose an output folder.'); return; }
    setStarting(true);
    setStartError(null);
    try {
      const r = await fetch('/api/pipeline/start', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          input_audio: files[0].path,
          input_audios: files.map(f => f.path),
          prayer_type: prayerType,
          rakat_count: rakat,
          rakat_per_video: rakat,
          output_dir: outputDir,
          theme,
          effects,
        }),
      });
      const j = await r.json();
      if (!j.ok) throw new Error(j.message || `HTTP ${r.status}`);
      setScreen('process');
    } catch (err) {
      setStartError(String(err));
    } finally {
      setStarting(false);
    }
  };

  return (
    <div className="page">
      <div className="page__kicker">New project</div>
      <h1 className="page__title">Configure your recording.</h1>
      <p className="page__subtitle">Configure your recording settings below.</p>

      <div className="card" style={{ marginBottom: 16 }}>
        <div className="card__title" style={{ marginBottom: 12 }}>Audio</div>
        {files.map(f => (
          <div className="row" key={f.path} style={{ marginBottom: 8 }}>
            <div style={{ fontSize: 22 }}>♪</div>
            <div className="grow">
              <div style={{ fontSize: 14, fontWeight: 600 }}>{f.name}</div>
              <div className="mono muted" style={{ fontSize: 12 }}>{formatSize(f.size)} · {f.path}</div>
            </div>
            <button className="btn btn--sm" onClick={() => removeFile(f.path)}>Remove</button>
          </div>
        ))}
        <label className={'drop-zone ' + (files.length ? 'drop-zone--filled' : '')} style={{ cursor: 'pointer', display: 'block' }}>
          <input type="file" multiple accept=".m4a,.mp3,.wav,.flac,.ogg,.aac,.opus,.webm" style={{ display: 'none' }} onChange={onPickFile} />
          <div className="drop-zone__icon">{uploading ? '…' : '↑'}</div>
          <div className="drop-zone__main">{uploading ? 'Uploading…' : (files.length ? 'Add another recording' : 'Click to browse audio file(s)')}</div>
          <div className="drop-zone__sub">m4a, mp3, wav, flac, ogg, aac, opus, webm · select multiple to edit each individually</div>
        </label>
      </div>

      <div className="card" style={{ marginBottom: 16 }}>
        <div className="card__title" style={{ marginBottom: 14 }}>Prayer</div>
        <div style={{ display: 'grid', gridTemplateColumns: '1.2fr 1fr', gap: 12 }}>
          <div className="field" style={{ marginBottom: 0 }}>
            <label className="field__label">Type</label>
            <select className="select" value={prayerType} onChange={e => setPrayerType(e.target.value)}>
              <option value="taraweeh">Taraweeh</option>
              <option value="qiyam">Qiyam</option>
              <option value="tahajjud">Tahajjud</option>
            </select>
          </div>
          <div className="field" style={{ marginBottom: 0 }}>
            <label className="field__label">Rakat count</label>
            <div className="stepper">
              <button type="button" className="stepper__btn" onClick={() => setRakat(Math.max(1, rakat - 1))}>−</button>
              <input className="stepper__input" type="text" inputMode="numeric" value={rakat} onChange={e => {
                const v = parseInt(e.target.value.replace(/\D/g, ''), 10);
                if (!isNaN(v) && v > 0 && v <= 60) setRakat(v);
                else if (e.target.value === '') setRakat(0);
              }} onBlur={() => { if (!rakat) setRakat(1); }} />
              <button type="button" className="stepper__btn" onClick={() => setRakat(Math.min(60, rakat + 1))}>+</button>
            </div>
          </div>
        </div>
      </div>

      <div className="card" style={{ marginBottom: 16 }}>
        <div className="card__title" style={{ marginBottom: 12 }}>Audio effects</div>
        <div className="radio-group">
          <div className={'radio-card ' + (effects === 'recommended' ? 'radio-card--active' : '')} onClick={() => setEffects('recommended')}>
            <div className="radio-card__dot" />
            <div>
              <div className="radio-card__title">Open audio editor</div>
              <div className="radio-card__sub">Tune noise reduction · EQ · bass/treble · reverb · normalize with live preview</div>
            </div>
          </div>
          <div className={'radio-card ' + (effects === 'none' ? 'radio-card--active' : '')} onClick={() => setEffects('none')}>
            <div className="radio-card__dot" />
            <div>
              <div className="radio-card__title">None (passthrough)</div>
              <div className="radio-card__sub">Use raw audio — useful if already mastered</div>
            </div>
          </div>
        </div>
      </div>

      <div className="card" style={{ marginBottom: 16 }}>
        <div className="card__title" style={{ marginBottom: 12 }}>Output folder</div>
        <div className="row" style={{ gap: 8 }}>
          <input className="input" type="text" value={outputDir} onChange={e => setOutputDir(e.target.value)}
            placeholder="Choose where to save output videos" style={{ flex: 1 }} />
          <button className="btn" type="button" onClick={browseOutputDir}>Browse</button>
        </div>
      </div>

      <div className="card" style={{ marginBottom: 24 }}>
        <div className="card__title" style={{ marginBottom: 12 }}>Theme</div>
        <div className="theme-grid">
          {(themes.length ? themes : _FALLBACK_THEMES).map(t => (
            <div key={t.id}
              className={'theme-swatch ' + (theme === t.id ? 'theme-swatch--active' : '')}
              onClick={() => setTheme(t.id)}>
              <div className="theme-swatch__preview" style={{ background: t.bg, color: t.fg }}>بِسْمِ</div>
              <div className="theme-swatch__name">{t.name}</div>
            </div>
          ))}
        </div>
      </div>

      {startError && (
        <div className="banner banner--info" style={{ borderColor: 'var(--red)', color: 'var(--red)', marginBottom: 16 }}>
          {startError}
        </div>
      )}

      <div className="row">
        <button className="btn" onClick={() => setScreen('setup')}>← Back</button>
        <div className="grow" />
        <span className="muted" style={{ fontSize: 13, marginRight: 10 }}>Est. processing: ~12 min on GPU</span>
        <button className="btn btn--primary btn--lg" disabled={!files.length || starting} onClick={startProcessing}>
          {starting ? 'Starting…' : 'Start processing →'}
        </button>
      </div>
    </div>
  );
}

function formatSize(bytes) {
  if (!bytes) return '0 B';
  const units = ['B', 'KB', 'MB', 'GB'];
  let n = bytes, i = 0;
  while (n >= 1024 && i < units.length - 1) { n /= 1024; i++; }
  return `${n.toFixed(n >= 10 ? 0 : 1)} ${units[i]}`;
}

const _FALLBACK_THEMES = [
  { id: 'midnight-navy',  name: 'Midnight Navy',  bg: 'linear-gradient(135deg, #0d1f3c, #1a3566)', fg: '#e8d5a3' },
  { id: 'emerald-garden', name: 'Emerald Garden', bg: 'linear-gradient(135deg, #0a3d2e, #1a5d48)', fg: '#f0e6c8' },
  { id: 'deep-space',     name: 'Deep Space',     bg: 'linear-gradient(135deg, #0a0818, #232050)', fg: '#d4c8f0' },
  { id: 'desert-gold',    name: 'Desert Gold',    bg: 'linear-gradient(135deg, #3a2a10, #6b5028)', fg: '#f5e6b8' },
];

window.ProjectScreen = ProjectScreen;
