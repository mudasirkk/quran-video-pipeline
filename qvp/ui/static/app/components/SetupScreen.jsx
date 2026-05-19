// Setup / first-run screen — wired to /api/setup
const { useState, useEffect, useRef } = React;

function SetupScreen({ setScreen, tweaks }) {
  // Modes: "checking" -> "ready" | "needs-install" | "gpu-missing" | "running" | "done" | "error"
  const [mode, setMode] = useState('checking');
  const [status, setStatus] = useState(null);
  const [progress, setProgress] = useState(0);
  const [currentStep, setCurrentStep] = useState(0);
  const [logLines, setLogLines] = useState([]);
  const [error, setError] = useState(null);
  const [errorHint, setErrorHint] = useState('');
  const [errorLog, setErrorLog] = useState([]);
  const steps = status?.steps || [
    { id: 'gpu',    name: 'Detect NVIDIA GPU',              size: null },
    { id: 'torch',  name: 'Install PyTorch (CUDA 12.4)',    size: '780 MB' },
    { id: 'deps',   name: 'Install Python dependencies',    size: '250 MB' },
    { id: 'fonts',  name: 'Download Arabic & English fonts', size: '1.7 MB' },
    { id: 'model',  name: 'Download Tarteel Quran model',   size: '290 MB' },
    { id: 'ffmpeg', name: 'Verify FFmpeg with NVENC',       size: null },
    { id: 'quran',  name: 'Check Quran text database',      size: '14 MB' },
    { id: 'verify', name: 'Verify installation',             size: null },
  ];

  const sseRef = useRef(null);

  const pushLog = (level, text) => {
    setLogLines(prev => {
      const next = [...prev, {
        ts: new Date().toLocaleTimeString('en-US', { hour12: false }),
        level, text,
      }];
      return next.slice(-200);
    });
  };

  // Initial status check
  useEffect(() => {
    (async () => {
      try {
        const r = await fetch('/api/setup/status');
        const s = await r.json();
        setStatus(s);
        if (s.overall_ready) { setMode('ready'); return; }
        if (!s.gpu || !s.gpu_ok) { setMode('gpu-missing'); return; }
        setMode('needs-install');
      } catch (e) {
        setError(String(e));
        setMode('error');
      }
    })();
  }, []);

  const startSetup = async () => {
    setLogLines([]);
    setProgress(0);
    setCurrentStep(0);
    setMode('running');

    const es = new EventSource('/api/setup/events');
    sseRef.current = es;
    es.onmessage = (ev) => {
      try {
        const m = JSON.parse(ev.data);
        if (m.type === 'log') pushLog(m.level, m.text);
        if (m.type === 'step_start') { setCurrentStep(m.step); setProgress(m.step / steps.length); }
        if (m.type === 'step_done') { setProgress((m.step + 1) / steps.length); }
        if (m.type === 'setup_done') {
          setMode('done'); setProgress(1); es.close();
        }
        if (m.type === 'error') {
          setError(m.message);
          setErrorHint(m.hint || '');
          setErrorLog(Array.isArray(m.recent_log) ? m.recent_log : []);
          setMode('error');
          es.close();
        }
      } catch (e) {}
    };
    es.onerror = () => { /* browser will retry */ };

    try {
      const r = await fetch('/api/setup/run', { method: 'POST' });
      if (!r.ok) {
        const j = await r.json().catch(() => ({}));
        setError(j.message || `HTTP ${r.status}`);
        setMode('error');
        es.close();
      }
    } catch (e) { setError(String(e)); setMode('error'); es.close(); }
  };

  useEffect(() => () => { if (sseRef.current) sseRef.current.close(); }, []);

  // ---------- Checking (initial) ----------
  if (mode === 'checking') {
    return (
      <div className="page">
        <div className="page__kicker">First-run setup</div>
        <h1 className="page__title">Checking your system…</h1>
      </div>
    );
  }

  // ---------- Ready ----------
  if (mode === 'ready') {
    return (
      <div className="page">
        <div className="page__kicker" style={{ color: 'var(--green)' }}>System ready</div>
        <h1 className="page__title">You're all set.</h1>
        <p className="page__subtitle">GPU detected, PyTorch ready, Tarteel model cached, FFmpeg found.</p>
        <div className="card" style={{ marginBottom: 16 }}>
          <div className="card__title" style={{ marginBottom: 12 }}>System</div>
          <div className="checklist">
            <div className="checklist__item"><div className="checklist__icon checklist__icon--ok">✓</div><span>GPU: {status.gpu?.name || '—'}</span><span className="checklist__size">{status.gpu?.memory_mb} MB VRAM</span></div>
            <div className="checklist__item"><div className="checklist__icon checklist__icon--ok">✓</div><span>PyTorch with CUDA</span><span className="checklist__size">—</span></div>
            <div className="checklist__item"><div className="checklist__icon checklist__icon--ok">✓</div><span>FFmpeg on PATH</span><span className="checklist__size">—</span></div>
            <div className="checklist__item"><div className="checklist__icon checklist__icon--ok">✓</div><span>Tarteel Quran model cached</span><span className="checklist__size">—</span></div>
          </div>
        </div>
        <div className="row">
          <button className="btn btn--primary btn--lg" onClick={() => setScreen('project')}>
            Create your first project →
          </button>
        </div>
      </div>
    );
  }

  // ---------- GPU missing ----------
  if (mode === 'gpu-missing') {
    const gpu = status?.gpu;
    return (
      <div className="page">
        <div className="page__kicker" style={{ color: 'var(--red)' }}>Setup blocked</div>
        <h1 className="page__title">No compatible GPU found.</h1>
        <p className="page__subtitle">
          QVP requires an NVIDIA GPU with 6+ GB VRAM. The Tarteel Quran model cannot run on CPU.
        </p>

        <div className="error-panel">
          <div className="error-panel__head">
            <div className="error-panel__icon">!</div>
            <div>
              <div className="error-panel__title">
                {gpu ? `GPU detected but insufficient VRAM (${gpu.memory_mb} MB)` : 'NVIDIA CUDA device not detected'}
              </div>
              <div className="error-panel__sub">Checked via <span className="mono">nvidia-smi</span> and <span className="mono">torch.cuda.is_available()</span>.</div>
            </div>
          </div>
          <div className="error-panel__body">{gpu ? `GPU: ${gpu.name}
VRAM: ${gpu.memory_mb} MB
Required: 6144 MB minimum` : `$ nvidia-smi
Command 'nvidia-smi' not found.
Hint: install the NVIDIA driver, or verify your GPU is recognized.`}</div>
          <div className="error-panel__suggestion">
            <div className="error-panel__suggestion-label">Requirements</div>
            NVIDIA GeForce GTX 1060 / Quadro P2000 or newer · 6+ GB VRAM · CUDA 12.4 compatible driver (550+).
          </div>
          <div className="error-panel__actions">
            <button className="btn btn--primary" onClick={() => window.open('https://www.nvidia.com/Download/index.aspx', '_blank')}>Open NVIDIA driver page</button>
            <button className="btn" onClick={() => navigator.clipboard?.writeText(JSON.stringify(status, null, 2))}>Copy diagnostics</button>
            <button className="btn btn--ghost" onClick={() => window.location.reload()}>Re-check hardware</button>
          </div>
        </div>
      </div>
    );
  }

  // ---------- Needs install ----------
  if (mode === 'needs-install') {
    return (
      <div className="page">
        <div className="page__kicker">First-run setup</div>
        <h1 className="page__title">Let's get QVP ready.</h1>
        <p className="page__subtitle">
          One click installs everything. We'll use your GPU ({status?.gpu?.name}), pull the Tarteel Quran model,
          and verify FFmpeg. About ~1.3 GB, 2–4 minutes on most connections.
        </p>

        <div className="card" style={{ marginBottom: 20 }}>
          <div className="card__title" style={{ marginBottom: 12 }}>What's needed</div>
          <div className="checklist">
            {steps.map((s, i) => {
              const done =
                (s.id === 'gpu'    && status?.gpu_ok)      ||
                (s.id === 'torch'  && status?.torch_cuda)  ||
                (s.id === 'deps'   && status?.deps_ready)  ||
                (s.id === 'fonts'  && status?.fonts_ready)  ||
                (s.id === 'ffmpeg' && status?.ffmpeg)      ||
                (s.id === 'model'  && status?.model_ready) ||
                (s.id === 'quran'  && status?.quran_ready);
              return (
                <div key={s.id} className="checklist__item">
                  <div className={'checklist__icon ' + (done ? 'checklist__icon--ok' : 'checklist__icon--pending')}>
                    {done ? '✓' : (i + 1)}
                  </div>
                  <span>{s.name}</span>
                  <span className="checklist__size">{s.size || '—'}</span>
                </div>
              );
            })}
          </div>
        </div>

        <div className="banner banner--info">
          <strong>GPU-only.</strong> QVP requires an NVIDIA GPU with 6+ GB VRAM to run the Tarteel Quran model. CPU mode is not supported.
        </div>

        <div className="row" style={{ marginTop: 24 }}>
          <button className="btn btn--primary btn--lg" onClick={startSetup}>
            Install &amp; continue
          </button>
          <span className="muted grow" style={{ fontSize: 13 }}>~~1.3 GB · offline-ready after setup</span>
          <button className="btn btn--ghost" onClick={() => setScreen('project')}>
            Skip &amp; continue →
          </button>
        </div>
      </div>
    );
  }

  // ---------- Error ----------
  if (mode === 'error') {
    return (
      <div className="page">
        <div className="page__kicker" style={{ color: 'var(--red)' }}>Setup failed</div>
        <h1 className="page__title">Something went wrong.</h1>
        <div className="error-panel">
          <div className="error-panel__head">
            <div className="error-panel__icon">!</div>
            <div><div className="error-panel__title">{error || 'Unknown error'}</div></div>
          </div>
          {errorHint && (
            <div className="error-panel__suggestion">
              <div className="error-panel__suggestion-label">How to fix</div>
              <pre style={{ whiteSpace: 'pre-wrap', margin: 0, fontFamily: 'inherit' }}>{errorHint}</pre>
            </div>
          )}
          {errorLog.length > 0 && (
            <>
              <div className="error-panel__suggestion-label" style={{ marginTop: 12 }}>Recent log</div>
              <div className="log" style={{ maxHeight: 220 }}>
                {errorLog.map((line, i) => (
                  <div key={i} className="log__line">{line}</div>
                ))}
              </div>
            </>
          )}
          <div className="error-panel__actions">
            <button className="btn btn--primary" onClick={() => window.location.reload()}>Retry</button>
            <button className="btn" onClick={() => navigator.clipboard?.writeText(
              [error, errorHint, ...errorLog].filter(Boolean).join('\n')
            )}>Copy error</button>
            <button className="btn btn--ghost" onClick={() => setScreen('project')}>
              Skip setup &amp; continue →
            </button>
          </div>
        </div>
      </div>
    );
  }

  // ---------- Running / done ----------
  return (
    <div className="page">
      <div className="page__kicker">{mode === 'done' ? 'Setup complete' : 'Installing'}</div>
      <h1 className="page__title">
        {mode === 'done' ? "You're all set." : 'Setting up QVP…'}
      </h1>
      <p className="page__subtitle">
        {mode === 'done'
          ? 'Everything is installed. You can start a new video project.'
          : 'Hang tight. You can watch progress or step away — this is the only time you\'ll wait.'}
      </p>

      <div className="card" style={{ marginBottom: 16 }}>
        <div className="row" style={{ marginBottom: 10 }}>
          <strong>{Math.round(progress * 100)}%</strong>
          <span className="muted grow">
            {mode === 'done' ? 'Complete' : steps[Math.min(currentStep, steps.length - 1)]?.name}
          </span>
          <span className="mono muted" style={{ fontSize: 12 }}>
            {Math.min(currentStep, steps.length)} / {steps.length}
          </span>
        </div>
        <div className="progress"><div className="progress__fill" style={{ width: `${progress * 100}%` }} /></div>

        <div style={{ marginTop: 16 }} className="checklist">
          {steps.map((s, i) => {
            let iconCls = 'checklist__icon--pending';
            let iconCh = i + 1;
            if (i < currentStep || mode === 'done') { iconCls = 'checklist__icon--ok'; iconCh = '✓'; }
            else if (i === currentStep && mode === 'running') { iconCls = 'checklist__icon--run'; iconCh = '↻'; }
            return (
              <div key={s.id} className="checklist__item">
                <div className={'checklist__icon ' + iconCls}>{iconCh}</div>
                <span>{s.name}</span>
                <span className="checklist__size">{s.size || '—'}</span>
              </div>
            );
          })}
        </div>
      </div>

      <div className="card__title" style={{ margin: '24px 0 8px', fontSize: 12, letterSpacing: 1, textTransform: 'uppercase', color: 'var(--text-dim)' }}>Log</div>
      <div className="log">
        {logLines.map((l, i) => (
          <div key={i} className={`log__line log__line--${l.level}`}>
            <span className="log__ts">{l.ts}</span>{l.text}
          </div>
        ))}
      </div>

      {mode === 'done' && (
        <div className="row" style={{ marginTop: 24 }}>
          <button className="btn btn--primary btn--lg" onClick={() => setScreen('project')}>
            Create your first project →
          </button>
        </div>
      )}
    </div>
  );
}

window.SetupScreen = SetupScreen;
