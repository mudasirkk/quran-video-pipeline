// Processing screen — subscribes to /api/pipeline/events (SSE)
const { useState: useProcState, useEffect: useProcEffect, useRef: useProcRef } = React;

const STAGES = [
  { id: 1, key: 's1',  name: 'Audio Effects',           detail: 'Noise reduction · EQ · compression · reverb' },
  { id: 2, key: 's2',  name: 'Full Transcription',      detail: 'Tarteel Quran on GPU — word-level timestamps' },
  { id: 3, key: 's25', name: 'Structure Detection',     detail: 'Fatiha · takbeer clusters · rakat boundaries' },
  { id: 4, key: 's3',  name: 'Per-Rakat Ayah Matching', detail: 'Surah identification · sliding-window DTW alignment' },
  { id: 5, key: 's4',  name: 'Frame Rendering',         detail: 'Generating 30fps frames with word highlighting' },
  { id: 6, key: 's5',  name: 'Video Composition',       detail: 'FFmpeg · NVENC h264' },
];

const CHECKPOINT_ROUTE = {
  audio_editor: 'review-audio',
  segments: 'review-seg',
  ayahs: 'review-ayah',
  theme: 'review-theme',
};

function ProcessingScreen({ setScreen, tweaks, stageState, setStageState }) {
  const [logLines, setLogLines] = useProcState([]);
  const [status, setStatus] = useProcState(null);
  const [errorInfo, setErrorInfo] = useProcState(null);
  const [stderrOpen, setStderrOpen] = useProcState(false);
  const [startedAt, setStartedAt] = useProcState(null);
  const [elapsed, setElapsed] = useProcState(0);
  const logScrollRef = useProcRef(null);
  const sseRef = useProcRef(null);

  const pushLog = (level, text) => setLogLines(prev => {
    const next = [...prev, {
      ts: new Date().toLocaleTimeString('en-US', { hour12: false }),
      level, text: text || ' ',
    }];
    return next.slice(-300);
  });

  // Status polling + SSE subscription
  useProcEffect(() => {
    let pollTimer = null;
    // Initial status fetch
    fetch('/api/pipeline/status').then(r => r.json()).then(s => {
      setStatus(s);
      if (s.started_at) setStartedAt(s.started_at);
      if (s.error) setErrorInfo(s.error);
      setStageState(prev => ({
        ...prev,
        current: s.current_stage,
        progress: s.progress || 0,
        errorStage: s.error?.stage ?? null,
      }));
    });

    // SSE
    const es = new EventSource('/api/pipeline/events');
    sseRef.current = es;
    es.onmessage = (ev) => {
      try {
        const m = JSON.parse(ev.data);
        if (m.type === 'started') {
          setStartedAt(m.ts);
          pushLog('info', '─── Pipeline started ───');
        }
        if (m.type === 'log') pushLog(m.level, m.text);
        if (m.type === 'stage_start') {
          setStageState(prev => ({ ...prev, current: m.stage, progress: 0 }));
        }
        if (m.type === 'checkpoint_pending') {
          // Guard against stale / race-y events: only navigate if the
          // server confirms the checkpoint is still pending with this type.
          const route = CHECKPOINT_ROUTE[m.checkpoint_type];
          if (route) {
            fetch('/api/checkpoint/data')
              .then(r => r.json())
              .then(cp => {
                if (cp && cp.type === m.checkpoint_type) setScreen(route);
              })
              .catch(() => {});
          }
        }
        if (m.type === 'done') {
          pushLog('ok', '═══ Pipeline complete ═══');
          setTimeout(() => setScreen('done'), 900);
        }
        if (m.type === 'error') {
          setErrorInfo({
            kind: m.kind,
            message: m.message,
            stage: m.stage,
            traceback: m.traceback,
          });
          setStageState(prev => ({ ...prev, current: -2, errorStage: m.stage }));
        }
      } catch (e) {}
    };

    // Poll status every 2s as backup (in case SSE blips)
    pollTimer = setInterval(() => {
      fetch('/api/pipeline/status').then(r => r.json()).then(s => {
        setStatus(s);
      }).catch(() => {});
    }, 2000);

    return () => {
      es.close();
      if (pollTimer) clearInterval(pollTimer);
    };
  }, []);

  // Elapsed timer
  useProcEffect(() => {
    if (!startedAt) return;
    const t = setInterval(() => setElapsed(Math.max(0, Date.now() / 1000 - startedAt)), 500);
    return () => clearInterval(t);
  }, [startedAt]);

  // Auto-scroll log
  useProcEffect(() => {
    if (logScrollRef.current) logScrollRef.current.scrollTop = logScrollRef.current.scrollHeight;
  }, [logLines]);

  const current = stageState.current ?? 0;
  const progress = stageState.progress ?? 0;

  const stageStatus = (i) => {
    if (current === -2) {
      const es = stageState.errorStage ?? -1;
      if (i < es) return 'done';
      if (i === es) return 'error';
      return 'pending';
    }
    if (current === 99) return 'done';
    if (i < current) return 'done';
    if (i === current) return 'active';
    return 'pending';
  };

  const overallProgress = current === -2
    ? ((stageState.errorStage ?? 0) + progress) / STAGES.length
    : current === 99 ? 1 : (current + progress) / STAGES.length;

  const cancel = async () => {
    // Not implemented server-side yet; just navigate away.
    setScreen('project');
  };

  const retry = async () => {
    // Restart the pipeline with the same config (future work). For now, go to project.
    setScreen('project');
  };

  return (
    <div className="page">
      <div className="page__kicker">Processing</div>
      <h1 className="page__title">Pipeline running</h1>
      <p className="page__subtitle">
        {status?.gpu_name || 'GPU'} · Tarteel Quran · {STAGES.length} stages
      </p>

      {current === -2 && errorInfo && (
        <div className="error-panel">
          <div className="error-panel__head">
            <div className="error-panel__icon">!</div>
            <div className="grow">
              <div className="error-panel__title">
                Stage {(errorInfo.stage ?? 0) + 1} failed — {errorInfo.kind}
              </div>
              <div className="error-panel__sub">{errorInfo.message}</div>
            </div>
            <button className="btn btn--sm btn--ghost" onClick={() => setStderrOpen(o => !o)}>
              {stderrOpen ? 'Hide' : 'Show'} details
            </button>
          </div>
          {stderrOpen && <div className="error-panel__body">{errorInfo.traceback || '(no traceback captured)'}</div>}
          <div className="error-panel__suggestion">
            <div className="error-panel__suggestion-label">Suggested fix</div>
            {errorInfo.kind?.includes('Memory') || errorInfo.message?.includes('CUDA')
              ? 'Close any other GPU-using apps (browsers, games, AI tools) then restart. Your cached intermediate results may let you resume from the failed stage.'
              : 'Check the log output above for the root cause.'}
          </div>
          <div className="error-panel__actions">
            <button className="btn btn--primary" onClick={retry}>↻ Back to project</button>
            <button className="btn" onClick={() => navigator.clipboard?.writeText(errorInfo.traceback || errorInfo.message || '')}>
              Copy error
            </button>
            <button className="btn btn--ghost">Open log file</button>
          </div>
        </div>
      )}

      <div className="metrics">
        <div className="metric">
          <div className="metric__label">Overall</div>
          <div className="metric__value">{Math.round(overallProgress * 100)}%</div>
          <div className="metric__sub">
            {current === -2 ? 'Halted' : current === 99 ? 'Done' : `${current + 1} of ${STAGES.length}`}
          </div>
        </div>
        <div className="metric">
          <div className="metric__label">Elapsed</div>
          <div className="metric__value">{formatElapsed(elapsed)}</div>
          <div className="metric__sub">{status?.running ? 'running' : 'idle'}</div>
        </div>
        <div className="metric">
          <div className="metric__label">Stage</div>
          <div className="metric__value">{current >= 0 && current < STAGES.length ? STAGES[current].name : '—'}</div>
          <div className="metric__sub">{current === 99 ? 'complete' : current === -2 ? 'error' : 'active'}</div>
        </div>
        <div className="metric">
          <div className="metric__label">Stream</div>
          <div className="metric__value">{logLines.length}</div>
          <div className="metric__sub">log lines</div>
        </div>
      </div>

      <div style={{ marginBottom: 14 }}>
        <div className="progress">
          <div className="progress__fill" style={{
            width: `${overallProgress * 100}%`,
            background: current === -2 ? 'var(--red)' : 'var(--accent)'
          }} />
        </div>
      </div>

      {tweaks.stageStyle === 'card' && (
        <div className="stages">
          {STAGES.map((s, i) => {
            const st = stageStatus(i);
            return (
              <div key={s.key} className={'stage stage--' + st}>
                <div className="stage__num">{st === 'done' ? '✓' : st === 'error' ? '!' : s.id}</div>
                <div className="stage__body">
                  <div className="stage__name">{s.name}</div>
                  <div className="stage__detail">{s.detail}</div>
                  {st === 'active' && (
                    <div className="stage__bar"><div className="stage__bar-fill" style={{ width: `${progress * 100}%` }} /></div>
                  )}
                </div>
                <div className="stage__status">
                  {st === 'done' && 'Complete'}
                  {st === 'active' && `${Math.round(progress * 100)}%`}
                  {st === 'pending' && 'Pending'}
                  {st === 'error' && 'Failed'}
                </div>
              </div>
            );
          })}
        </div>
      )}

      {tweaks.stageStyle === 'list' && (
        <div className="timeline">
          {STAGES.map((s, i) => {
            const st = stageStatus(i);
            return (
              <div key={s.key} className={'timeline-item timeline-item--' + st}>
                <div className="timeline-item__row">
                  <span className="timeline-item__name">Stage {s.id} · {s.name}</span>
                  <span className="timeline-item__meta">
                    {st === 'done' ? '✓ done' : st === 'active' ? `${Math.round(progress*100)}%` : st === 'error' ? 'FAILED' : 'pending'}
                  </span>
                </div>
                <div className="timeline-item__detail">{s.detail}</div>
              </div>
            );
          })}
        </div>
      )}

      {tweaks.stageStyle === 'pipeline' && (
        <div className="pipeline">
          {STAGES.map((s, i) => {
            const st = stageStatus(i);
            return (
              <div key={s.key} className={'pipeline-node pipeline-node--' + st}>
                <div className="pipeline-node__head"><span>●</span> Stage {s.id}</div>
                <div className="pipeline-node__name">{s.name}</div>
                <div className="pipeline-node__meta">
                  {st === 'active' ? `${Math.round(progress*100)}%` : st === 'done' ? '✓' : st === 'error' ? 'failed' : '—'}
                </div>
              </div>
            );
          })}
        </div>
      )}

      <div className="card__title" style={{ margin: '24px 0 8px', fontSize: 12, letterSpacing: 1, textTransform: 'uppercase', color: 'var(--text-dim)' }}>Log</div>
      <div className="log" ref={logScrollRef}>
        {logLines.map((l, i) => (
          <div key={i} className={`log__line log__line--${l.level}`}>
            <span className="log__ts">{l.ts}</span>{l.text}
          </div>
        ))}
      </div>

      <div className="row" style={{ marginTop: 20 }}>
        <button className="btn btn--danger" onClick={cancel}>Cancel processing</button>
        <div className="grow" />
        {current >= 0 && current < STAGES.length && (
          <span className="muted" style={{ fontSize: 13 }}>Processing runs on the server. Safe to switch tabs.</span>
        )}
      </div>
    </div>
  );
}

function formatElapsed(secs) {
  const s = Math.floor(secs % 60).toString().padStart(2, '0');
  const m = Math.floor(secs / 60).toString();
  return `${m}:${s}`;
}

window.ProcessingScreen = ProcessingScreen;
