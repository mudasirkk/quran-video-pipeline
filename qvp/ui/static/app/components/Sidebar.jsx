// Sidebar nav for QVP — enforces linear pipeline progression
const { useContext: useSbContext, useState: useSbState, useEffect: useSbEffect } = React;

// Primary pipeline steps shown in the sidebar.
// Review screens (review-seg, review-ayah, review-theme) are automatic
// checkpoints — the pipeline navigates to them and back. They don't
// appear as separate sidebar items.
const STEPS = [
  { id: 'setup',   label: 'Setup',      icon: '1' },
  { id: 'project', label: 'New Project', icon: '2' },
  { id: 'process', label: 'Processing',  icon: '3' },
  { id: 'done',    label: 'Output',      icon: '4' },
];

// Map every possible screen id to its sidebar step index.
// Review screens map to the 'process' step since they're sub-steps of processing.
const SCREEN_TO_STEP = {
  'setup':        0,
  'project':      1,
  'process':      2,
  'review-seg':   2,
  'review-ayah':  2,
  'review-theme': 2,
  'done':         3,
};

function shortGpu(name) {
  if (!name) return 'GPU';
  return name
    .replace(/^NVIDIA\s+GeForce\s+/i, '')
    .replace(/^NVIDIA\s+/i, '')
    .trim();
}

function shortModel(modelId) {
  if (!modelId) return '—';
  const tail = modelId.split('/').pop();
  return tail.replace(/^whisper-/, '');
}

function Sidebar({ screen, stageState }) {
  const [sys, setSys] = useSbState(null);

  useSbEffect(() => {
    const pull = () => fetch('/api/setup/status')
      .then(r => r.json())
      .then(setSys)
      .catch(() => {});
    pull();
    const t = setInterval(pull, 10000);
    return () => clearInterval(t);
  }, []);

  const currentStepIdx = SCREEN_TO_STEP[screen] ?? 0;
  const gpuName = shortGpu(sys?.gpu?.name);
  const vramGb = sys?.gpu?.memory_mb
    ? (sys.gpu.memory_mb / 1024).toFixed(sys.gpu.memory_mb >= 10240 ? 0 : 1) + ' GB'
    : '—';
  const modelLabel = shortModel(sys?.whisper_model);

  return (
    <aside className="sidebar">
      <div className="brand">
        <div className="brand__mark">Q</div>
        <div>
          <div className="brand__name">QVP</div>
          <div className="brand__sub">v2.0 · {sys?.gpu_ok ? 'GPU' : 'GPU pending'}</div>
        </div>
      </div>

      {STEPS.map((s, i) => {
        const isActive = currentStepIdx === i;
        const isCompleted = i < currentStepIdx;
        const isLocked = i > currentStepIdx;
        const classes = ['nav-item'];
        if (isActive)    classes.push('nav-item--active');
        if (isCompleted) classes.push('nav-item--completed');
        if (isLocked)    classes.push('nav-item--locked');

        // Sidebar is display-only — no step is clickable.
        // Navigation happens through in-page action buttons only.
        return (
          <div
            key={s.id}
            className={classes.join(' ')}
            aria-current={isActive ? 'step' : undefined}
          >
            <span className="nav-item__dot">
              {isCompleted ? '✓' : s.icon}
            </span>
            {s.label}
          </div>
        );
      })}

      <div className="sidebar__spacer" />

      <div className="sidebar__footer">
        <div className="sidebar__footer-row">
          <span><span className={'status-dot' + (sys?.gpu_ok ? '' : ' status-dot--dim')} />GPU</span>
          <span className="mono">{gpuName}</span>
        </div>
        <div className="sidebar__footer-row">
          <span>VRAM</span>
          <span className="mono">{vramGb}</span>
        </div>
        <div className="sidebar__footer-row">
          <span>Model</span>
          <span className="mono" title={sys?.whisper_model || ''}>{modelLabel}</span>
        </div>
      </div>
    </aside>
  );
}

window.Sidebar = Sidebar;
window.SCREEN_TO_STEP = SCREEN_TO_STEP;
