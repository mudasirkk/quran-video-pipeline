/* Guided tour for the style editor: a spotlight on one part of the UI per
 * step, a card explaining it, and an animated cursor that demonstrates the
 * action (clicking a template, selecting, dragging, resizing ...).  Demos
 * only *show* the gesture -- they never change the user's style.
 * Shown on first open; replay with the ? button or the ? key.
 */
'use strict';
(() => {
  const $ = (s) => document.querySelector(s);
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
  const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  const CURSOR = '<svg viewBox="0 0 24 24"><path d="M5 2.5l14 8.6-6.6 1.5-3.3 6.9z" fill="#fff" stroke="#111" stroke-width="1.4" stroke-linejoin="round"/></svg>';

  let root = null, hole = null, card = null, cursor = null, ghost = null;
  let idx = 0, token = 0, cur = { x: 0, y: 0 }, restoreTab = 'templates';

  const arabicFrame = () => window.QVP.frame('arabic');
  const steps = [
    {
      title: 'Welcome to the style editor',
      body: 'Design how your recitation video looks — fonts, translations, background, and where every piece of text sits. This quick tour shows the essentials.',
      target: null,
    },
    {
      title: 'Start from a template',
      body: 'Click any look to apply it instantly. Everything stays editable, and <kbd>Ctrl</kbd>+<kbd>Z</kbd> undoes it.',
      prep: () => { window.QVP.select(null); window.QVP.showTab('templates'); },
      target: () => $('#tplGrid'),
      demo: async () => {
        const t = $('#tplGrid .tpl:nth-child(3)') || $('#tplGrid .tpl');
        if (t) { await moveTo(t); await click(); }
      },
    },
    {
      title: 'Click text to select it',
      body: 'Each piece — surah name, ayah number, the Arabic, every translation — is its own element. Click one to edit just that piece.',
      prep: () => window.QVP.select(null),
      target: () => arabicFrame() || $('#stage'),
      demo: async () => { const f = arabicFrame(); if (f) { await moveTo(f); await click(); } },
    },
    {
      title: 'Drag to move it',
      body: 'Drag it anywhere. Pink guides snap to the centre and to other text — hold <kbd>Shift</kbd> to move freely. Arrow keys nudge it.',
      target: () => arabicFrame() || $('#stage'),
      demo: () => dragDemo('move'),
    },
    {
      title: 'Resize with the handles',
      body: 'Drag a corner or side handle to change the box. Text shrinks to fit its box, so even the longest ayah never runs into other text.',
      target: () => arabicFrame() || $('#stage'),
      demo: () => dragDemo('resize'),
    },
    {
      title: 'Fine-tune the selection',
      body: 'With something selected, this panel shows just its settings: size, its own colour, alignment and exact position. <kbd>Delete</kbd> hides it.',
      prep: () => window.QVP.select('arabic'),
      target: () => $('#panel'),
      demo: async () => { const s = $('#selSize'); if (s) await moveTo(s); const a = $('#selAlign'); if (a) await moveTo(a); },
    },
    {
      title: 'Pick a background',
      body: 'Keep it transparent to lay over your own footage (.mov), or pick a built-in loop, a colour, your own picture or video, or free stock videos (.mp4).',
      prep: () => { window.QVP.select(null); window.QVP.showTab('background'); },
      target: () => $('#bgModes'),
      demo: async () => {
        for (const m of ['builtin', 'upload', 'stock']) {
          const b = $(`#bgModes [data-mode="${m}"]`);
          if (b) await moveTo(b, 550);
        }
      },
    },
    {
      title: 'Text, translations & labels',
      body: 'Choose fonts (or upload your own), add translations in any language, and show the ayah number as 2:255, ﴿٢٥٥﴾ or ۝.',
      prep: () => window.QVP.showTab('text'),
      target: () => $('#panel'),
    },
    {
      title: 'Check your longest ayah',
      body: 'Switch the preview between ayahs from your recording. If anything does not fit, a ⚠ warning appears here — click it to jump straight to it.',
      target: () => $('#ayahPick'),
      demo: async () => { await moveTo($('#sample')); },
    },
    {
      title: 'Preview the motion',
      body: 'Play shows the fade in and out, and moving backgrounds. <kbd>Space</kbd> works too. Safe zones shade where phone apps put their buttons.',
      target: () => $('#play').parentElement,
      demo: async () => { await moveTo($('#play')); await click(); },
    },
    {
      title: 'Save when you are happy',
      body: 'Saves the style — keep it as a template too if you like it. Replay this tour any time with the <b>?</b> button.',
      target: () => $('#finish'),
      demo: async () => { await moveTo($('#finish')); },
    },
  ];

  function build() {
    root = document.createElement('div');
    root.id = 'tourRoot';
    root.innerHTML =
      '<div class="tour-block"></div><div class="tour-hole"></div><div class="tour-ghost" hidden></div>' +
      `<div class="tour-cursor" hidden>${CURSOR}</div>` +
      '<div class="tour-card" role="dialog" aria-modal="true" aria-labelledby="tourTitle" aria-describedby="tourBody">' +
      '<h3 id="tourTitle"></h3><p id="tourBody"></p><div class="tour-dots" aria-hidden="true"></div>' +
      '<div class="tour-foot"><button class="link" id="tourSkip">Skip tour</button><span class="spacer"></span>' +
      '<button id="tourBack">Back</button>' +
      '<button class="primary" id="tourNext">Next</button></div></div>';
    document.body.appendChild(root);
    hole = root.querySelector('.tour-hole');
    card = root.querySelector('.tour-card');
    cursor = root.querySelector('.tour-cursor');
    ghost = root.querySelector('.tour-ghost');
    root.querySelector('#tourSkip').onclick = stop;
    root.querySelector('#tourBack').onclick = () => idx > 0 && show(idx - 1);
    root.querySelector('#tourNext').onclick = () => (idx < steps.length - 1 ? show(idx + 1) : stop());
    root.querySelector('.tour-dots').innerHTML = steps.map(() => '<i></i>').join('');
    cur = { x: window.innerWidth / 2, y: window.innerHeight / 2 };
  }

  function start() {
    if (T.active || !window.QVP) return;
    restoreTab = window.QVP.S.tab === 'selected' ? window.QVP.S.prevTab : window.QVP.S.tab;
    build();
    T.active = true;
    document.addEventListener('keydown', onKey, true);
    window.addEventListener('resize', reposition);
    show(0);
  }

  function stop() {
    if (!T.active) return;
    T.active = false;
    token++;
    if (root) root.remove();
    root = null;
    document.removeEventListener('keydown', onKey, true);
    window.removeEventListener('resize', reposition);
    try { localStorage.setItem('qvp.tourSeen', '1'); } catch (e) { /* private mode */ }
    window.QVP.select(null);
    window.QVP.showTab(restoreTab || 'templates');
  }

  function onKey(e) {
    if (!T.active) return;
    if (e.key === 'Escape') { e.preventDefault(); stop(); }
    else if (e.key === 'ArrowRight' || e.key === 'Enter') { e.preventDefault(); root.querySelector('#tourNext').click(); }
    else if (e.key === 'ArrowLeft') { e.preventDefault(); if (idx > 0) show(idx - 1); }
    else return;
    e.stopPropagation();
  }

  async function show(i) {
    idx = i;
    const my = ++token;
    const st = steps[i];
    ghost.hidden = true;
    if (st.prep) st.prep();
    await sleep(120); // let the panel / selection update before measuring
    if (my !== token) return;
    root.querySelector('#tourTitle').textContent = st.title;
    root.querySelector('#tourBody').innerHTML = st.body;
    root.querySelectorAll('.tour-dots i').forEach((d, j) => d.classList.toggle('on', j === i));
    root.querySelector('#tourBack').disabled = i === 0;
    root.querySelector('#tourNext').textContent = i === steps.length - 1 ? 'Done' : i === 0 ? 'Show me' : 'Next';
    reposition();
    root.querySelector('#tourNext').focus({ preventScroll: true });
    cursor.hidden = !st.demo || reduceMotion;
    if (st.demo && !reduceMotion) loop(st, my);
  }

  async function loop(st, my) {
    await sleep(500);
    while (my === token && T.active) {
      try { await st.demo(); } catch (e) { return; }
      if (my !== token) return;
      await sleep(1100);
      ghost.hidden = true;
    }
  }

  function targetEl() {
    const st = steps[idx];
    return st.target ? st.target() : null;
  }

  function reposition() {
    if (!root) return;
    const el = targetEl();
    const vw = window.innerWidth, vh = window.innerHeight;
    const cw = card.offsetWidth || 320, ch = card.offsetHeight || 160;
    if (!el) {
      hole.classList.add('center');
      Object.assign(hole.style, { left: vw / 2 + 'px', top: vh / 2 + 'px', width: '0px', height: '0px' });
      Object.assign(card.style, { left: (vw - cw) / 2 + 'px', top: (vh - ch) / 2 + 'px' });
      return;
    }
    hole.classList.remove('center');
    const r = el.getBoundingClientRect();
    const pad = 8;
    const box = {
      left: Math.max(4, r.left - pad), top: Math.max(4, r.top - pad),
      right: Math.min(vw - 4, r.right + pad), bottom: Math.min(vh - 4, r.bottom + pad),
    };
    Object.assign(hole.style, {
      left: box.left + 'px', top: box.top + 'px',
      width: box.right - box.left + 'px', height: box.bottom - box.top + 'px',
    });
    const gap = 16;
    let left, top;
    if (box.right + gap + cw <= vw - 8) { left = box.right + gap; top = box.top; }
    else if (box.left - gap - cw >= 8) { left = box.left - gap - cw; top = box.top; }
    else if (box.bottom + gap + ch <= vh - 8) { left = box.left; top = box.bottom + gap; }
    else { left = box.left; top = box.top - gap - ch; }
    left = Math.min(Math.max(8, left), vw - cw - 8);
    top = Math.min(Math.max(8, top), vh - ch - 8);
    Object.assign(card.style, { left: left + 'px', top: top + 'px' });
  }

  // ---- demo animations (visual only) -----------------------------------
  function pointOf(target) {
    if (!target) return cur;
    if (target.x !== undefined && target.getBoundingClientRect === undefined) return target;
    const r = target.getBoundingClientRect();
    return { x: r.left + r.width / 2, y: r.top + r.height / 2 };
  }
  async function moveTo(target, ms = 700) {
    const p = pointOf(target);
    const a = cursor.animate(
      [{ transform: `translate(${cur.x}px, ${cur.y}px)` }, { transform: `translate(${p.x}px, ${p.y}px)` }],
      { duration: ms, easing: 'cubic-bezier(.3,.7,.2,1)', fill: 'forwards' },
    );
    cur = p;
    await a.finished.catch(() => {});
  }
  async function click() {
    const r = document.createElement('div');
    r.className = 'tour-ripple';
    r.style.left = cur.x + 'px';
    r.style.top = cur.y + 'px';
    root && root.appendChild(r);
    await sleep(450);
    r.remove();
  }
  async function dragDemo(mode) {
    const f = arabicFrame();
    if (!f) return;
    const r = f.getBoundingClientRect();
    Object.assign(ghost.style, { left: r.left + 'px', top: r.top + 'px', width: r.width + 'px', height: r.height + 'px' });
    const startPt = mode === 'move' ? { x: r.left + r.width / 2, y: r.top + r.height / 2 } : { x: r.right, y: r.bottom };
    await moveTo(startPt);
    ghost.hidden = false;
    await click();
    const dx = mode === 'move' ? Math.min(70, r.width * 0.12) : Math.min(50, r.width * 0.1);
    const dy = mode === 'move' ? -Math.min(50, r.height * 0.2) : Math.min(40, r.height * 0.15);
    const to = { x: startPt.x + dx, y: startPt.y + dy };
    const frames = mode === 'move'
      ? [{ transform: 'translate(0,0)' }, { transform: `translate(${dx}px, ${dy}px)` }]
      : [{ width: r.width + 'px', height: r.height + 'px' }, { width: r.width + dx + 'px', height: r.height + dy + 'px' }];
    const g = ghost.animate(frames, { duration: 900, easing: 'ease-in-out', fill: 'forwards' });
    await Promise.all([moveTo(to, 900), g.finished.catch(() => {})]);
    await sleep(500);
    const back = ghost.animate(frames.slice().reverse(), { duration: 600, easing: 'ease-in-out', fill: 'forwards' });
    await Promise.all([moveTo(startPt, 600), back.finished.catch(() => {})]);
    ghost.hidden = true;
    ghost.getAnimations().forEach((an) => an.cancel());
  }

  const T = { active: false, start, stop };
  window.QVPTour = T;
})();
