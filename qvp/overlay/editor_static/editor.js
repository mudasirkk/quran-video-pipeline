/* QVP style editor -- canvas-first editing of the ayah video's look.
 *
 * State lives in S.style (the same JSON as qvp.overlay.style.Style).  Every
 * edit goes through change(), which records undo history, re-syncs the
 * panels and schedules a server render.  The server renders each text
 * element as its own PNG (api/render), so moving an element only moves an
 * <img> -- instant -- and the exact re-render follows when the drag ends.
 */
'use strict';
(() => {
  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => [...r.querySelectorAll(s)];
  const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
  const clone = (o) => JSON.parse(JSON.stringify(o));
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
  const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const sel = (key) => `[data-key="${CSS.escape(key)}"]`;

  const ASPECT = { '16:9': [1920, 1080], '9:16': [1080, 1920], '1:1': [1080, 1080], '4:5': [1080, 1350] };
  const MARGIN = 0.07;
  const MIN_BOX = 0.03;
  const HANDLES = ['nw', 'n', 'ne', 'e', 'se', 's', 'sw', 'w'];
  const NAMES = { header: 'Surah name', number: 'Ayah number', arabic: 'Arabic', translations: 'Translations' };
  const POS_NAMES = { top: 'Top', center: 'Centre', lower: 'Lower third' };

  const S = {
    style: null, opts: null, presets: {}, builtin: [], ref: null,
    sel: null, tab: 'templates', prevTab: 'templates', data: null,
    k: 1, stageW: 0, stageH: 0, hist: [], fut: [], coalesce: null,
    dirty: false, finished: false, snap: true, safe: false,
    bgMode: 'none', bgModePending: false, bgCredit: '', bgKey: null, bgSeq: 0,
    custom: null, renderSeq: 0, warnings: [], stockKind: 'video', playing: false,
  };
  const stage = $('#stage');

  // ---- server ---------------------------------------------------------
  async function api(url, o = {}) {
    if (o.json !== undefined) {
      const body = JSON.stringify(o.json);
      o = { method: 'POST', headers: { 'Content-Type': 'application/json' }, body };
    }
    const r = await fetch(url, o);
    if (r.status === 204) return null;
    if (!r.ok) {
      let msg = r.statusText;
      try { msg = (await r.json()).error || msg; } catch (e) { /* not JSON */ }
      throw new Error(msg);
    }
    const ct = r.headers.get('content-type') || '';
    return ct.includes('json') ? r.json() : r.blob();
  }

  // ---- names ----------------------------------------------------------
  let langNames = null;
  try { langNames = new Intl.DisplayNames(['en'], { type: 'language' }); } catch (e) { /* old browser */ }
  function langName(code) {
    try { return (langNames && langNames.of(code)) || code.toUpperCase(); } catch (e) { return code.toUpperCase(); }
  }
  function edName(id) {
    if (id === 'en.transliteration') return 'Transliteration';
    const e = (S.opts.editions || []).find((x) => x.id === id);
    return e ? `${langName(e.language)} · ${e.name}` : id;
  }
  function elName(key) { return key.startsWith('tr:') ? edName(key.slice(3)) : NAMES[key] || key; }

  // ---- style helpers --------------------------------------------------
  const canvasW = () => ASPECT[S.style.aspect][0];
  const canvasH = () => ASPECT[S.style.aspect][1];
  function trEditions(st = S.style) {
    const eds = [...(st.translations || [])];
    if (st.transliteration && !eds.includes('en.transliteration')) eds.push('en.transliteration');
    return eds;
  }
  function visibleKeys(st = S.style) {
    const k = [];
    if (st.surah_header) k.push('header');
    if (st.ayah_marker === 'label') k.push('number');
    k.push('arabic');
    const eds = trEditions(st);
    if (eds.length) {
      if (st.group_translations) k.push('translations');
      else eds.forEach((e) => k.push('tr:' + e));
    }
    return k;
  }
  const hasBox = (b) => b && b.x != null && b.y != null && b.w != null && b.h != null;
  function ensureEl(key, st = S.style) {
    if (!st.elements[key]) {
      st.elements[key] = { x: null, y: null, w: null, h: null, size: 0, color: '', align: 'center', valign: 'middle' };
    }
    return st.elements[key];
  }
  function inheritedSize(key) { return key === 'arabic' ? S.style.arabic_size : S.style.translation_size; }
  function inheritedColor(key) { return key === 'arabic' || key === 'header' || key === 'number' ? S.style.arabic_color : S.style.translation_color; }
  function roundBox(b) {
    for (const f of ['x', 'y', 'w', 'h']) b[f] = Math.round(b[f] * 10000) / 10000;
    return b;
  }
  /** Custom layout: give newly visible elements a box below the others. */
  function fillMissingBoxes(st) {
    if (st.layout_mode !== 'custom') return;
    const keys = visibleKeys(st);
    let bottom = 0;
    for (const k of keys) { const b = st.elements[k]; if (hasBox(b)) bottom = Math.max(bottom, b.y + b.h); }
    for (const k of keys) {
      const b = ensureEl(k, st);
      if (hasBox(b)) continue;
      const h = 0.14;
      const y = bottom + 0.01 + h <= 1 ? bottom + 0.01 : 1 - h;
      Object.assign(b, { x: MARGIN, y, w: 1 - 2 * MARGIN, h, valign: 'top' });
      bottom = y + h;
    }
  }

  // ---- history --------------------------------------------------------
  const snapshot = () => JSON.stringify(S.style);
  function pushHist(before, tag = null) {
    const now = Date.now();
    if (tag && S.coalesce && S.coalesce.tag === tag && now - S.coalesce.t < 900) { S.coalesce.t = now; return; }
    S.hist.push(before);
    if (S.hist.length > 200) S.hist.shift();
    S.fut = [];
    S.coalesce = tag ? { tag, t: now } : null;
    updateUndo();
  }
  /** Apply *mut* to the style as one undoable step. */
  function change(mut, { tag = null, render = true } = {}) {
    const before = snapshot();
    mut(S.style);
    fillMissingBoxes(S.style);
    if (snapshot() === before) return false;
    pushHist(before, tag);
    S.dirty = true;
    syncAll();
    if (render) scheduleRender();
    return true;
  }
  function undo() {
    if (!S.hist.length) return;
    S.fut.push(snapshot());
    S.style = JSON.parse(S.hist.pop());
    afterHistory();
  }
  function redo() {
    if (!S.fut.length) return;
    S.hist.push(snapshot());
    S.style = JSON.parse(S.fut.pop());
    afterHistory();
  }
  function afterHistory() {
    S.coalesce = null;
    S.bgModePending = false;
    if (S.sel && !visibleKeys().includes(S.sel)) select(null);
    S.dirty = true;
    layoutStage();
    syncAll();
    scheduleRender(0);
  }
  function updateUndo() {
    $('#undo').disabled = !S.hist.length;
    $('#redo').disabled = !S.fut.length;
  }

  // ---- stage geometry -------------------------------------------------
  function layoutStage() {
    const wrap = $('#stageWrap');
    const W = canvasW(), H = canvasH();
    const availW = Math.max(120, wrap.clientWidth - 36);
    const availH = Math.max(120, wrap.clientHeight - 36 - 32);
    S.k = Math.min(availW / W, availH / H);
    S.stageW = W * S.k;
    S.stageH = H * S.k;
    stage.style.width = S.stageW + 'px';
    stage.style.height = S.stageH + 'px';
    drawLayers();
    drawFrames();
  }
  function place(node, x, y, w, h) {
    node.style.left = x * S.k + 'px';
    node.style.top = y * S.k + 'px';
    node.style.width = w * S.k + 'px';
    node.style.height = h * S.k + 'px';
  }
  const fresh = () => S.data && S.data.width === canvasW() && S.data.height === canvasH();

  // ---- rendering ------------------------------------------------------
  let renderTimer = null;
  function scheduleRender(delay = 110) {
    clearTimeout(renderTimer);
    renderTimer = setTimeout(render, delay);
  }
  async function render() {
    clearTimeout(renderTimer);
    const my = ++S.renderSeq;
    $('#busy').hidden = false;
    // A little supersampling keeps small Latin text crisp when the browser scales down.
    const scale = clamp((1.3 * S.stageW * (window.devicePixelRatio || 1)) / canvasW(), 0.35, 1);
    try {
      const data = await api('api/render', { json: { style: S.style, ref: S.ref, scale } });
      if (my !== S.renderSeq) return;
      S.data = data;
      drawLayers();
      drawFrames();
      setStatus();
      syncSelected();
      loadBackground();
      scheduleCheck();
      prefetchCustom();
    } catch (e) {
      if (my === S.renderSeq) setStatus(e.message, true);
    } finally {
      if (my === S.renderSeq) $('#busy').hidden = true;
    }
  }
  function drawLayers() {
    const L = $('#layers');
    L.innerHTML = '';
    if (!fresh()) return;
    const all = (S.data.panel ? [S.data.panel] : []).concat(S.data.elements);
    for (const el of all) {
      const img = new Image();
      img.src = el.src;
      img.alt = '';
      img.dataset.key = el.key;
      img.draggable = false;
      place(img, el.x, el.y, el.w, el.h);
      L.appendChild(img);
    }
  }
  /** Canvas-px rectangle of an element's frame: its box, or its text. */
  function frameRect(el) {
    const W = canvasW(), H = canvasH();
    const b = S.style.elements[el.key];
    if (S.style.layout_mode === 'custom' && hasBox(b)) return { x: b.x * W, y: b.y * H, w: b.w * W, h: b.h * H };
    if (el.box) return { x: el.box[0], y: el.box[1], w: el.box[2], h: el.box[3] };
    const [x0, y0, x1, y1] = el.rect;
    const p = 8;
    return { x: x0 - p, y: y0 - p, w: x1 - x0 + 2 * p, h: y1 - y0 + 2 * p };
  }
  function overflowKeys() {
    const out = new Set();
    for (const w of S.warnings) if (w.ref === S.ref) out.add(w.key);
    if (fresh()) for (const el of S.data.elements) if (el.overflow) out.add(el.key);
    return out;
  }
  function drawFrames() {
    const F = $('#frames');
    F.innerHTML = '';
    if (!fresh()) return;
    const over = overflowKeys();
    for (const el of S.data.elements) {
      const r = frameRect(el);
      const f = document.createElement('div');
      f.className = 'frame' + (el.key === S.sel ? ' sel' : '') + (over.has(el.key) ? ' overflow' : '');
      f.dataset.key = el.key;
      f.tabIndex = 0;
      f.setAttribute('role', 'button');
      f.setAttribute('aria-label', `${elName(el.key)} — click to select, drag to move`);
      place(f, r.x, r.y, r.w, r.h);
      const tag = over.has(el.key) ? `${elName(el.key)} · doesn't fit` : elName(el.key);
      f.innerHTML = `<span class="tag">${esc(tag)}</span>` + HANDLES.map((h) => `<i class="h ${h}" data-h="${h}"></i>`).join('');
      f.addEventListener('pointerdown', onFrameDown);
      f.addEventListener('keydown', (e) => { if (e.key === 'Enter') { e.preventDefault(); select(el.key); } });
      F.appendChild(f);
    }
  }
  function busyText() {
    const bg = S.style.background.kind === 'none' ? 'Transparent overlay → .mov' : 'With background → .mp4';
    return `${canvasW()}×${canvasH()} · ${bg}`;
  }
  function setStatus(msg, err) {
    const s = $('#status');
    s.textContent = msg || busyText();
    s.className = err ? 'err' : '';
    const b = $('#layoutBadge');
    const custom = S.style.layout_mode === 'custom';
    b.textContent = custom ? 'Custom layout' : `Auto layout · ${POS_NAMES[S.style.position]}`;
    b.className = 'badge' + (custom ? ' custom' : '');
  }

  // ---- background -----------------------------------------------------
  let bgUrl = null;
  async function loadBackground() {
    const bg = S.style.background;
    const key = JSON.stringify([bg.kind, bg.value, bg.dim, bg.blur, S.style.aspect]);
    if (key === S.bgKey) return;
    S.bgKey = key;
    const my = ++S.bgSeq;
    const img = $('#bgImg');
    if (bg.kind === 'none') {
      stage.classList.add('checker');
      img.hidden = true;
      $('#bgBusy').hidden = true;
      return;
    }
    stage.classList.remove('checker');
    // Built-in loops are generated on first use: say so if it takes a while.
    const slow = setTimeout(() => { if (my === S.bgSeq) $('#bgBusy').hidden = false; }, 600);
    try {
      const blob = await api('api/background', { json: { style: S.style } });
      if (my !== S.bgSeq || !blob) return;
      if (bgUrl) URL.revokeObjectURL(bgUrl);
      bgUrl = URL.createObjectURL(blob);
      img.src = bgUrl;
      img.hidden = false;
    } catch (e) {
      if (my === S.bgSeq) { S.bgKey = null; setStatus('Background: ' + e.message, true); }
    } finally {
      clearTimeout(slow);
      if (my === S.bgSeq) $('#bgBusy').hidden = true;
    }
  }

  // ---- warnings -------------------------------------------------------
  let checkTimer = null;
  function scheduleCheck() { clearTimeout(checkTimer); checkTimer = setTimeout(check, 650); }
  async function check() {
    const key = snapshot();
    try {
      const r = await api('api/check', { json: { style: S.style } });
      if (key !== snapshot()) return;
      S.warnings = r.warnings;
      renderWarnings();
      drawFrames();
    } catch (e) { /* preview errors are shown by render() */ }
  }
  function renderWarnings() {
    const n = S.warnings.length;
    $('#warnBtn').hidden = !n;
    $('#warnCount').textContent = n === 1 ? '1 fit warning' : `${n} fit warnings`;
    const custom = S.style.layout_mode === 'custom';
    const pop = $('#warnPop');
    pop.innerHTML = `<p>${custom
      ? 'This text is too long for its box even at the smallest size. Make the box bigger or the text smaller.'
      : 'This ayah is too long for the frame even at the smallest size. Use a larger canvas share (Centre), a smaller font or fewer translations.'}</p>`;
    for (const w of S.warnings) {
      const b = document.createElement('button');
      b.textContent = `${w.ref} — ${elName(w.key)}`;
      b.onclick = () => { pop.hidden = true; setRef(w.ref); select(w.key); };
      pop.appendChild(b);
    }
    if (!n) pop.hidden = true;
  }
  function setRef(ref) {
    S.ref = ref;
    $('#sample').value = ref;
    render();
  }

  // ---- custom layout --------------------------------------------------
  function customKey() {
    const s = clone(S.style);
    s.layout_mode = 'auto';
    s.elements = Object.fromEntries(Object.entries(s.elements).map(([k, v]) => [k, [v.size, v.align]]));
    return JSON.stringify(s);
  }
  async function customBoxes() {
    const key = customKey();
    if (S.custom && S.custom.key === key) return S.custom.els;
    try {
      const r = await api('api/layout/custom', { json: { style: S.style } });
      S.custom = { key, els: r.elements };
      return r.elements;
    } catch (e) {
      toast(e.message, true);
      return null;
    }
  }
  let prefetchTimer = null;
  function prefetchCustom() {
    if (S.style.layout_mode === 'custom') return;
    clearTimeout(prefetchTimer);
    prefetchTimer = setTimeout(customBoxes, 450);
  }
  /** Switch to the custom layout (boxes from the longest ayah). No history. */
  async function ensureCustom() {
    if (S.style.layout_mode === 'custom') return true;
    const els = await customBoxes();
    if (!els) return false;
    for (const [k, v] of Object.entries(els)) {
      const old = S.style.elements[k] || {};
      S.style.elements[k] = { ...v, size: old.size || v.size || 0, color: old.color || v.color || '', align: old.align || v.align };
    }
    S.style.layout_mode = 'custom';
    fillMissingBoxes(S.style);
    return true;
  }

  // ---- selection & dragging -------------------------------------------
  function select(key) {
    S.sel = key;
    drawFrames();
    if (key) { showTab('selected'); syncSelected(); } else if (S.tab === 'selected') showTab(S.prevTab);
  }
  function onStageDown(e) {
    if (e.target.closest('.frame')) return;
    if (S.sel) select(null);
  }
  async function onFrameDown(e) {
    if (e.button !== 0 || S.playing) return;
    const frame = e.currentTarget;
    const key = frame.dataset.key;
    const handle = e.target.dataset.h || null;
    e.preventDefault();
    e.stopPropagation();
    frame.focus({ preventScroll: true });
    const before = snapshot();
    const wasSelected = S.sel === key;
    if (!wasSelected) select(key);
    let pt0 = { x: e.clientX, y: e.clientY };
    let latest = pt0;
    let up = false;
    const track = (ev) => { latest = { x: ev.clientX, y: ev.clientY, shift: ev.shiftKey }; };
    const release = () => { up = true; };
    window.addEventListener('pointermove', track);
    window.addEventListener('pointerup', release, { once: true });
    if (S.style.layout_mode !== 'custom') {
      // Only convert when the pointer actually moves (a click just selects).
      while (!up && Math.hypot(latest.x - pt0.x, latest.y - pt0.y) < 3) await sleep(16);
      if (up) { window.removeEventListener('pointermove', track); return; }
      setStatus('Switching to custom layout…');
      if (!(await ensureCustom())) { window.removeEventListener('pointermove', track); return; }
      syncAll();
      await render(); // fresh element images in their new boxes before moving
      if (!S.toldCustom) {
        S.toldCustom = true;
        toast('Custom layout: each piece now has its own box. Canvas → Layout resets it.', false, { label: 'Undo', fn: undo });
      }
    }
    window.removeEventListener('pointermove', track);
    clearTimeout(renderTimer);
    S.renderSeq++; // drop in-flight renders: their positions are stale now
    $('#busy').hidden = true;
    const W = canvasW(), H = canvasH();
    const el = S.style.elements[key];
    const start = { ...el };
    const img = $('#layers img' + sel(key));
    const imgStart = img ? { l: parseFloat(img.style.left), t: parseFloat(img.style.top) } : null;
    const shared = $('#layers img[data-key="panel"]');
    if (shared) shared.remove(); // the auto-layout panel becomes per-element
    stage.classList.add('dragging');
    let liveAt = 0;
    const move = (ev) => {
      const dx = (ev.clientX - pt0.x) / S.stageW;
      const dy = (ev.clientY - pt0.y) / S.stageH;
      let box = handle ? resizeBox(start, handle, dx, dy, key, ev.shiftKey) : snapMove({ ...start, x: start.x + dx, y: start.y + dy }, key, ev.shiftKey);
      box.x = clamp(box.x, 0, 1 - box.w);
      box.y = clamp(box.y, 0, 1 - box.h);
      box = roundBox(box);
      Object.assign(el, { x: box.x, y: box.y, w: box.w, h: box.h });
      const f = $('#frames .frame' + sel(key));
      if (f) place(f, el.x * W, el.y * H, el.w * W, el.h * H);
      if (!handle && img && imgStart) {
        img.style.left = imgStart.l + (el.x - start.x) * W * S.k + 'px';
        img.style.top = imgStart.t + (el.y - start.y) * H * S.k + 'px';
      }
      if (handle && Date.now() - liveAt > 180) { liveAt = Date.now(); render(); }
      syncSelected();
    };
    const end = () => {
      window.removeEventListener('pointermove', move);
      window.removeEventListener('pointerup', end);
      window.removeEventListener('pointercancel', end);
      stage.classList.remove('dragging');
      showGuides([]);
      finishDrag(before);
    };
    // Catch up with where the pointer went while the layout was switching.
    if (latest.x !== pt0.x || latest.y !== pt0.y) move({ clientX: latest.x, clientY: latest.y, shiftKey: latest.shift });
    if (up) { end(); return; }
    window.addEventListener('pointermove', move);
    window.addEventListener('pointerup', end);
    window.addEventListener('pointercancel', end);
  }
  function finishDrag(before) {
    if (snapshot() !== before) {
      pushHist(before);
      S.dirty = true;
      syncAll();
      render();
    }
  }
  function snapTargets(key) {
    const xs = [0.5, MARGIN, 1 - MARGIN];
    const ys = [0.5];
    for (const k of visibleKeys()) {
      const b = S.style.elements[k];
      if (k === key || !hasBox(b)) continue;
      xs.push(b.x, b.x + b.w / 2, b.x + b.w);
      ys.push(b.y, b.y + b.h / 2, b.y + b.h);
    }
    if (S.safe) { ys.push(0.12, 0.78); xs.push(0.86); }
    return { xs, ys };
  }
  function nearest(points, targets, thr) {
    let best = null;
    for (const p of points) {
      for (const t of targets) {
        const d = t - p;
        if (Math.abs(d) <= thr && (!best || Math.abs(d) < Math.abs(best.d))) best = { d, t };
      }
    }
    return best;
  }
  function snapMove(box, key, off) {
    if (!S.snap || off) { showGuides([]); return box; }
    const { xs, ys } = snapTargets(key);
    const g = [];
    const bx = nearest([box.x, box.x + box.w / 2, box.x + box.w], xs, 7 / S.stageW);
    if (bx) { box.x += bx.d; g.push(['v', bx.t]); }
    const by = nearest([box.y, box.y + box.h / 2, box.y + box.h], ys, 7 / S.stageH);
    if (by) { box.y += by.d; g.push(['h', by.t]); }
    showGuides(g);
    return box;
  }
  function resizeBox(s, h, dx, dy, key, off) {
    let x0 = s.x, y0 = s.y, x1 = s.x + s.w, y1 = s.y + s.h;
    if (h.includes('w')) x0 = Math.min(x1 - MIN_BOX, s.x + dx);
    if (h.includes('e')) x1 = Math.max(x0 + MIN_BOX, x1 + dx);
    if (h.includes('n')) y0 = Math.min(y1 - MIN_BOX, s.y + dy);
    if (h.includes('s')) y1 = Math.max(y0 + MIN_BOX, y1 + dy);
    const g = [];
    if (S.snap && !off) {
      const { xs, ys } = snapTargets(key);
      const tx = 7 / S.stageW, ty = 7 / S.stageH;
      let b;
      if (h.includes('w') && (b = nearest([x0], xs, tx))) { x0 += b.d; g.push(['v', b.t]); }
      if (h.includes('e') && (b = nearest([x1], xs, tx))) { x1 += b.d; g.push(['v', b.t]); }
      if (h.includes('n') && (b = nearest([y0], ys, ty))) { y0 += b.d; g.push(['h', b.t]); }
      if (h.includes('s') && (b = nearest([y1], ys, ty))) { y1 += b.d; g.push(['h', b.t]); }
    }
    showGuides(g);
    x0 = clamp(x0, 0, 1); x1 = clamp(x1, 0, 1); y0 = clamp(y0, 0, 1); y1 = clamp(y1, 0, 1);
    return { ...s, x: x0, y: y0, w: Math.max(MIN_BOX, x1 - x0), h: Math.max(MIN_BOX, y1 - y0) };
  }
  function showGuides(list) {
    const G = $('#guides');
    G.innerHTML = '';
    for (const [dir, t] of list) {
      const i = document.createElement('i');
      i.className = dir;
      if (dir === 'v') i.style.left = t * S.stageW + 'px';
      else i.style.top = t * S.stageH + 'px';
      G.appendChild(i);
    }
  }
  async function nudge(dx, dy) {
    if (!S.sel) return;
    const before = snapshot();
    if (!(await ensureCustom())) return;
    const b = S.style.elements[S.sel];
    b.x = clamp(b.x + dx, 0, 1 - b.w);
    b.y = clamp(b.y + dy, 0, 1 - b.h);
    roundBox(b);
    pushHist(before, 'nudge:' + S.sel);
    S.dirty = true;
    syncAll();
    scheduleRender(220);
  }
  function hideElement(key) {
    if (key === 'arabic') { toast('The Arabic is always shown — resize or restyle it instead.'); return; }
    const name = elName(key);
    change((s) => {
      if (key === 'header') s.surah_header = false;
      else if (key === 'number') s.ayah_marker = 'none';
      else if (key === 'translations') { s.translations = []; s.transliteration = false; }
      else if (key.startsWith('tr:')) {
        const ed = key.slice(3);
        if (ed === 'en.transliteration') s.transliteration = false;
        s.translations = s.translations.filter((x) => x !== ed);
      }
    });
    select(null);
    toast(`Hid ${name}`, false, { label: 'Undo', fn: undo });
  }

  // ---- tabs -----------------------------------------------------------
  function showTab(name) {
    if (name !== 'selected') S.prevTab = name;
    S.tab = name;
    $$('#panel > section').forEach((s) => { s.hidden = s.dataset.tab !== name; });
    $$('.rail button').forEach((b) => b.setAttribute('aria-selected', String(b.dataset.tab === name)));
    $('#panel').scrollTop = 0;
    if (name !== 'background') S.bgModePending = false;
    syncBg();
  }

  // ---- panels: generic data-k bindings ---------------------------------
  function outputText(input) {
    const o = input.parentElement.querySelector('output');
    if (!o) return;
    const v = Number(input.value);
    if (o.dataset.zero !== undefined && v === 0) o.textContent = o.dataset.zero;
    else if (o.dataset.pct !== undefined) o.textContent = Math.round(v * 100) + '%';
    else if (o.dataset.ms !== undefined) o.textContent = v + ' ms';
    else o.textContent = v;
  }
  function bindData() {
    $$('[data-k]').forEach((el) => {
      const k = el.dataset.k;
      const handler = () => {
        let v = el.value;
        if (el.type === 'checkbox') v = el.checked;
        else if (el.dataset.num !== undefined) v = Number(el.value);
        outputText(el);
        change((s) => { s[k] = v; }, { tag: 'k:' + k });
      };
      el.addEventListener(el.type === 'range' || el.type === 'color' ? 'input' : 'change', handler);
    });
  }
  function syncData() {
    $$('[data-k]').forEach((el) => {
      const v = S.style[el.dataset.k];
      if (el.type === 'checkbox') el.checked = !!v;
      else if (document.activeElement !== el || el.type === 'range') el.value = v ?? '';
      outputText(el);
    });
    $$('[data-when]').forEach((n) => { n.hidden = !S.style[n.dataset.when]; });
  }
  function setSeg(seg, value) {
    $$('button', seg).forEach((b) => b.setAttribute('aria-checked', String(b.dataset.v === value || b.dataset.mode === value || b.dataset.kind === value)));
  }

  // ---- fonts ----------------------------------------------------------
  function fillFonts() {
    $$('.fontSel').forEach((selEl) => {
      const script = selEl.dataset.script;
      const list = S.opts.fonts.filter((f) => f.custom || f.script === script || (script === 'latin' && f.script === 'arabic'));
      selEl.innerHTML = '<option value="">Auto</option>' + list.map((f) => {
        const note = f.custom ? ' (yours)' : f.installed ? '' : ' ⤓';
        return `<option value="${esc(f.name)}">${esc(f.name + note)}</option>`;
      }).join('');
      selEl.value = S.style[selEl.dataset.k] || '';
      selEl.title = '⤓ = downloaded the first time you use it';
    });
  }
  let fontTarget = 'arabic_font';
  function bindFonts() {
    $$('[data-upload-font]').forEach((b) => {
      b.onclick = () => { fontTarget = b.dataset.uploadFont; $('#fontUpload').click(); };
    });
    $('#fontUpload').onchange = async (e) => {
      const f = e.target.files[0];
      e.target.value = '';
      if (!f) return;
      const fd = new FormData();
      fd.append('file', f);
      try {
        const r = await api('api/fonts/upload', { method: 'POST', body: fd });
        if (!S.opts.fonts.some((x) => x.name === r.name)) S.opts.fonts.push({ name: r.name, script: 'any', custom: true, installed: true });
        fillFonts();
        change((s) => { s[fontTarget] = r.name; });
        toast(`Added font “${r.name}”`);
      } catch (x) { toast(x.message, true); }
    };
  }

  // ---- labels & translations ------------------------------------------
  function renderTrList() {
    const ul = $('#trList');
    const list = S.style.translations || [];
    ul.innerHTML = list.length ? '' : '<li class="empty">No translation — Arabic only.</li>';
    list.forEach((id, i) => {
      const li = document.createElement('li');
      li.innerHTML = `<span title="${esc(id)}">${esc(edName(id))}</span>` +
        `<button title="Move up" aria-label="Move up" ${i ? '' : 'disabled'}>↑</button>` +
        `<button title="Move down" aria-label="Move down" ${i < list.length - 1 ? '' : 'disabled'}>↓</button>` +
        '<button title="Remove" aria-label="Remove">×</button>';
      const [up, down, rm] = $$('button', li);
      up.onclick = () => change((s) => { s.translations.splice(i - 1, 0, s.translations.splice(i, 1)[0]); });
      down.onclick = () => change((s) => { s.translations.splice(i + 1, 0, s.translations.splice(i, 1)[0]); });
      rm.onclick = () => { change((s) => { s.translations.splice(i, 1); }); toast(`Removed ${edName(id)}`, false, { label: 'Undo', fn: undo }); };
      ul.appendChild(li);
    });
  }
  function fillEditions() {
    $('#trOptions').innerHTML = S.opts.editions
      .map((e) => `<option value="${esc(`${langName(e.language)} · ${e.name} (${e.id})`)}"></option>`).join('');
  }
  function editionFromInput(v) {
    v = v.trim();
    const m = v.match(/\(([^()]+)\)\s*$/);
    const id = m ? m[1] : v;
    return S.opts.editions.find((e) => e.id === id) ? id : null;
  }
  function addTranslation() {
    const input = $('#trSearch');
    const id = editionFromInput(input.value);
    if (!id) { toast('Pick a translation from the suggestions (start typing a language).', true); return; }
    if ((S.style.translations || []).includes(id)) { toast('Already added.'); input.value = ''; return; }
    change((s) => { s.translations = [...(s.translations || []), id]; });
    input.value = '';
    toast(`Added ${edName(id)}`);
  }

  // ---- background panel -----------------------------------------------
  function bgModeOf(bg) {
    if (bg.kind === 'image' || bg.kind === 'video') return /[\\/]stock[\\/]/.test(bg.value) ? 'stock' : 'upload';
    return bg.kind;
  }
  function syncBg() {
    const bg = S.style.background;
    if (!S.bgModePending) S.bgMode = bgModeOf(bg);
    setSeg($('#bgModes'), S.bgMode);
    $$('[data-mode-show]').forEach((n) => { n.hidden = n.dataset.modeShow !== S.bgMode; });
    $('#bgAdjust').hidden = bg.kind === 'none';
    $('#bgZoomRow').hidden = bg.kind !== 'image';
    $('#bgDim').value = bg.dim; outputText($('#bgDim'));
    $('#bgBlur').value = bg.blur; outputText($('#bgBlur'));
    $('#bgZoom').checked = !!bg.zoom;
    if (bg.kind === 'color') $('#bgC1').value = bg.value || '#0b1a2a';
    if (bg.kind === 'gradient') {
      const [a, b] = (bg.value || '#0b1a2a,#3a2a10').split(',');
      $('#bgG1').value = a; $('#bgG2').value = b;
    }
    $$('#builtinGrid .thumb').forEach((t) => t.classList.toggle('on', bg.kind === 'builtin' && t.dataset.v === bg.value));
    const file = (bg.kind === 'image' || bg.kind === 'video') && S.bgMode === 'upload' ? bg.value.split(/[\\/]/).pop() : '';
    $('#bgFileName').textContent = file ? `Using ${file}` : '';
    $('#bgCredit').textContent = S.bgMode === 'stock' && (bg.kind === 'image' || bg.kind === 'video') ? S.bgCredit : '';
    $('#stockKeys').hidden = !!S.opts.stock.length;
    $('#stockSearch').hidden = !S.opts.stock.length;
    setSeg($('#stockKind'), S.stockKind);
  }
  function setBg(patch, tag) { change((s) => { Object.assign(s.background, patch); }, { tag }); }
  function bindBackground() {
    $$('#bgModes button').forEach((b) => {
      b.onclick = () => {
        const mode = b.dataset.mode;
        const bg = S.style.background;
        S.bgModePending = mode === 'upload' || mode === 'stock';
        S.bgMode = mode;
        if (mode === 'none') setBg({ kind: 'none', value: '' });
        else if (mode === 'builtin') setBg({ kind: 'builtin', value: bg.kind === 'builtin' ? bg.value : S.opts.builtins[0].name });
        else if (mode === 'color') setBg({ kind: 'color', value: $('#bgC1').value });
        else if (mode === 'gradient') setBg({ kind: 'gradient', value: `${$('#bgG1').value},${$('#bgG2').value}` });
        syncBg();
      };
    });
    const grid = $('#builtinGrid');
    for (const b of S.opts.builtins) {
      const t = document.createElement('button');
      t.className = 'thumb';
      t.dataset.v = b.name;
      t.title = b.description;
      t.innerHTML = `<img loading="lazy" alt="" src="api/thumb/builtin/${encodeURIComponent(b.name)}"><span>${esc(b.name)}${b.animated ? ' · moving' : ''}</span>`;
      t.onclick = () => setBg({ kind: 'builtin', value: b.name });
      grid.appendChild(t);
    }
    $('#bgC1').oninput = () => setBg({ kind: 'color', value: $('#bgC1').value }, 'bgc');
    const grad = () => setBg({ kind: 'gradient', value: `${$('#bgG1').value},${$('#bgG2').value}` }, 'bgg');
    $('#bgG1').oninput = grad;
    $('#bgG2').oninput = grad;
    $('#bgDim').oninput = (e) => { outputText(e.target); setBg({ dim: Number(e.target.value) }, 'bgdim'); };
    $('#bgBlur').oninput = (e) => { outputText(e.target); setBg({ blur: Number(e.target.value) }, 'bgblur'); };
    $('#bgZoom').onchange = (e) => setBg({ zoom: e.target.checked });
    // upload
    const dz = $('#dropZone');
    $('#bgUpload').onchange = (e) => { const f = e.target.files[0]; e.target.value = ''; if (f) uploadBg(f); };
    dz.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); $('#bgUpload').click(); } });
    dz.addEventListener('dragover', (e) => { e.preventDefault(); dz.classList.add('over'); });
    dz.addEventListener('dragleave', () => dz.classList.remove('over'));
    dz.addEventListener('drop', (e) => { e.preventDefault(); dz.classList.remove('over'); const f = e.dataTransfer.files[0]; if (f) uploadBg(f); });
    // stock
    $('#saveKeys').onclick = async () => {
      try {
        const r = await api('api/stock/keys', { json: { pexels: $('#kPexels').value, pixabay: $('#kPixabay').value } });
        S.opts.stock = r.stock;
        syncBg();
        toast(r.stock.length ? `Connected: ${r.stock.join(', ')}` : 'No valid key entered', !r.stock.length);
      } catch (x) { toast(x.message, true); }
    };
    $$('#stockKind button').forEach((b) => { b.onclick = () => { S.stockKind = b.dataset.kind; syncBg(); if ($('#stockQ').value.trim()) stockSearch(); }; });
    $('#stockGo').onclick = stockSearch;
    $('#stockQ').addEventListener('keydown', (e) => { if (e.key === 'Enter') stockSearch(); });
  }
  async function uploadBg(file) {
    const fd = new FormData();
    fd.append('file', file);
    setStatus(`Uploading ${file.name}…`);
    try {
      const r = await api('api/backgrounds/upload', { method: 'POST', body: fd });
      S.bgModePending = false;
      S.bgCredit = '';
      setBg({ kind: r.kind, value: r.value });
      toast(`Background: ${file.name}`);
    } catch (x) { toast(x.message, true); setStatus(); }
  }
  async function stockSearch() {
    const q = $('#stockQ').value.trim();
    if (!q) { $('#stockQ').focus(); return; }
    const msg = $('#stockMsg');
    const res = $('#stockRes');
    msg.textContent = 'Searching…';
    res.innerHTML = '';
    const orient = S.style.aspect === '9:16' || S.style.aspect === '4:5' ? 'portrait' : 'landscape';
    try {
      const items = await api(`api/stock/search?q=${encodeURIComponent(q)}&kind=${S.stockKind}&orientation=${orient}`);
      const providers = [...new Set(items.map((i) => i.provider))].map((p) => p[0].toUpperCase() + p.slice(1));
      msg.textContent = items.length ? `${items.length} results from ${providers.join(' & ')} — click one to use it` : 'No results — try other words.';
      for (const it of items) {
        const b = document.createElement('button');
        b.title = `${it.author} on ${it.provider} · ${it.width}×${it.height}`;
        b.innerHTML = `<img loading="lazy" alt="" src="${esc(it.thumb)}">` + (it.kind === 'video' ? `<span class="dur">${Math.round(it.duration)}s</span>` : '');
        b.onclick = async () => {
          b.classList.add('loading');
          try {
            const r = await api('api/stock/download', { json: { item: it } });
            S.bgModePending = false;
            S.bgCredit = r.credit || '';
            setBg({ kind: r.kind, value: r.value });
            toast(`Using ${it.kind} by ${it.author} (${it.provider})`);
          } catch (x) { toast(x.message, true); } finally { b.classList.remove('loading'); }
        };
        res.appendChild(b);
      }
    } catch (x) { msg.textContent = x.message; }
  }

  // ---- canvas panel ---------------------------------------------------
  function syncCanvas() {
    $$('#aspectGrid button').forEach((b) => b.classList.toggle('on', b.dataset.v === S.style.aspect));
    setSeg($('#posSeg'), S.style.position);
    const custom = S.style.layout_mode === 'custom';
    $('#autoLayout').hidden = custom;
    $('#customLayout').hidden = !custom;
    $('#snapToggle').checked = S.snap;
    $('#safeToggle').checked = S.safe;
    $('#safeBtn').setAttribute('aria-pressed', String(S.safe));
    $('#safe').hidden = !S.safe;
  }
  function bindCanvas() {
    $$('#aspectGrid button').forEach((b) => {
      b.onclick = () => {
        if (change((s) => { s.aspect = b.dataset.v; })) { S.data = null; layoutStage(); }
      };
    });
    $$('#posSeg button').forEach((b) => { b.onclick = () => change((s) => { s.position = b.dataset.v; }); });
    $('#resetLayout').onclick = () => {
      change((s) => {
        s.layout_mode = 'auto';
        for (const el of Object.values(s.elements)) Object.assign(el, { x: null, y: null, w: null, h: null });
      });
      toast('Back to the automatic layout', false, { label: 'Undo', fn: undo });
    };
    $('#snapToggle').onchange = (e) => { S.snap = e.target.checked; };
    const setSafe = (on) => { S.safe = on; syncCanvas(); };
    $('#safeToggle').onchange = (e) => setSafe(e.target.checked);
    $('#safeBtn').onclick = () => setSafe(!S.safe);
  }

  // ---- selected-element panel -----------------------------------------
  function selData() {
    if (!S.sel || !fresh()) return null;
    return S.data.elements.find((e) => e.key === S.sel) || null;
  }
  function syncSelected() {
    if (!S.sel) return;
    const key = S.sel;
    const el = S.style.elements[key] || {};
    const custom = S.style.layout_mode === 'custom';
    $('#selTitle').textContent = elName(key);
    const own = el.size || 0;
    const shown = own || inheritedSize(key);
    const size = $('#selSize');
    if (document.activeElement !== size) size.value = shown;
    const used = selData();
    const out = size.parentElement.querySelector('output');
    out.textContent = used && used.size !== shown ? `${shown}→${used.size}` : shown;
    out.title = used && used.size !== shown ? 'Shrunk to fit — make the box bigger to grow it' : '';
    $('#selSizeAuto').checked = !own;
    $('#selColorOn').checked = !!el.color;
    $('#selColorRow').hidden = !el.color;
    $('#selColor').value = el.color || inheritedColor(key);
    setSeg($('#selAlign'), el.align || 'center');
    setSeg($('#selVAlign'), el.valign || 'middle');
    $$('.custom-only').forEach((n) => { n.hidden = !custom; });
    if (custom && hasBox(el)) {
      for (const [id, f] of [['#selX', 'x'], ['#selY', 'y'], ['#selW', 'w'], ['#selH', 'h']]) {
        if (document.activeElement !== $(id)) $(id).value = (el[f] * 100).toFixed(1);
      }
    }
    $('#selHide').hidden = key === 'arabic';
  }
  function bindSelected() {
    $('#selBack').onclick = () => select(null);
    $('#selSize').oninput = (e) => {
      const v = Number(e.target.value);
      change((s) => { ensureEl(S.sel, s).size = v; }, { tag: 'size:' + S.sel });
    };
    $('#selSizeAuto').onchange = (e) => {
      const key = S.sel;
      change((s) => { ensureEl(key, s).size = e.target.checked ? 0 : inheritedSize(key); });
    };
    $('#selColorOn').onchange = (e) => {
      const key = S.sel;
      change((s) => { ensureEl(key, s).color = e.target.checked ? inheritedColor(key) : ''; });
    };
    $('#selColor').oninput = (e) => change((s) => { ensureEl(S.sel, s).color = e.target.value; }, { tag: 'color:' + S.sel });
    $$('#selAlign button').forEach((b) => { b.onclick = () => change((s) => { ensureEl(S.sel, s).align = b.dataset.v; }); });
    $$('#selVAlign button').forEach((b) => { b.onclick = () => change((s) => { ensureEl(S.sel, s).valign = b.dataset.v; }); });
    for (const [id, f] of [['#selX', 'x'], ['#selY', 'y'], ['#selW', 'w'], ['#selH', 'h']]) {
      $(id).onchange = async (e) => {
        const v = clamp(Number(e.target.value) / 100, f === 'w' || f === 'h' ? MIN_BOX : 0, 1);
        if (!Number.isFinite(v) || !(await ensureCustom())) return;
        change((s) => {
          const b = s.elements[S.sel];
          b[f] = v;
          b.w = clamp(b.w, MIN_BOX, 1); b.h = clamp(b.h, MIN_BOX, 1);
          b.x = clamp(b.x, 0, 1 - b.w); b.y = clamp(b.y, 0, 1 - b.h);
          roundBox(b);
        });
      };
    }
    $('#selCenter').onclick = async () => {
      const before = snapshot();
      if (!(await ensureCustom())) return;
      const b = S.style.elements[S.sel];
      b.x = Math.round(((1 - b.w) / 2) * 10000) / 10000;
      pushHist(before);
      S.dirty = true;
      syncAll();
      render();
    };
    $('#selReset').onclick = async () => {
      if (S.style.layout_mode !== 'custom') { toast('Already in the automatic position.'); return; }
      const key = S.sel;
      const els = await customBoxes();
      if (!els || !els[key]) return;
      const d = els[key];
      change((s) => { Object.assign(s.elements[key], { x: d.x, y: d.y, w: d.w, h: d.h, valign: d.valign }); });
    };
    $('#selHide').onclick = () => hideElement(S.sel);
  }

  // ---- templates ------------------------------------------------------
  function hash(s) { let h = 0; for (let i = 0; i < s.length; i++) h = (h * 31 + s.charCodeAt(i)) | 0; return (h >>> 0).toString(36); }
  async function loadTemplates() {
    const r = await api('api/styles');
    S.presets = r.styles;
    S.builtin = r.builtin;
    renderTemplates();
  }
  function sameStyle(a, b) {
    const norm = (x) => { const c = clone(x); c.elements = c.elements || {}; return JSON.stringify(c, Object.keys(c).sort()); };
    try { return norm(a) === norm(b); } catch (e) { return false; }
  }
  function renderTemplates() {
    const grid = $('#tplGrid');
    grid.innerHTML = '';
    for (const [name, st] of Object.entries(S.presets)) {
      const b = document.createElement('button');
      b.className = 'tpl';
      b.dataset.name = name;
      b.innerHTML = `<img loading="lazy" alt="" src="api/thumb/template/${encodeURIComponent(name)}?v=${hash(JSON.stringify(st))}"><b>${esc(name)}</b>`;
      b.onclick = () => applyTemplate(name);
      if (!S.builtin.includes(name)) {
        const d = document.createElement('button');
        d.className = 'del';
        d.title = `Delete “${name}”`;
        d.setAttribute('aria-label', `Delete template ${name}`);
        d.textContent = '×';
        d.onclick = async (e) => {
          e.stopPropagation();
          if (!confirm(`Delete the template “${name}”?`)) return;
          try {
            await api('api/styles/' + encodeURIComponent(name), { method: 'DELETE' });
            await loadTemplates();
            toast(`Deleted “${name}”`);
          } catch (x) { toast(x.message, true); }
        };
        b.appendChild(d);
      }
      grid.appendChild(b);
    }
    markTemplate();
  }
  function markTemplate() {
    $$('#tplGrid .tpl').forEach((b) => b.classList.toggle('on', sameStyle(S.presets[b.dataset.name], S.style)));
  }
  function applyTemplate(name) {
    const st = clone(S.presets[name]);
    st.elements = st.elements || {};
    S.bgModePending = false;
    S.bgCredit = '';
    if (change((s) => { for (const k of Object.keys(s)) delete s[k]; Object.assign(s, st); })) {
      S.data = null;
      layoutStage();
      toast(`Applied “${name}”`, false, { label: 'Undo', fn: undo });
    }
  }
  async function saveTemplate() {
    const name = $('#tplName').value.trim();
    if (!name) { toast('Type a name for your template first.', true); $('#tplName').focus(); return; }
    if (S.presets[name] && !S.builtin.includes(name) && !confirm(`Replace your template “${name}”?`)) return;
    try {
      await api('api/styles', { json: { name, style: S.style } });
      await loadTemplates();
      $('#tplName').value = '';
      toast(`Saved “${name}”`);
    } catch (x) { toast(x.message, true); }
  }

  // ---- play preview ---------------------------------------------------
  async function play() {
    if (S.playing || !fresh()) return;
    S.playing = true;
    $('#play').disabled = true;
    const fadeMs = S.style.fade_ms;
    const imgs = $$('#layers img');
    const bg = S.style.background;
    const layer = $('#bgLayer');
    const vid = $('#bgVid');
    let usedVideo = false;
    if (bg.kind === 'video' && bg.value) {
      vid.src = 'api/media?path=' + encodeURIComponent(bg.value);
      vid.style.filter = `brightness(${1 - bg.dim}) blur(${(bg.blur * S.k).toFixed(1)}px)`;
      layer.classList.add('playing');
      try { await vid.play(); usedVideo = true; } catch (e) { layer.classList.remove('playing'); }
    }
    if (bg.kind === 'image' && bg.zoom) {
      $('#bgImg').animate([{ transform: 'scale(1)' }, { transform: 'scale(1.08)' }], { duration: 3000 + 2 * fadeMs, easing: 'ease-in-out' });
    }
    imgs.forEach((i) => { i.style.transition = 'none'; i.style.opacity = '0'; });
    await sleep(350);
    imgs.forEach((i) => { i.style.transition = `opacity ${fadeMs}ms linear`; i.style.opacity = '1'; });
    await sleep(fadeMs + 2400);
    imgs.forEach((i) => { i.style.opacity = '0'; });
    await sleep(fadeMs + 450);
    imgs.forEach((i) => { i.style.transition = 'none'; i.style.opacity = '1'; });
    if (usedVideo || layer.classList.contains('playing')) {
      vid.pause();
      layer.classList.remove('playing');
      vid.removeAttribute('src');
      vid.load();
    }
    S.playing = false;
    $('#play').disabled = false;
  }

  // ---- toast ----------------------------------------------------------
  let toastTimer = null;
  function toast(msg, err = false, action = null) {
    const t = $('#toast');
    t.innerHTML = '';
    const span = document.createElement('span');
    span.textContent = msg;
    t.appendChild(span);
    if (action) {
      const b = document.createElement('button');
      b.textContent = action.label;
      b.onclick = () => { t.classList.remove('show'); action.fn(); };
      t.appendChild(b);
    }
    t.classList.toggle('err', !!err);
    t.classList.add('show');
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => t.classList.remove('show'), action ? 5000 : 2800);
  }

  // ---- sync everything ------------------------------------------------
  function syncAll() {
    syncData();
    syncBg();
    renderTrList();
    setSeg($('#markerSeg'), S.style.ayah_marker);
    syncCanvas();
    if (S.sel && !visibleKeys().includes(S.sel)) select(null);
    syncSelected();
    markTemplate();
    updateUndo();
    setStatus();
    drawFrames();
  }

  // ---- keyboard -------------------------------------------------------
  function onKey(e) {
    if (window.QVPTour && window.QVPTour.active) return;
    const a = document.activeElement;
    const tag = a ? a.tagName : '';
    const editing = (tag === 'INPUT' && !['checkbox', 'range', 'color'].includes(a.type)) || tag === 'SELECT' || tag === 'TEXTAREA';
    const mod = e.ctrlKey || e.metaKey;
    if (mod && e.key.toLowerCase() === 'z') {
      if (editing) return; // native text undo
      e.preventDefault();
      if (e.shiftKey) redo(); else undo();
      return;
    }
    if (mod && e.key.toLowerCase() === 'y') { if (!editing) { e.preventDefault(); redo(); } return; }
    if (editing || mod || e.altKey) return;
    const onRange = tag === 'INPUT' && a.type === 'range';
    if (e.key === 'Escape') { $('#warnPop').hidden = true; if (S.sel) select(null); }
    else if (S.sel && !onRange && e.key.startsWith('Arrow')) {
      e.preventDefault();
      const st = e.shiftKey ? 0.02 : 0.004;
      const d = { ArrowLeft: [-st, 0], ArrowRight: [st, 0], ArrowUp: [0, -st], ArrowDown: [0, st] }[e.key];
      nudge(d[0], d[1]);
    } else if (S.sel && (e.key === 'Delete' || e.key === 'Backspace')) { e.preventDefault(); hideElement(S.sel); }
    else if (e.key === ' ' && !(tag === 'BUTTON')) { e.preventDefault(); play(); }
    else if (e.key === '?') { if (window.QVPTour) window.QVPTour.start(); }
  }

  // ---- init -----------------------------------------------------------
  function bindTop() {
    $$('.rail button').forEach((b) => { b.onclick = () => { showTab(b.dataset.tab); }; });
    $('#undo').onclick = undo;
    $('#redo').onclick = redo;
    $('#sample').onchange = (e) => { S.ref = e.target.value; render(); };
    $('#play').onclick = play;
    $('#playFx').onclick = play;
    $('#help').onclick = () => window.QVPTour && window.QVPTour.start();
    $('#warnBtn').onclick = (e) => { e.stopPropagation(); $('#warnPop').hidden = !$('#warnPop').hidden; };
    document.addEventListener('click', (e) => { if (!e.target.closest('#warnPop') && !e.target.closest('#warnBtn')) $('#warnPop').hidden = true; });
    $$('#markerSeg button').forEach((b) => { b.onclick = () => change((s) => { s.ayah_marker = b.dataset.v; }); });
    $('#trAddBtn').onclick = addTranslation;
    $('#trSearch').addEventListener('keydown', (e) => { if (e.key === 'Enter') addTranslation(); });
    $('#trSearch').addEventListener('change', (e) => { if (editionFromInput(e.target.value)) addTranslation(); });
    $('#tplSave').onclick = saveTemplate;
    $('#tplName').addEventListener('keydown', (e) => { if (e.key === 'Enter') saveTemplate(); });
    $('#finish').onclick = finish;
    stage.addEventListener('pointerdown', onStageDown);
    document.addEventListener('keydown', onKey);
    window.addEventListener('beforeunload', (e) => { if (S.dirty && !S.finished) { e.preventDefault(); e.returnValue = ''; } });
    new ResizeObserver(() => layoutStage()).observe($('#stageWrap'));
  }
  async function finish() {
    try {
      await api('api/finish', { json: { style: S.style } });
      S.finished = true;
      if (S.opts.finish_redirect) { location.href = S.opts.finish_redirect; return; }
      const rendering = /render/i.test(S.opts.finish_label);
      $('#doneMsg').textContent = rendering
        ? 'Rendering continues in the terminal. You can close this tab.'
        : 'Your style was saved. You can close this tab.';
      $('#doneOverlay').hidden = false;
      try { localStorage.setItem('qvp.tourSeen', '1'); } catch (e) { /* private mode */ }
    } catch (x) { toast(x.message, true); }
  }
  async function init() {
    try {
      [S.opts, S.style] = await Promise.all([api('api/options'), api('api/style')]);
    } catch (e) { setStatusRaw('Could not load the editor: ' + e.message); return; }
    S.style.elements = S.style.elements || {};
    S.ref = S.opts.samples[0].ref;
    $('#sample').innerHTML = S.opts.samples.map((s) =>
      `<option value="${esc(s.ref)}">${esc(s.ref)} · ${s.words} word${s.words === 1 ? '' : 's'}${s.longest ? ' · longest' : ''}</option>`).join('');
    $('#finish').textContent = S.opts.finish_label;
    fillFonts();
    fillEditions();
    bindData();
    bindFonts();
    bindBackground();
    bindCanvas();
    bindSelected();
    bindTop();
    try { await loadTemplates(); } catch (e) { toast('Templates: ' + e.message, true); }
    layoutStage();
    syncAll();
    showTab('templates');
    await render();
    let seen = false;
    try { seen = !!localStorage.getItem('qvp.tourSeen'); } catch (e) { seen = true; }
    if (!seen && window.QVPTour) window.QVPTour.start();
  }
  function setStatusRaw(t) { $('#status').textContent = t; $('#status').className = 'err'; }

  // Small API for the guided tour.
  window.QVP = {
    S, select, showTab, play, render, toast,
    frame: (key) => $('#frames .frame' + sel(key)),
    elName,
  };
  init();
})();
