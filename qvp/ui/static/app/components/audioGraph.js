/*
 * QVP audio editor — Layer 1 live preview (Web Audio API).
 *
 * Builds a node graph that mirrors the server-side pedalboard/noisereduce chain
 * for INSTANT, APPROXIMATE feedback while dragging sliders. It is intentionally
 * not bit-exact — the "Render preview (exact)" button hits the real Python chain
 * for ground truth. Disabled effects are neutralized (set to a transparent
 * setting) rather than re-wired, which keeps the graph stable during edits.
 *
 * Exposes window.QVPAudioGraph.EffectGraph.
 */
(function () {
  function makeImpulseResponse(ctx, roomSize) {
    // Synthetic decaying-noise IR sized to room_size (0..1). Cosmetic only.
    const seconds = 0.2 + roomSize * 2.8;
    const rate = ctx.sampleRate;
    const length = Math.max(1, Math.floor(rate * seconds));
    const decay = 2 + roomSize * 4;
    const ir = ctx.createBuffer(2, length, rate);
    for (let c = 0; c < 2; c++) {
      const data = ir.getChannelData(c);
      for (let i = 0; i < length; i++) {
        data[i] = (Math.random() * 2 - 1) * Math.pow(1 - i / length, decay);
      }
    }
    return ir;
  }

  class EffectGraph {
    constructor(ctx, sourceNode) {
      this.ctx = ctx;
      this.source = sourceNode;
      this._roomSize = -1;

      this.highpass = ctx.createBiquadFilter(); this.highpass.type = 'highpass';
      this.bass = ctx.createBiquadFilter(); this.bass.type = 'lowshelf';
      this.treble = ctx.createBiquadFilter(); this.treble.type = 'highshelf';
      this.comp = ctx.createDynamicsCompressor();
      this.presence = ctx.createBiquadFilter(); this.presence.type = 'peaking';
      this.warmth = ctx.createBiquadFilter(); this.warmth.type = 'peaking';

      // Reverb wet/dry split.
      this.preReverb = ctx.createGain();
      this.dry = ctx.createGain();
      this.wet = ctx.createGain();
      this.reverb = ctx.createConvolver();
      this.reverbMix = ctx.createGain();

      this.limiter = ctx.createDynamicsCompressor();
      this.makeup = ctx.createGain();

      // Chain: source -> hp -> bass -> treble -> comp -> presence -> warmth
      //        -> preReverb -> (dry + wet->reverb) -> reverbMix -> limiter
      //        -> makeup -> destination
      this.source.connect(this.highpass);
      this.highpass.connect(this.bass);
      this.bass.connect(this.treble);
      this.treble.connect(this.comp);
      this.comp.connect(this.presence);
      this.presence.connect(this.warmth);
      this.warmth.connect(this.preReverb);

      this.preReverb.connect(this.dry);
      this.preReverb.connect(this.wet);
      this.wet.connect(this.reverb);
      this.reverb.connect(this.reverbMix);
      this.dry.connect(this.reverbMix);

      this.reverbMix.connect(this.limiter);
      this.limiter.connect(this.makeup);
      this.makeup.connect(ctx.destination);
    }

    _isOn(fx, key) {
      const cfg = fx && fx[key];
      return cfg && cfg.enabled !== false;
    }

    update(fx) {
      fx = fx || {};
      const t = this.ctx.currentTime;
      const set = (param, val) => { try { param.setTargetAtTime(val, t, 0.01); } catch (e) { param.value = val; } };

      // High-pass: off => drop cutoff near DC so it passes everything.
      const hp = fx.highpass_filter || {};
      set(this.highpass.frequency, this._isOn(fx, 'highpass_filter') ? (hp.cutoff_hz ?? 80) : 10);

      // Bass / Treble shelves: off or zero gain => transparent.
      const bass = fx.bass || {};
      set(this.bass.frequency, bass.cutoff_hz ?? 200);
      set(this.bass.gain, this._isOn(fx, 'bass') ? (bass.gain_db ?? 0) : 0);
      const treb = fx.treble || {};
      set(this.treble.frequency, treb.cutoff_hz ?? 4000);
      set(this.treble.gain, this._isOn(fx, 'treble') ? (treb.gain_db ?? 0) : 0);

      // Compressor: off => ratio 1 / threshold 0 (transparent-ish).
      const c = fx.compressor || {};
      const compOn = this._isOn(fx, 'compressor');
      set(this.comp.threshold, compOn ? (c.threshold_db ?? -20) : 0);
      set(this.comp.ratio, compOn ? (c.ratio ?? 3) : 1);
      set(this.comp.attack, compOn ? (c.attack_ms ?? 10) / 1000 : 0.003);
      set(this.comp.release, compOn ? (c.release_ms ?? 100) / 1000 : 0.25);
      this.comp.knee.value = 0;

      // Parametric EQ: two peaking bands.
      const eq = fx.eq || {};
      const eqOn = this._isOn(fx, 'eq');
      set(this.presence.frequency, eq.presence_boost_hz ?? 3000);
      set(this.presence.gain, eqOn ? (eq.presence_boost_db ?? 0) : 0);
      this.presence.Q.value = 1.0;
      set(this.warmth.frequency, eq.warmth_boost_hz ?? 250);
      set(this.warmth.gain, eqOn ? (eq.warmth_boost_db ?? 0) : 0);
      this.warmth.Q.value = 1.0;

      // Reverb (cosmetic): off => fully dry.
      const rv = fx.reverb || {};
      const rvOn = this._isOn(fx, 'reverb');
      const roomSize = rv.room_size ?? 0.3;
      if (rvOn && roomSize !== this._roomSize) {
        this.reverb.buffer = makeImpulseResponse(this.ctx, roomSize);
        this._roomSize = roomSize;
      }
      set(this.wet, rvOn ? (rv.wet_level ?? 0.15) : 0);
      set(this.dry, rvOn ? (rv.dry_level ?? 0.85) : 1);

      // Limiter: off => ratio 1.
      const lim = fx.limiter || {};
      const limOn = this._isOn(fx, 'limiter');
      set(this.limiter.threshold, limOn ? (lim.threshold_db ?? -1) : 0);
      set(this.limiter.ratio, limOn ? 20 : 1);
      this.limiter.knee.value = 0;
      this.limiter.attack.value = 0.001;
      this.limiter.release.value = 0.05;

      // Loudness/normalize are exact only on the server; keep unity here.
      set(this.makeup, 1.0);
    }

    destroy() {
      try {
        [this.source, this.highpass, this.bass, this.treble, this.comp,
         this.presence, this.warmth, this.preReverb, this.dry, this.wet,
         this.reverb, this.reverbMix, this.limiter, this.makeup]
          .forEach(n => { try { n.disconnect(); } catch (e) {} });
      } catch (e) {}
    }
  }

  window.QVPAudioGraph = { EffectGraph };
})();
