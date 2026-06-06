# Active TODO Items

<!-- Only active items live here. Remove when completed. -->

## Interactive Audio Editor (replaces Audacity step)

Approved plan: `orchestration/audio-editor-implementation-plan.html`
Decisions: D1 hybrid preview · D2 open every run + multi-recording · D3
audiowaveform binary for peaks · D4 replace batch Stage 1.5 · D5 add
treble + bass + normalize.

### Done
- [x] A1. Effects: bass/treble shelves + peak-normalize (effects + chain + config + tests)
- [x] A2. `qvp/audio/peaks.py` (audiowaveform + numpy fallback) + tests
- [x] A3. Routes `/api/audio/{peaks,raw,preview}` + path allowlist + tests
- [x] B1-B5. AudioEditorScreen.jsx (waveform, regions, sliders, undo/redo, A/B),
       audioGraph.js Web Audio preview, noise-sample region, multi-recording tabs
- [x] C1. `audio_editor` checkpoint in pipeline.py (v1 + v2), audio_effects.json resume
- [x] C2. apply_effects honors editor noise_region; UI config builder front-door
- [x] C3. ProcessingScreen route + ProjectScreen multi-file attach
- [x] D2. Docs (CLAUDE.md architecture + checkpoint)

### Remaining (needs the user's machine — GPU/ffmpeg/browser, not available in CI sandbox)
- [ ] Install BBC `audiowaveform` binary on the target machine (peaks fall back to
      numpy until then) — see https://github.com/bbc/audiowaveform
- [ ] Optional: vendor wavesurfer.js into static/ for fully-offline use (currently
      loaded from unpkg CDN, same as the existing React/Babel scripts)
- [ ] D3. End-to-end manual run on a real recording + `--stage` resume verification
- [ ] D1 polish: presets from reciter profiles; live measured-LUFS readout

### Known scope note
This feature makes the **audio editing** fully multi-recording (each recording
edited individually, effects rendered per-recording). The **downstream** pipeline
(transcription/rakat/video) still consumes the primary recording; per-recording
downstream processing is a separate, larger follow-up.
