# Active TODO Items

<!-- Only active items live here. Remove when completed. -->

## Interactive Audio Editor (replaces Audacity step)

Approved plan: `orchestration/audio-editor-implementation-plan.html`
Decisions: D1 hybrid preview · D2 open every run + multi-recording (each edited
individually) · D3 audiowaveform binary for peaks · D4 replace batch Stage 1.5 ·
D5 add treble + bass + normalize (alongside existing reverb + loudness).

### Phase A — Backend foundations
- [ ] A1. New effects: bass (low shelf), treble (high shelf), peak-normalize — `qvp/audio/effects.py` + chain + config + tests
- [ ] A2. Waveform peaks: `qvp/audio/peaks.py` (audiowaveform binary, numpy fallback) + test
- [ ] A3. Routes: `/api/audio/peaks`, `/api/audio/raw` (range), `/api/audio/preview` (windowed exact render) + test

### Phase B — Editor front-end
- [ ] B1. Vendor wavesurfer.js v7 + plugins; render waveform from precomputed peaks
- [ ] B2. Layer-1 Web Audio graph (`audioGraph.js`) live slider->AudioParam
- [ ] B3. `ReviewAudioEditorScreen` control surface (all effects, presets, undo/redo, A/B, exact preview)
- [ ] B4. Noise-sample region (seed from silence) -> `y_noise`
- [ ] B5. Multi-recording tabs — edit each attached recording individually in one session

### Phase C — Pipeline wiring
- [ ] C1. New `"audio_editor"` checkpoint in pipeline.py (v1 + v2), opens every run, writes `audio_effects.json` for resume
- [ ] C2. Replace batch Stage 1.5: editor params drive `apply_effects`; multi-recording render
- [ ] C3. ProcessingScreen stage + route mapping; ProjectScreen multi-file attach

### Phase D — Polish & ship
- [ ] D1. Presets from reciter profiles; LUFS measured readout
- [ ] D2. Docs (CLAUDE.md, config comments); remove Audacity from workflow notes
- [ ] D3. End-to-end manual run + resume verification

### Known scope note
Full *downstream* multi-recording pipeline (transcription/video per recording) is
larger than the audio-editing ask. This feature makes the **editing** fully
multi-recording; downstream consumption of multiple processed tracks is a follow-up.
