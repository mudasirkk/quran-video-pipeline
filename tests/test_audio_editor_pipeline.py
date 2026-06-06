"""
Tests for the audio-editor pipeline wiring (pipeline.run_audio_editor and the
_audio_editor_enabled gate).

The browser checkpoint is stubbed so we can assert the editor's result is
applied back into the config and persisted for --stage resume.
"""

import json
import os

import pytest

import pipeline
from qvp.audio.effects_chain import resolve_effects_config


def _base_config(tmp_path):
    return {
        "input_audio": str(tmp_path / "rec.wav"),
        "output": {"directory": str(tmp_path / "out")},
        "audio_effects": {
            "universal": {
                "noise_reduction": {"enabled": True, "prop_decrease": 0.8},
                "bass": {"enabled": False, "gain_db": 0.0},
                "loudness": {"enabled": True, "target_lufs": -16},
            },
            "interactive": True,
        },
    }


def test_editor_enabled_gate():
    assert pipeline._audio_editor_enabled({"audio_effects": {"interactive": True}})
    assert not pipeline._audio_editor_enabled({"audio_effects": {"interactive": False}})
    assert not pipeline._audio_editor_enabled({})  # CLI default off


def test_run_audio_editor_applies_result(tmp_path, monkeypatch):
    cfg = _base_config(tmp_path)
    segments = [
        {"type": "silence", "start_ms": 0, "end_ms": 2000},
        {"type": "recitation", "start_ms": 2000, "end_ms": 5000},
    ]

    captured = {}

    def fake_run_checkpoint(cp_type, config, data, extra=None):
        captured["type"] = cp_type
        captured["data"] = data
        # Simulate the browser returning tuned effects + a noise region.
        return {
            "effects": {
                "bass": {"enabled": True, "gain_db": 6.0},
                "loudness": {"enabled": True, "target_lufs": -14},
            },
            "noise_region": {"start_ms": 100, "end_ms": 1500},
            "per_recording": {cfg["input_audio"]: {"effects": {"bass": {"enabled": True}}}},
        }

    monkeypatch.setattr("qvp.ui.pipeline_bridge.run_checkpoint", fake_run_checkpoint)

    out_cfg = pipeline.run_audio_editor(cfg, segments, raw_audio=None)

    # Checkpoint type + payload shape.
    assert captured["type"] == "audio_editor"
    assert captured["data"]["primary"] == cfg["input_audio"]
    assert captured["data"]["silence_regions"] == [{"start_ms": 0, "end_ms": 2000}]

    # Result applied to config.
    uni = out_cfg["audio_effects"]["universal"]
    assert uni["bass"] == {"enabled": True, "gain_db": 6.0}
    assert out_cfg["audio_effects"]["noise_region"] == {"start_ms": 100, "end_ms": 1500}
    assert "per_recording" in out_cfg["audio_effects"]

    # resolve_effects_config sees the tuned universal.
    assert resolve_effects_config(out_cfg)["loudness"]["target_lufs"] == -14

    # Persisted for resume.
    saved = os.path.join(cfg["output"]["directory"], "audio_effects.json")
    assert os.path.isfile(saved)
    with open(saved) as f:
        blob = json.load(f)
    assert blob["effects"]["bass"]["gain_db"] == 6.0
    assert blob["noise_region"] == {"start_ms": 100, "end_ms": 1500}
