"""Tests for the audio-editor Flask app (qvp/audio/editor.py).

Uses the Flask test client against a synthetic WAV; no browser / ffmpeg.
"""

import threading
import wave

import numpy as np
import pytest

pytest.importorskip("flask")
pytest.importorskip("pedalboard")

from qvp.audio import editor


def _wav(path, sr=22050, secs=3):
    t = np.arange(int(sr * secs)) / sr
    pcm = (np.sin(2 * np.pi * 200 * t) * 0.5 * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


@pytest.fixture
def ctx(tmp_path, monkeypatch):
    monkeypatch.setenv("QVP_PRESETS_FILE", str(tmp_path / "presets.json"))
    src = tmp_path / "rec.wav"
    _wav(src)
    done = threading.Event()
    result: dict = {}
    app = editor.create_app(str(src), finish_event=done, result=result)
    app.config.update(TESTING=True)
    return app.test_client(), str(src), done, result


def test_state_has_defaults_and_presets(ctx):
    c = ctx[0]
    j = c.get("/api/state").get_json()
    assert j["effects"]["loudness"]["target_lufs"] == -16
    assert "Recitation (default)" in j["presets"]
    assert "Recitation (default)" in j["builtins"]


def test_peaks_endpoint(ctx):
    c = ctx[0]
    j = c.get("/api/audio/peaks?pps=10").get_json()
    assert j["length"] == len(j["peaks"])
    assert j["duration"] == pytest.approx(3.0, abs=0.2)


def test_raw_supports_range(ctx):
    c = ctx[0]
    r = c.get("/api/audio/raw", headers={"Range": "bytes=0-99"})
    assert r.status_code == 206
    assert r.headers.get("Accept-Ranges") == "bytes"
    assert len(r.data) == 100


def test_preview_returns_wav(ctx):
    c = ctx[0]
    r = c.post(
        "/api/preview",
        json={
            "start_ms": 0,
            "end_ms": 1000,
            "effects": {"normalize": {"enabled": True, "target_db": -1.0}},
        },
    )
    assert r.status_code == 200
    assert r.data[:4] == b"RIFF"


def test_preset_save_and_delete(ctx):
    c = ctx[0]
    saved = c.post(
        "/api/presets", json={"name": "Mine", "effects": {"reverb": {"enabled": False}}}
    )
    assert saved.status_code == 200 and "Mine" in saved.get_json()
    assert "Mine" in c.get("/api/presets").get_json()
    after = c.post("/api/presets/delete", json={"name": "Mine"}).get_json()
    assert "Mine" not in after


def test_preset_builtin_overwrite_rejected(ctx):
    c = ctx[0]
    r = c.post("/api/presets", json={"name": "Recitation (default)", "effects": {}})
    assert r.status_code == 400


def test_finish_records_result_and_sets_event(ctx):
    c, _src, done, result = ctx
    fx = {"loudness": {"enabled": True, "target_lufs": -13}}
    r = c.post(
        "/api/finish",
        json={"effects": fx, "noise_region": {"start_ms": 0, "end_ms": 500}},
    )
    assert r.get_json()["ok"] is True
    assert done.is_set()
    assert result["effects"] == fx
    assert result["noise_region"] == {"start_ms": 0, "end_ms": 500}
