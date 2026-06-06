"""
Tests for the audio-editor Flask routes (qvp/ui/webapp.py):
  /api/audio/peaks, /api/audio/raw (range), /api/audio/preview.

Uses the Flask test client with a synthetic WAV placed in the uploads dir so the
path allowlist permits it.
"""

import wave

import numpy as np
import pytest

pytest.importorskip("flask")

from qvp.ui import pipeline_bridge, webapp


def _write_wav(path, samples, sr=22050):
    samples = np.clip(samples, -1, 1)
    pcm = (samples * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


@pytest.fixture
def client(tmp_path, monkeypatch):
    # Point the uploads dir at a temp location and seed a recording there.
    monkeypatch.setattr(webapp, "_UPLOADS_DIR", tmp_path)
    sr = 22050
    t = np.arange(int(sr * 3)) / sr
    _write_wav(tmp_path / "rec.wav", np.sin(2 * np.pi * 200 * t) * 0.5, sr)
    # Allowlist resolves against the live pipeline config.
    monkeypatch.setattr(pipeline_bridge, "_last_config",
                        {"input_audio": str(tmp_path / "rec.wav")})
    app = webapp.create_app()
    app.config.update(TESTING=True)
    return app.test_client(), str(tmp_path / "rec.wav")


def test_peaks_ok(client):
    c, path = client
    r = c.get(f"/api/audio/peaks?path={path}&pps=10")
    assert r.status_code == 200
    j = r.get_json()
    assert j["length"] == len(j["peaks"])
    assert j["duration"] == pytest.approx(3.0, abs=0.2)
    assert max(j["peaks"]) > 0.3


def test_peaks_rejects_unlisted_path(client):
    c, _ = client
    r = c.get("/api/audio/peaks?path=/etc/passwd")
    assert r.status_code == 403


def test_raw_supports_range(client):
    c, path = client
    r = c.get(f"/api/audio/raw?path={path}", headers={"Range": "bytes=0-99"})
    assert r.status_code == 206
    assert r.headers.get("Accept-Ranges") == "bytes"
    assert len(r.data) == 100


def test_preview_returns_wav(client):
    c, path = client
    r = c.post("/api/audio/preview", json={
        "path": path,
        "start_ms": 0,
        "end_ms": 1000,
        "effects": {"normalize": {"enabled": True, "target_db": -1.0}},
    })
    assert r.status_code == 200
    assert r.data[:4] == b"RIFF"  # WAV header


def test_preview_rejects_unlisted_path(client):
    c, _ = client
    r = c.post("/api/audio/preview", json={"path": "/etc/shadow"})
    assert r.status_code == 403
