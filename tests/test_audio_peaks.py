"""Tests for waveform-peak precomputation (qvp/audio/peaks.py).

Exercise the numpy fallback (the audiowaveform binary is optional).
"""

import numpy as np
import pytest

pytest.importorskip("soundfile")

import soundfile as sf

from qvp.audio.peaks import _bucketed_absmax, compute_peaks


def _wav(path, samples, sr=22050):
    sf.write(str(path), samples.astype(np.float32), sr)


def test_bucketed_absmax_basic():
    x = np.array([0.0, 0.5, -0.9, 0.2, 0.1, -1.0], dtype=np.float32)
    peaks = _bucketed_absmax(x, 2)
    assert peaks == pytest.approx([0.9, 1.0], abs=1e-6)


def test_bucketed_absmax_empty():
    assert _bucketed_absmax(np.array([], dtype=np.float32), 4) == []


def test_compute_peaks_length_and_range(tmp_path):
    sr, dur = 22050, 4.0
    t = np.arange(int(sr * dur)) / sr
    _wav(tmp_path / "t.wav", np.sin(2 * np.pi * 220 * t) * 0.6, sr)
    res = compute_peaks(str(tmp_path / "t.wav"), pixels_per_second=10)
    assert res["duration"] == pytest.approx(dur, abs=0.1)
    assert res["length"] == len(res["peaks"]) == pytest.approx(dur * 10, abs=2)
    assert all(0.0 <= p <= 1.0 for p in res["peaks"])
    assert max(res["peaks"]) > 0.5
    assert res["source"].startswith(("numpy", "audiowaveform"))


def test_compute_peaks_silence(tmp_path):
    _wav(tmp_path / "s.wav", np.zeros(22050 * 2, dtype=np.float32))
    res = compute_peaks(str(tmp_path / "s.wav"), pixels_per_second=10)
    assert max(res["peaks"]) == pytest.approx(0.0, abs=1e-6)


def test_compute_peaks_missing_file():
    with pytest.raises(FileNotFoundError):
        compute_peaks("/no/such/file.wav")
