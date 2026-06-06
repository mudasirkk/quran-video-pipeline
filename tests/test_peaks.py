"""
Tests for waveform peak precomputation (qvp/audio/peaks.py).

Writes a synthetic WAV with soundfile and checks the peak overview. The
audiowaveform binary is optional, so these exercise the numpy fallback path
(which is what runs when the binary is absent).
"""

import numpy as np
import pytest

soundfile = pytest.importorskip("soundfile")

from qvp.audio.peaks import _bucketed_absmax, compute_peaks


def _write_wav(path, samples, sr=22050):
    soundfile.write(str(path), samples.astype(np.float32), sr)


def test_bucketed_absmax_basic():
    x = np.array([0.0, 0.5, -0.9, 0.2, 0.1, -1.0], dtype=np.float32)
    peaks = _bucketed_absmax(x, 2)
    assert len(peaks) == 2
    assert peaks[0] == pytest.approx(0.9, abs=1e-6)  # first half
    assert peaks[1] == pytest.approx(1.0, abs=1e-6)  # second half


def test_bucketed_absmax_empty():
    assert _bucketed_absmax(np.array([], dtype=np.float32), 4) == []


def test_compute_peaks_length_and_range(tmp_path):
    sr = 22050
    dur = 4.0
    t = np.arange(int(sr * dur)) / sr
    sig = (np.sin(2 * np.pi * 220 * t) * 0.6).astype(np.float32)
    wav = tmp_path / "tone.wav"
    _write_wav(wav, sig, sr)

    res = compute_peaks(str(wav), pixels_per_second=10)
    assert res["duration"] == pytest.approx(dur, abs=0.1)
    assert res["length"] == len(res["peaks"])
    assert res["length"] == pytest.approx(dur * 10, abs=2)
    assert all(0.0 <= p <= 1.0 for p in res["peaks"])
    assert max(res["peaks"]) > 0.5  # the tone is loud
    assert res["source"].startswith(("numpy", "audiowaveform"))


def test_compute_peaks_silence(tmp_path):
    sr = 22050
    wav = tmp_path / "silence.wav"
    _write_wav(wav, np.zeros(sr * 2, dtype=np.float32), sr)
    res = compute_peaks(str(wav), pixels_per_second=10)
    assert max(res["peaks"]) == pytest.approx(0.0, abs=1e-6)


def test_compute_peaks_missing_file():
    with pytest.raises(FileNotFoundError):
        compute_peaks("/no/such/file.wav")
