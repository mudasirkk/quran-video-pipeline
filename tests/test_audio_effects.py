"""Tests for the audio cleanup chain (qvp/audio/effects*.py).

Build pydub segments straight from numpy (no ffmpeg) and operate on WAVs so the
suite runs in lean CI.
"""

import numpy as np
import pytest

pytest.importorskip("pedalboard")
pytest.importorskip("pydub")

from qvp.audio.effects import (
    apply_bass,
    apply_treble,
    normalize_loudness,
    peak_normalize,
)
from qvp.audio.effects_chain import (
    EFFECTS_CHAIN,
    audio_to_numpy,
    clean_file,
    default_effects,
    numpy_to_audio,
    process_audio,
    resolve_effects,
)


def tone(ms, freq=440, vol=0.3, sr=44100):
    t = np.arange(int(sr * ms / 1000), dtype=np.float32) / sr
    return (np.sin(2 * np.pi * freq * t) * vol).astype(np.float32)


# ── individual effects ────────────────────────────────────────────────


def test_bass_boost_raises_low_energy():
    low = tone(500, freq=100, vol=0.2)
    out = apply_bass(low, 44100, {"gain_db": 9.0, "cutoff_hz": 200})
    assert out.shape == low.shape and out.dtype == np.float32
    assert np.max(np.abs(out)) > np.max(np.abs(low))


def test_bass_zero_gain_passthrough():
    x = tone(200, freq=300)
    assert np.allclose(apply_bass(x, 44100, {"gain_db": 0.0}), x)


def test_treble_cut_lowers_high_energy():
    high = tone(500, freq=8000, vol=0.2)
    out = apply_treble(high, 44100, {"gain_db": -9.0, "cutoff_hz": 4000})
    assert np.max(np.abs(out)) < np.max(np.abs(high))


def test_peak_normalize_hits_target():
    out = peak_normalize(tone(300, vol=0.05), 44100, {"target_db": -1.0})
    assert abs(20 * np.log10(np.max(np.abs(out))) - (-1.0)) < 0.05


def test_peak_normalize_silence_safe():
    x = np.zeros(1000, dtype=np.float32)
    assert np.array_equal(peak_normalize(x, 44100, {"target_db": -1.0}), x)


def test_loudness_preserves_length():
    x = tone(600, vol=0.2)
    out = normalize_loudness(x, 44100, -16)
    assert out.shape == x.shape


# ── config resolution ─────────────────────────────────────────────────


def test_resolve_fills_defaults_and_overrides():
    cfg = resolve_effects({"bass": {"enabled": True, "gain_db": 6.0}})
    assert cfg["bass"] == {
        "enabled": True,
        "cutoff_hz": 200,
        "gain_db": 6.0,
        "q": 0.707,
    }
    assert cfg["loudness"]["target_lufs"] == -16  # untouched default present


def test_resolve_none_is_defaults():
    assert resolve_effects(None) == default_effects()


# ── chain wiring ──────────────────────────────────────────────────────


def test_new_effects_in_chain_order():
    keys = [k for k, _ in EFFECTS_CHAIN]
    assert keys.index("highpass_filter") < keys.index("bass") < keys.index("compressor")
    assert "treble" in keys


def test_process_audio_normalize_post_step():
    quiet = numpy_to_audio(tone(500, vol=0.05), 44100)
    out = process_audio(quiet, {"normalize": {"enabled": True, "target_db": -1.0}})
    samples, _ = audio_to_numpy(out)
    assert 20 * np.log10(np.max(np.abs(samples))) > -3.0


def test_process_audio_no_effects_is_noop():
    seg = numpy_to_audio(tone(200), 44100)
    out = process_audio(seg, {"loudness": {"enabled": False}})
    assert len(out) == len(seg)


# ── clean_file (WAV in/out, ffmpeg-free) ──────────────────────────────


def test_clean_file_writes_wav(tmp_path):
    src = tmp_path / "in.wav"
    numpy_to_audio(tone(800, vol=0.1), 44100).export(src, format="wav")
    dst = tmp_path / "out.wav"
    result = clean_file(
        str(src), str(dst), {"normalize": {"enabled": True, "target_db": -1.0}}
    )
    assert result == str(dst)
    assert dst.is_file() and dst.stat().st_size > 0
