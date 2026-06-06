"""
Tests for Stage 1.5: Audio Effects (qvp/audio/effects*.py + normalize.py)

Uses synthetic audio built with pydub — no real audio files needed.
Follows the same patterns as test_silence.py.
"""

import json
import math
import os
import struct

import numpy as np
import pytest
from pydub import AudioSegment

from qvp.audio.effects import (
    apply_bass,
    apply_compressor,
    apply_eq,
    apply_highpass,
    apply_limiter,
    apply_reverb,
    apply_treble,
    peak_normalize,
    reduce_noise,
)
from qvp.audio.effects_chain import (
    EFFECTS_CHAIN,
    apply_effects,
    audio_to_numpy,
    deep_merge,
    extract_noise_profile,
    numpy_to_audio,
    process_audio,
    resolve_effects_config,
)
from qvp.audio.normalize import normalize_loudness


# ─── Helpers ──────────────────────────────────────────────────────────


def make_tone(duration_ms: int, freq: int = 440, volume_dbfs: float = -10) -> AudioSegment:
    """Generate a sine wave tone at the given frequency and volume."""
    sample_rate = 44100
    num_samples = int(sample_rate * duration_ms / 1000)

    scale = 10 ** (volume_dbfs / 20) * 32767
    raw = struct.pack(
        "<" + "h" * num_samples,
        *[int(math.sin(2 * math.pi * freq * i / sample_rate) * scale) for i in range(num_samples)],
    )

    return AudioSegment(
        data=raw,
        sample_width=2,
        frame_rate=sample_rate,
        channels=1,
    )


def make_silence(duration_ms: int) -> AudioSegment:
    """Generate pure digital silence."""
    return AudioSegment.silent(duration=duration_ms, frame_rate=44100)


def build_audio(*parts: AudioSegment) -> AudioSegment:
    """Concatenate audio parts sequentially."""
    result = parts[0]
    for part in parts[1:]:
        result = result + part
    return result


def save_wav(audio: AudioSegment, path: str):
    """Export an AudioSegment as a WAV file."""
    audio.export(path, format="wav")


def make_numpy_tone(duration_ms: int, freq: int = 440, volume: float = 0.3, sample_rate: int = 44100) -> np.ndarray:
    """Generate a mono sine wave as a float32 numpy array in [-1, 1]."""
    num_samples = int(sample_rate * duration_ms / 1000)
    t = np.arange(num_samples, dtype=np.float32) / sample_rate
    return (np.sin(2 * np.pi * freq * t) * volume).astype(np.float32)


def full_effects_config() -> dict:
    """Return a complete effects config matching config.example.yaml."""
    return {
        "noise_reduction": {
            "enabled": True,
            "stationary": True,
            "prop_decrease": 0.8,
        },
        "highpass_filter": {
            "enabled": True,
            "cutoff_hz": 80,
        },
        "compressor": {
            "enabled": True,
            "threshold_db": -20,
            "ratio": 3.0,
            "attack_ms": 10,
            "release_ms": 100,
        },
        "eq": {
            "enabled": True,
            "presence_boost_hz": 3000,
            "presence_boost_db": 2.0,
            "warmth_boost_hz": 250,
            "warmth_boost_db": 1.5,
        },
        "reverb": {
            "enabled": True,
            "room_size": 0.3,
            "wet_level": 0.15,
            "dry_level": 0.85,
        },
        "limiter": {
            "enabled": True,
            "threshold_db": -1.0,
        },
        "loudness": {
            "enabled": True,
            "target_lufs": -16,
        },
    }


# ─── deep_merge() ────────────────────────────────────────────────────


class TestDeepMerge:
    def test_empty_override(self):
        base = {"a": 1, "b": {"c": 2}}
        assert deep_merge(base, {}) == base

    def test_flat_override(self):
        base = {"a": 1, "b": 2}
        override = {"b": 99}
        assert deep_merge(base, override) == {"a": 1, "b": 99}

    def test_nested_merge(self):
        base = {"eq": {"warmth": 1.5, "presence": 2.0}}
        override = {"eq": {"warmth": 3.0}}
        result = deep_merge(base, override)
        assert result == {"eq": {"warmth": 3.0, "presence": 2.0}}

    def test_deep_nested_merge(self):
        base = {"a": {"b": {"c": 1, "d": 2}}}
        override = {"a": {"b": {"c": 99}}}
        result = deep_merge(base, override)
        assert result == {"a": {"b": {"c": 99, "d": 2}}}

    def test_override_adds_new_keys(self):
        base = {"a": 1}
        override = {"b": 2}
        assert deep_merge(base, override) == {"a": 1, "b": 2}

    def test_override_replaces_non_dict_with_value(self):
        base = {"a": {"nested": True}}
        override = {"a": "replaced"}
        assert deep_merge(base, override) == {"a": "replaced"}

    def test_base_not_mutated(self):
        base = {"eq": {"warmth": 1.5}}
        override = {"eq": {"warmth": 3.0}}
        deep_merge(base, override)
        assert base == {"eq": {"warmth": 1.5}}


# ─── resolve_effects_config() ────────────────────────────────────────


class TestResolveEffectsConfig:
    def test_universal_only(self):
        config = {
            "audio_effects": {
                "universal": {"eq": {"warmth": 1.5}},
            }
        }
        result = resolve_effects_config(config)
        assert result == {"eq": {"warmth": 1.5}}

    def test_no_reciter_specified(self):
        """If reciter key is absent, use universal."""
        config = {
            "audio_effects": {
                "universal": {"compressor": {"ratio": 3.0}},
            }
        }
        result = resolve_effects_config(config)
        assert result == {"compressor": {"ratio": 3.0}}

    def test_reciter_set_to_universal(self):
        config = {
            "audio_effects": {
                "universal": {"reverb": {"room_size": 0.3}},
                "reciter": "universal",
            }
        }
        result = resolve_effects_config(config)
        assert result == {"reverb": {"room_size": 0.3}}

    def test_reciter_with_overrides(self):
        config = {
            "audio_effects": {
                "universal": {
                    "eq": {"warmth": 1.5, "presence": 2.0},
                    "reverb": {"room_size": 0.3},
                },
                "reciter": "sheikh_ahmad",
                "reciters": {
                    "sheikh_ahmad": {
                        "eq": {"warmth": 0.5},
                        "reverb": {"room_size": 0.4},
                    }
                },
            }
        }
        result = resolve_effects_config(config)
        assert result["eq"] == {"warmth": 0.5, "presence": 2.0}
        assert result["reverb"] == {"room_size": 0.4}

    def test_reciter_not_found_falls_back_to_universal(self):
        config = {
            "audio_effects": {
                "universal": {"eq": {"warmth": 1.5}},
                "reciter": "unknown_sheikh",
                "reciters": {},
            }
        }
        result = resolve_effects_config(config)
        assert result == {"eq": {"warmth": 1.5}}

    def test_no_audio_effects_section(self):
        result = resolve_effects_config({})
        assert result == {}


# ─── audio_to_numpy / numpy_to_audio ─────────────────────────────────


class TestAudioConversion:
    def test_mono_roundtrip(self):
        """Convert pydub → numpy → pydub without corruption."""
        original = make_tone(500, freq=440, volume_dbfs=-10)
        samples, sr = audio_to_numpy(original)
        restored = numpy_to_audio(samples, sr, sample_width=2, channels=1)

        assert sr == 44100
        assert samples.ndim == 1
        assert len(restored) == pytest.approx(len(original), abs=5)

    def test_numpy_values_in_range(self):
        audio = make_tone(200, volume_dbfs=-10)
        samples, _ = audio_to_numpy(audio)

        assert samples.dtype == np.float32
        assert np.all(samples >= -1.0)
        assert np.all(samples <= 1.0)

    def test_empty_audio(self):
        audio = AudioSegment.empty()
        samples, sr = audio_to_numpy(audio)
        assert len(samples) == 0


# ─── extract_noise_profile() ─────────────────────────────────────────


class TestExtractNoiseProfile:
    def test_extracts_from_silence_segments(self):
        audio = build_audio(
            make_tone(2000, volume_dbfs=-10),
            make_silence(1500),
            make_tone(2000, volume_dbfs=-10),
        )
        segments = [
            {"type": "audio", "start_ms": 0, "end_ms": 2000, "duration_ms": 2000},
            {"type": "silence", "start_ms": 2000, "end_ms": 3500, "duration_ms": 1500},
            {"type": "audio", "start_ms": 3500, "end_ms": 5500, "duration_ms": 2000},
        ]
        profile = extract_noise_profile(audio, segments)
        assert profile is not None
        assert isinstance(profile, np.ndarray)
        assert profile.dtype == np.float32

    def test_no_silence_segments_returns_none(self):
        audio = make_tone(2000)
        segments = [
            {"type": "audio", "start_ms": 0, "end_ms": 2000, "duration_ms": 2000},
        ]
        assert extract_noise_profile(audio, segments) is None

    def test_uses_longest_silence(self):
        audio = build_audio(
            make_silence(500),
            make_tone(1000, volume_dbfs=-10),
            make_silence(2000),
            make_tone(1000, volume_dbfs=-10),
            make_silence(800),
        )
        segments = [
            {"type": "silence", "start_ms": 0, "end_ms": 500, "duration_ms": 500},
            {"type": "audio", "start_ms": 500, "end_ms": 1500, "duration_ms": 1000},
            {"type": "silence", "start_ms": 1500, "end_ms": 3500, "duration_ms": 2000},
            {"type": "audio", "start_ms": 3500, "end_ms": 4500, "duration_ms": 1000},
            {"type": "silence", "start_ms": 4500, "end_ms": 5300, "duration_ms": 800},
        ]
        profile = extract_noise_profile(audio, segments)
        # Longest silence is 2000 ms → ~88200 samples at 44100 Hz
        expected_samples = int(44100 * 2000 / 1000)
        assert len(profile) == pytest.approx(expected_samples, abs=100)

    def test_caps_at_max_duration(self):
        audio = make_silence(10000)
        segments = [
            {"type": "silence", "start_ms": 0, "end_ms": 10000, "duration_ms": 10000},
        ]
        profile = extract_noise_profile(audio, segments, max_duration_ms=3000)
        # Capped at 3000 ms → ~132300 samples
        expected_samples = int(44100 * 3000 / 1000)
        assert len(profile) == pytest.approx(expected_samples, abs=100)


# ─── Individual effects ──────────────────────────────────────────────


class TestIndividualEffects:
    """Verify each effect processes audio without error and returns valid data."""

    def _assert_valid_output(self, output: np.ndarray, input_samples: np.ndarray):
        """Common assertions for effect output."""
        assert isinstance(output, np.ndarray)
        assert not np.any(np.isnan(output)), "Output contains NaN"
        assert not np.any(np.isinf(output)), "Output contains Inf"

    def test_reduce_noise(self):
        samples = make_numpy_tone(1000, freq=440, volume=0.3)
        # Add some noise
        rng = np.random.default_rng(42)
        noisy = samples + rng.normal(0, 0.02, len(samples)).astype(np.float32)
        cfg = {"stationary": True, "prop_decrease": 0.8}

        result = reduce_noise(noisy, 44100, cfg)
        self._assert_valid_output(result, noisy)
        assert len(result) == len(noisy)

    def test_reduce_noise_with_profile(self):
        samples = make_numpy_tone(1000, freq=440, volume=0.3)
        rng = np.random.default_rng(42)
        noise = rng.normal(0, 0.02, len(samples)).astype(np.float32)
        noisy = samples + noise
        noise_profile = rng.normal(0, 0.02, 22050).astype(np.float32)
        cfg = {"stationary": True, "prop_decrease": 0.8}

        result = reduce_noise(noisy, 44100, cfg, noise_profile=noise_profile)
        self._assert_valid_output(result, noisy)

    def test_highpass_filter(self):
        samples = make_numpy_tone(1000, freq=440, volume=0.3)
        cfg = {"cutoff_hz": 80}

        result = apply_highpass(samples, 44100, cfg)
        self._assert_valid_output(result, samples)

    def test_highpass_attenuates_low_frequency(self):
        """A tone below the cutoff should be significantly attenuated."""
        low_tone = make_numpy_tone(1000, freq=40, volume=0.3)
        cfg = {"cutoff_hz": 200}

        result = apply_highpass(low_tone, 44100, cfg)
        # RMS of output should be much lower than input
        input_rms = np.sqrt(np.mean(low_tone ** 2))
        output_rms = np.sqrt(np.mean(result ** 2))
        assert output_rms < input_rms * 0.5

    def test_compressor(self):
        samples = make_numpy_tone(1000, freq=440, volume=0.5)
        cfg = {"threshold_db": -20, "ratio": 3.0, "attack_ms": 10, "release_ms": 100}

        result = apply_compressor(samples, 44100, cfg)
        self._assert_valid_output(result, samples)

    def test_eq(self):
        samples = make_numpy_tone(1000, freq=440, volume=0.3)
        cfg = {
            "presence_boost_hz": 3000,
            "presence_boost_db": 2.0,
            "warmth_boost_hz": 250,
            "warmth_boost_db": 1.5,
        }

        result = apply_eq(samples, 44100, cfg)
        self._assert_valid_output(result, samples)

    def test_eq_zero_boost_passthrough(self):
        """EQ with zero boost on both bands should return input unchanged."""
        samples = make_numpy_tone(1000, freq=440, volume=0.3)
        cfg = {"presence_boost_db": 0, "warmth_boost_db": 0}

        result = apply_eq(samples, 44100, cfg)
        np.testing.assert_array_equal(result, samples)

    def test_reverb(self):
        samples = make_numpy_tone(1000, freq=440, volume=0.3)
        cfg = {"room_size": 0.3, "wet_level": 0.15, "dry_level": 0.85}

        result = apply_reverb(samples, 44100, cfg)
        self._assert_valid_output(result, samples)
        assert not np.array_equal(result, samples)

    def test_limiter(self):
        samples = make_numpy_tone(1000, freq=440, volume=0.3)
        cfg = {"threshold_db": -1.0}

        result = apply_limiter(samples, 44100, cfg)
        self._assert_valid_output(result, samples)

    def test_limiter_modifies_loud_signal(self):
        """A limiter should alter a loud signal (compression + makeup gain)."""
        loud = make_numpy_tone(1000, freq=440, volume=0.95)
        cfg = {"threshold_db": -6.0}

        result = apply_limiter(loud, 44100, cfg)
        self._assert_valid_output(result, loud)
        # The limiter should actually change the waveform
        assert not np.array_equal(result, loud)


# ─── normalize_loudness() ────────────────────────────────────────────


class TestNormalizeLoudness:
    def test_normalizes_to_target(self):
        """Output loudness should be close to the target LUFS."""
        import pyloudnorm as pyln

        samples = make_numpy_tone(2000, freq=440, volume=0.3)
        target = -16.0

        result = normalize_loudness(samples, 44100, target)

        meter = pyln.Meter(44100)
        output_lufs = meter.integrated_loudness(result)
        assert output_lufs == pytest.approx(target, abs=1.0)

    def test_silent_audio_unchanged(self):
        """Normalization of silence should return the same array."""
        samples = np.zeros(44100, dtype=np.float32)
        result = normalize_loudness(samples, 44100, -16.0)
        np.testing.assert_array_equal(result, samples)

    def test_short_audio_unchanged(self):
        """Audio shorter than 0.4s is returned unchanged (pyloudnorm minimum)."""
        short = make_numpy_tone(200, freq=440, volume=0.3)
        result = normalize_loudness(short, 44100, -16.0)
        np.testing.assert_array_equal(result, short)

    def test_returns_float32(self):
        samples = make_numpy_tone(1000, freq=440, volume=0.3)
        result = normalize_loudness(samples, 44100, -16.0)
        assert result.dtype == np.float32


# ─── process_audio() ─────────────────────────────────────────────────


class TestProcessAudio:
    def test_full_chain(self):
        """All effects applied to a real AudioSegment."""
        audio = make_tone(2000, freq=440, volume_dbfs=-10)
        config = full_effects_config()

        result = process_audio(audio, config)

        assert isinstance(result, AudioSegment)
        assert len(result) > 0

    def test_all_disabled_returns_original(self):
        audio = make_tone(1000, freq=440, volume_dbfs=-10)
        config = {
            "noise_reduction": {"enabled": False},
            "highpass_filter": {"enabled": False},
            "compressor": {"enabled": False},
            "eq": {"enabled": False},
            "reverb": {"enabled": False},
            "limiter": {"enabled": False},
            "loudness": {"enabled": False},
        }

        result = process_audio(audio, config)
        # Should return the same AudioSegment object (no processing)
        assert result is audio

    def test_empty_audio(self):
        audio = AudioSegment.empty()
        config = full_effects_config()

        result = process_audio(audio, config)
        assert len(result) == 0

    def test_empty_config(self):
        """No effects configured at all → passthrough."""
        audio = make_tone(1000, freq=440, volume_dbfs=-10)
        result = process_audio(audio, {})
        assert result is audio

    def test_selective_effects(self):
        """Only some effects enabled."""
        audio = make_tone(2000, freq=440, volume_dbfs=-10)
        config = {
            "highpass_filter": {"enabled": True, "cutoff_hz": 80},
            "limiter": {"enabled": True, "threshold_db": -1.0},
        }

        result = process_audio(audio, config)
        assert isinstance(result, AudioSegment)
        assert len(result) > 0

    def test_with_noise_profile(self):
        """Noise profile is passed to noise reduction."""
        audio = make_tone(2000, freq=440, volume_dbfs=-10)
        rng = np.random.default_rng(42)
        noise_profile = rng.normal(0, 0.01, 22050).astype(np.float32)
        config = {
            "noise_reduction": {"enabled": True, "stationary": True, "prop_decrease": 0.8},
        }

        result = process_audio(audio, config, noise_profile=noise_profile)
        assert isinstance(result, AudioSegment)
        assert len(result) > 0


# ─── apply_effects() integration tests ───────────────────────────────


class TestApplyEffects:
    def test_full_pipeline(self, tmp_path):
        """Integration: config → load file → process → save."""
        audio = build_audio(
            make_tone(2000, freq=440, volume_dbfs=-10),
            make_silence(1500),
            make_tone(2000, freq=440, volume_dbfs=-10),
        )
        wav_path = str(tmp_path / "input.wav")
        save_wav(audio, wav_path)

        output_dir = str(tmp_path / "output")
        config = {
            "input_audio": wav_path,
            "audio_effects": {
                "universal": full_effects_config(),
            },
            "output": {"directory": output_dir},
        }
        segments = [
            {"type": "audio", "start_ms": 0, "end_ms": 2000, "duration_ms": 2000},
            {"type": "silence", "start_ms": 2000, "end_ms": 3500, "duration_ms": 1500},
            {"type": "audio", "start_ms": 3500, "end_ms": 5500, "duration_ms": 2000},
        ]

        result_audio, result_path = apply_effects(config, segments)

        assert isinstance(result_audio, AudioSegment)
        assert len(result_audio) > 0
        assert os.path.exists(result_path)
        assert result_path.endswith("processed_audio.wav")

        # Processed file should be a valid audio file
        processed = AudioSegment.from_file(result_path)
        assert len(processed) > 0

    def test_no_audio_effects_key(self, tmp_path):
        """Config without audio_effects returns the original path."""
        audio = make_tone(1000, volume_dbfs=-10)
        wav_path = str(tmp_path / "input.wav")
        save_wav(audio, wav_path)

        config = {
            "input_audio": wav_path,
            "output": {"directory": str(tmp_path / "out")},
        }

        result_audio, result_path = apply_effects(config, [])
        assert result_path == wav_path
        assert isinstance(result_audio, AudioSegment)
        assert len(result_audio) > 0

    def test_all_disabled_returns_original_path(self, tmp_path):
        """All effects disabled → returns input path, no processing."""
        audio = make_tone(1000, volume_dbfs=-10)
        wav_path = str(tmp_path / "input.wav")
        save_wav(audio, wav_path)

        config = {
            "input_audio": wav_path,
            "audio_effects": {
                "universal": {
                    "noise_reduction": {"enabled": False},
                    "highpass_filter": {"enabled": False},
                    "compressor": {"enabled": False},
                    "eq": {"enabled": False},
                    "reverb": {"enabled": False},
                    "limiter": {"enabled": False},
                    "loudness": {"enabled": False},
                },
            },
            "output": {"directory": str(tmp_path / "out")},
        }

        result_audio, result_path = apply_effects(config, [])
        assert result_path == wav_path
        assert isinstance(result_audio, AudioSegment)

    def test_output_dir_created(self, tmp_path):
        """Output directory is created if it doesn't exist."""
        audio = make_tone(1000, volume_dbfs=-10)
        wav_path = str(tmp_path / "input.wav")
        save_wav(audio, wav_path)

        nested_dir = str(tmp_path / "deep" / "nested" / "output")
        config = {
            "input_audio": wav_path,
            "audio_effects": {
                "universal": {
                    "limiter": {"enabled": True, "threshold_db": -1.0},
                },
            },
            "output": {"directory": nested_dir},
        }

        result_audio, result_path = apply_effects(config, [])
        assert os.path.exists(result_path)

    def test_reciter_profile(self, tmp_path):
        """Per-reciter overrides are applied."""
        audio = make_tone(2000, freq=440, volume_dbfs=-10)
        wav_path = str(tmp_path / "input.wav")
        save_wav(audio, wav_path)

        config = {
            "input_audio": wav_path,
            "audio_effects": {
                "universal": {
                    "eq": {
                        "enabled": True,
                        "warmth_boost_db": 1.5,
                        "presence_boost_db": 2.0,
                    },
                    "reverb": {
                        "enabled": True,
                        "room_size": 0.3,
                        "wet_level": 0.15,
                        "dry_level": 0.85,
                    },
                },
                "reciter": "sheikh_ahmad",
                "reciters": {
                    "sheikh_ahmad": {
                        "eq": {"warmth_boost_db": 0.5, "presence_boost_db": 3.0},
                        "reverb": {"room_size": 0.4},
                    }
                },
            },
            "output": {"directory": str(tmp_path / "out")},
        }

        result_audio, result_path = apply_effects(config, [])
        assert os.path.exists(result_path)

    def test_pre_loaded_audio(self, tmp_path):
        """Passing pre-loaded AudioSegment skips disk read."""
        audio = build_audio(
            make_tone(2000, freq=440, volume_dbfs=-10),
            make_silence(1500),
            make_tone(2000, freq=440, volume_dbfs=-10),
        )
        # Write a WAV so config["input_audio"] is valid, but we pass audio directly
        wav_path = str(tmp_path / "input.wav")
        save_wav(audio, wav_path)

        output_dir = str(tmp_path / "output")
        config = {
            "input_audio": wav_path,
            "audio_effects": {
                "universal": {
                    "limiter": {"enabled": True, "threshold_db": -1.0},
                },
            },
            "output": {"directory": output_dir},
        }
        segments = [
            {"type": "audio", "start_ms": 0, "end_ms": 2000, "duration_ms": 2000},
            {"type": "silence", "start_ms": 2000, "end_ms": 3500, "duration_ms": 1500},
            {"type": "audio", "start_ms": 3500, "end_ms": 5500, "duration_ms": 2000},
        ]

        result_audio, result_path = apply_effects(config, segments, audio=audio)

        assert isinstance(result_audio, AudioSegment)
        assert len(result_audio) > 0
        assert os.path.exists(result_path)


# ─── Bass / Treble tone controls (low/high shelf) ─────────────────────


def test_bass_boost_increases_low_energy():
    """A positive bass gain should raise low-frequency energy."""
    low = make_numpy_tone(500, freq=100, volume=0.2)
    boosted = apply_bass(low, 44100, {"gain_db": 9.0, "cutoff_hz": 200})
    assert boosted.shape == low.shape
    assert boosted.dtype == np.float32
    assert np.max(np.abs(boosted)) > np.max(np.abs(low))


def test_bass_zero_gain_is_passthrough():
    x = make_numpy_tone(200, freq=300)
    assert np.allclose(apply_bass(x, 44100, {"gain_db": 0.0}), x)


def test_treble_cut_reduces_high_energy():
    """A negative treble gain should lower high-frequency energy."""
    high = make_numpy_tone(500, freq=8000, volume=0.2)
    cut = apply_treble(high, 44100, {"gain_db": -9.0, "cutoff_hz": 4000})
    assert cut.shape == high.shape
    assert cut.dtype == np.float32
    assert np.max(np.abs(cut)) < np.max(np.abs(high))


def test_treble_zero_gain_is_passthrough():
    x = make_numpy_tone(200, freq=3000)
    assert np.allclose(apply_treble(x, 44100, {"gain_db": 0.0}), x)


# ─── Peak normalization ───────────────────────────────────────────────


def test_peak_normalize_hits_target_db():
    x = make_numpy_tone(300, freq=440, volume=0.05)  # quiet
    out = peak_normalize(x, 44100, {"target_db": -1.0})
    peak_db = 20 * np.log10(np.max(np.abs(out)))
    assert abs(peak_db - (-1.0)) < 0.05


def test_peak_normalize_silence_is_safe():
    x = np.zeros(1000, dtype=np.float32)
    out = peak_normalize(x, 44100, {"target_db": -1.0})
    assert np.array_equal(out, x)  # no divide-by-zero blowup


# ─── Chain wiring ─────────────────────────────────────────────────────


def test_new_effects_registered_in_chain():
    keys = [k for k, _ in EFFECTS_CHAIN]
    assert "bass" in keys
    assert "treble" in keys
    # ordering: tone controls sit after highpass, before compressor
    assert keys.index("highpass_filter") < keys.index("bass") < keys.index("compressor")


def test_process_audio_applies_normalize_post_step():
    cfg = {"normalize": {"enabled": True, "target_db": -1.0}}
    audio = make_tone(500, freq=440, volume_dbfs=-20)  # quiet
    out = process_audio(audio, cfg)
    samples, sr = audio_to_numpy(out)
    peak_db = 20 * np.log10(np.max(np.abs(samples)))
    assert peak_db > -3.0  # was lifted toward the -1 dB target
