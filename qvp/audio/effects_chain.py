"""
Stage 1.5: Audio Effects Chain

Builds and applies the full effects chain using config from config.yaml.
Supports universal defaults with per-reciter overrides via deep-merge.

Called by pipeline.py as:
    from qvp.audio.effects_chain import apply_effects
    processed_audio_path = apply_effects(config, segments)
"""

import copy
import os

import numpy as np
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
from qvp.audio.normalize import normalize_loudness

# Ordered effects chain: (config_key, processor_function).
# Peak-normalize and loudness normalization are handled separately after
# this chain (they need the post-effects signal to measure against).
EFFECTS_CHAIN = [
    ("noise_reduction", reduce_noise),
    ("highpass_filter", apply_highpass),
    ("bass", apply_bass),
    ("treble", apply_treble),
    ("compressor", apply_compressor),
    ("eq", apply_eq),
    ("reverb", apply_reverb),
    ("limiter", apply_limiter),
]


def deep_merge(base: dict, override: dict) -> dict:
    """
    Deep-merge *override* into *base*. Returns a new dict.

    Nested dicts are merged recursively; all other values in
    *override* replace those in *base*.
    """
    result = copy.deepcopy(base)
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def resolve_effects_config(config: dict) -> dict:
    """
    Build the final effects config by merging universal defaults
    with per-reciter overrides (if a reciter is specified).

    Expected config layout::

        audio_effects:
          universal: { ... }
          reciter: "sheikh_ahmad"      # optional
          reciters:
            sheikh_ahmad: { ... }      # optional overrides
    """
    effects_cfg = config.get("audio_effects", {})
    universal = effects_cfg.get("universal", {})

    reciter_name = effects_cfg.get("reciter")
    if not reciter_name or reciter_name == "universal":
        return copy.deepcopy(universal)

    reciters = effects_cfg.get("reciters", {})
    reciter_overrides = reciters.get(reciter_name, {}) if reciters else {}

    if not reciter_overrides:
        return copy.deepcopy(universal)

    return deep_merge(universal, reciter_overrides)


# ── numpy ↔ pydub conversion ────────────────────────────────────


def audio_to_numpy(audio: AudioSegment) -> tuple[np.ndarray, int]:
    """
    Convert a pydub AudioSegment to a float32 numpy array.

    Returns ``(samples, sample_rate)`` where *samples* has shape
    ``(num_samples,)`` for mono or ``(num_channels, num_samples)``
    for multi-channel audio.
    """
    sample_rate = audio.frame_rate
    channels = audio.channels
    raw = np.array(audio.get_array_of_samples(), dtype=np.float32)

    max_val = float(2 ** (audio.sample_width * 8 - 1))
    raw /= max_val

    if channels > 1:
        # Interleaved → (channels, samples)
        raw = raw.reshape(-1, channels).T

    return raw, sample_rate


def numpy_to_audio(
    samples: np.ndarray,
    sample_rate: int,
    sample_width: int = 2,
    channels: int = 1,
) -> AudioSegment:
    """Convert a float32 numpy array back to a pydub AudioSegment."""
    clipped = np.clip(samples, -1.0, 1.0)

    if clipped.ndim > 1:
        # (channels, samples) → interleaved
        clipped = clipped.T.flatten()

    max_val = float(2 ** (sample_width * 8 - 1)) - 1
    if sample_width <= 2:
        raw = (clipped * max_val).astype(np.int16)
        sample_width = 2
    else:
        raw = (clipped * max_val).astype(np.int32)

    return AudioSegment(
        data=raw.tobytes(),
        sample_width=sample_width,
        frame_rate=sample_rate,
        channels=channels,
    )


# ── noise profile extraction ────────────────────────────────────


def extract_noise_profile(
    audio: AudioSegment,
    segments: list[dict],
    max_duration_ms: int = 5000,
) -> np.ndarray | None:
    """
    Extract a noise profile from the longest silence segment.

    This gives noisereduce a reference of the ambient noise
    (AC hum, fan, etc.) for much better spectral subtraction.

    Returns a float32 numpy array, or ``None`` when no silence
    segments are available.
    """
    silence_segs = [s for s in segments if s["type"] == "silence"]
    if not silence_segs:
        return None

    best = max(silence_segs, key=lambda s: s["duration_ms"])
    start = best["start_ms"]
    end = min(best["end_ms"], start + max_duration_ms)

    noise_clip = audio[start:end]
    noise_np, _ = audio_to_numpy(noise_clip)
    return noise_np


# ── core processing ─────────────────────────────────────────────


def _has_any_enabled(effects_config: dict) -> bool:
    """Return True if at least one effect is configured and enabled."""
    for key, _ in EFFECTS_CHAIN:
        cfg = effects_config.get(key)
        if cfg is not None and cfg.get("enabled", True):
            return True
    for post_key in ("normalize", "loudness"):
        cfg = effects_config.get(post_key)
        if cfg is not None and cfg.get("enabled", True):
            return True
    return False


def process_audio(
    audio: AudioSegment,
    effects_config: dict,
    noise_profile: np.ndarray | None = None,
) -> AudioSegment:
    """
    Apply the full effects chain to an AudioSegment.

    Args:
        audio: Input audio.
        effects_config: Resolved config (universal + reciter merged).
        noise_profile: Optional noise sample for noisereduce.

    Returns:
        Processed AudioSegment.
    """
    if len(audio) == 0:
        return audio

    if not _has_any_enabled(effects_config):
        return audio

    samples, sample_rate = audio_to_numpy(audio)
    original_channels = audio.channels
    original_sample_width = audio.sample_width

    for config_key, processor_fn in EFFECTS_CHAIN:
        effect_cfg = effects_config.get(config_key)
        if effect_cfg is None or not effect_cfg.get("enabled", True):
            continue

        if config_key == "noise_reduction":
            samples = reduce_noise(
                samples, sample_rate, effect_cfg, noise_profile=noise_profile,
            )
        else:
            samples = processor_fn(samples, sample_rate, effect_cfg)

        # Ensure consistent dtype after each step
        samples = np.asarray(samples, dtype=np.float32)

    # Peak normalization (Audacity-style "Normalize" to a target peak dBFS)
    normalize_cfg = effects_config.get("normalize")
    if normalize_cfg is not None and normalize_cfg.get("enabled", True):
        samples = peak_normalize(samples, sample_rate, normalize_cfg)
        samples = np.asarray(samples, dtype=np.float32)

    # Loudness normalization (separate from the pedalboard chain)
    loudness_cfg = effects_config.get("loudness")
    if loudness_cfg is not None and loudness_cfg.get("enabled", True):
        target_lufs = loudness_cfg.get("target_lufs", -16)
        samples = normalize_loudness(samples, sample_rate, target_lufs)
        samples = np.asarray(samples, dtype=np.float32)

    return numpy_to_audio(samples, sample_rate, original_sample_width, original_channels)


# ── pipeline entry point ────────────────────────────────────────


def apply_effects(
    config: dict,
    segments: list[dict],
    audio: AudioSegment | None = None,
) -> tuple[AudioSegment, str]:
    """
    Main entry point for Stage 1.5.  Called by ``pipeline.py``.

    Applies the configured effects chain and saves the processed
    audio to disk.

    Args:
        config: Full pipeline config dict.
        segments: Segment list from Stage 1 (used for noise profile).
        audio: Pre-loaded AudioSegment. When provided the audio is
            used directly, avoiding a redundant disk read. If *None*,
            the audio is loaded from ``config["input_audio"]``.

    Returns:
        ``(processed_audio, output_path)`` — the processed
        :class:`~pydub.AudioSegment` and the path where it was saved
        (or the original path when effects are disabled).
    """
    audio_path = config["input_audio"]

    if "audio_effects" not in config:
        print("  No audio effects configured -- skipping")
        if audio is None:
            audio = AudioSegment.from_file(audio_path)
        return audio, audio_path

    effects_config = resolve_effects_config(config)

    if not _has_any_enabled(effects_config):
        print("  All effects disabled -- skipping audio processing")
        if audio is None:
            audio = AudioSegment.from_file(audio_path)
        return audio, audio_path

    output_dir = config.get("output", {}).get("directory", "output/")
    os.makedirs(output_dir, exist_ok=True)

    if audio is None:
        print(f"  Loading audio: {audio_path}")
        audio = AudioSegment.from_file(audio_path)
    else:
        print(f"  Using pre-loaded audio (skipping disk read)")
    print(f"  Duration: {len(audio) / 1000:.1f}s")

    # Noise profile: prefer an editor-selected region; otherwise auto-extract
    # from the longest silence segment.
    noise_profile = None
    noise_region = config.get("audio_effects", {}).get("noise_region")
    if noise_region and noise_region.get("end_ms", 0) > noise_region.get("start_ms", 0):
        ns = max(0, int(noise_region["start_ms"]))
        ne = min(len(audio), int(noise_region["end_ms"]))
        if ne > ns:
            noise_profile, _ = audio_to_numpy(audio[ns:ne])
            print("  Using editor-selected noise region")
    if noise_profile is None:
        noise_profile = extract_noise_profile(audio, segments)
        if noise_profile is not None:
            print("  Extracted noise profile from silence segment")

    # Log active effects
    active = []
    for key, _ in EFFECTS_CHAIN:
        cfg = effects_config.get(key)
        if cfg is not None and cfg.get("enabled", True):
            active.append(key)
    for post_key in ("normalize", "loudness"):
        cfg = effects_config.get(post_key)
        if cfg is not None and cfg.get("enabled", True):
            active.append(post_key)
    print(f"  Effects chain: {' -> '.join(active)}")

    reciter = config.get("audio_effects", {}).get("reciter")
    if reciter and reciter != "universal":
        print(f"  Using reciter profile: {reciter}")
    else:
        print("  Using universal defaults")

    processed = process_audio(audio, effects_config, noise_profile)

    output_path = os.path.join(output_dir, "processed_audio.wav")
    processed.export(output_path, format="wav")
    print(f"  Saved: {output_path}")

    return processed, output_path
