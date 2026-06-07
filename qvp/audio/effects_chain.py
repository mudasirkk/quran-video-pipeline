"""The audio cleanup chain: config resolution, processing, and file I/O.

``clean_file(src, dst, cfg)`` is the entry point the overlay pipeline calls:
it loads the source recording, runs the configured effects chain, and writes a
cleaned WAV. ``process_audio`` works on a pydub ``AudioSegment`` so the editor
can preview a short window through the exact same code path.
"""

from __future__ import annotations

import copy
import os

import numpy as np

from qvp.audio.effects import (
    apply_bass,
    apply_compressor,
    apply_eq,
    apply_highpass,
    apply_limiter,
    apply_reverb,
    apply_treble,
    normalize_loudness,
    peak_normalize,
    reduce_noise,
)

# Ordered chain: (config_key, processor). Peak-normalize and LUFS loudness are
# applied after this chain (they measure the post-effects signal).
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


def default_effects() -> dict:
    """The default effect parameters (everything a recitation usually wants)."""
    return {
        "noise_reduction": {"enabled": True, "stationary": True, "prop_decrease": 0.8},
        "highpass_filter": {"enabled": True, "cutoff_hz": 80},
        "bass": {"enabled": False, "cutoff_hz": 200, "gain_db": 0.0, "q": 0.707},
        "treble": {"enabled": False, "cutoff_hz": 4000, "gain_db": 0.0, "q": 0.707},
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
        "limiter": {"enabled": True, "threshold_db": -1.0},
        "normalize": {"enabled": False, "target_db": -1.0},
        "loudness": {"enabled": True, "target_lufs": -16},
    }


def resolve_effects(cfg: dict | None) -> dict:
    """Merge a partial effects dict over the defaults so every key is present."""
    base = default_effects()
    if not cfg:
        return base
    for key, val in cfg.items():
        if key in base and isinstance(base[key], dict) and isinstance(val, dict):
            base[key] = {**base[key], **val}
        else:
            base[key] = copy.deepcopy(val)
    return base


# ── numpy <-> pydub conversion ───────────────────────────────────────────


def audio_to_numpy(audio) -> tuple[np.ndarray, int]:
    """Convert a pydub AudioSegment to a float32 array in [-1, 1]."""
    raw = np.array(audio.get_array_of_samples(), dtype=np.float32)
    raw /= float(2 ** (audio.sample_width * 8 - 1))
    if audio.channels > 1:
        raw = raw.reshape(-1, audio.channels).T
    return raw, audio.frame_rate


def numpy_to_audio(samples: np.ndarray, sample_rate: int, channels: int = 1):
    """Convert a float32 array back to a 16-bit pydub AudioSegment."""
    from pydub import AudioSegment

    clipped = np.clip(samples, -1.0, 1.0)
    if clipped.ndim > 1:
        clipped = clipped.T.flatten()
    raw = (clipped * (2**15 - 1)).astype(np.int16)
    return AudioSegment(
        data=raw.tobytes(), sample_width=2, frame_rate=sample_rate, channels=channels
    )


def _any_enabled(cfg: dict) -> bool:
    for key, _ in EFFECTS_CHAIN:
        if (cfg.get(key) or {}).get("enabled", False):
            return True
    return any(
        (cfg.get(k) or {}).get("enabled", False) for k in ("normalize", "loudness")
    )


def process_audio(audio, effects: dict, noise_profile: np.ndarray | None = None):
    """Apply the resolved effects chain to a pydub AudioSegment."""
    if len(audio) == 0 or not _any_enabled(effects):
        return audio

    samples, sr = audio_to_numpy(audio)
    channels = audio.channels

    for key, processor in EFFECTS_CHAIN:
        ecfg = effects.get(key)
        if not ecfg or not ecfg.get("enabled", False):
            continue
        if key == "noise_reduction":
            samples = reduce_noise(samples, sr, ecfg, noise_profile=noise_profile)
        else:
            samples = processor(samples, sr, ecfg)
        samples = np.asarray(samples, dtype=np.float32)

    norm = effects.get("normalize")
    if norm and norm.get("enabled", False):
        samples = peak_normalize(samples, sr, norm).astype(np.float32)

    loud = effects.get("loudness")
    if loud and loud.get("enabled", False):
        samples = normalize_loudness(samples, sr, loud.get("target_lufs", -16))
        samples = np.asarray(samples, dtype=np.float32)

    return numpy_to_audio(samples, sr, channels)


def load_audio(path: str):
    """Load *path* into a pydub AudioSegment, hinting the format from the suffix.

    Passing an explicit ``format`` lets pydub use its built-in WAV reader (no
    ffmpeg needed for ``.wav``); other formats still go through ffmpeg, which
    the pipeline provides via ffmpeg-downloader.
    """
    from pydub import AudioSegment

    ext = os.path.splitext(path)[1].lower().lstrip(".")
    fmt = {"m4a": "mp4"}.get(ext, ext) or None
    return AudioSegment.from_file(path, format=fmt)


def _noise_profile(audio, noise_region: dict | None) -> np.ndarray | None:
    """Slice the editor-selected noise region (ms) into a numpy profile."""
    if not noise_region:
        return None
    start = max(0, int(noise_region.get("start_ms", 0)))
    end = min(len(audio), int(noise_region.get("end_ms", 0)))
    if end <= start:
        return None
    profile, _ = audio_to_numpy(audio[start:end])
    return profile


def clean_file(
    src: str,
    dst: str,
    cfg: dict | None = None,
    *,
    noise_region: dict | None = None,
) -> str:
    """Load *src*, apply the resolved effects, write a cleaned WAV to *dst*.

    Returns *dst*. If no effect is enabled the source is still re-encoded to
    *dst* so downstream stages have one consistent input path.
    """
    effects = resolve_effects(cfg)
    audio = load_audio(src)
    processed = process_audio(audio, effects, _noise_profile(audio, noise_region))
    os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
    processed.export(dst, format="wav")
    return dst
