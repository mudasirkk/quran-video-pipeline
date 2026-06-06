"""
Stage 1.5: Audio Effects — Individual Effect Processors

Each function takes a numpy float32 array, sample rate, and
effect-specific config dict. Returns the processed array.

Shape convention (consistent with pedalboard & noisereduce):
  - Mono:  (num_samples,)
  - Multi: (num_channels, num_samples)
"""

import numpy as np


def reduce_noise(
    samples: np.ndarray,
    sample_rate: int,
    cfg: dict,
    noise_profile: np.ndarray | None = None,
) -> np.ndarray:
    """Spectral gating noise reduction via noisereduce."""
    import noisereduce as nr

    kwargs: dict = {
        "y": samples,
        "sr": sample_rate,
        "stationary": cfg.get("stationary", True),
        "prop_decrease": cfg.get("prop_decrease", 0.8),
    }
    if noise_profile is not None:
        kwargs["y_noise"] = noise_profile
    return nr.reduce_noise(**kwargs)


def apply_highpass(samples: np.ndarray, sample_rate: int, cfg: dict) -> np.ndarray:
    """Remove low-frequency rumble with a high-pass filter."""
    from pedalboard import HighpassFilter, Pedalboard

    board = Pedalboard([HighpassFilter(cutoff_frequency_hz=cfg.get("cutoff_hz", 80))])
    return board(samples, sample_rate)


def apply_compressor(samples: np.ndarray, sample_rate: int, cfg: dict) -> np.ndarray:
    """Dynamic range compression."""
    from pedalboard import Compressor, Pedalboard

    board = Pedalboard([
        Compressor(
            threshold_db=cfg.get("threshold_db", -20),
            ratio=cfg.get("ratio", 3.0),
            attack_ms=cfg.get("attack_ms", 10),
            release_ms=cfg.get("release_ms", 100),
        )
    ])
    return board(samples, sample_rate)


def apply_eq(samples: np.ndarray, sample_rate: int, cfg: dict) -> np.ndarray:
    """Parametric EQ: presence boost + warmth boost via peak filters."""
    from pedalboard import Pedalboard, PeakFilter

    filters = []

    presence_db = cfg.get("presence_boost_db", 2.0)
    if presence_db != 0:
        filters.append(PeakFilter(
            cutoff_frequency_hz=cfg.get("presence_boost_hz", 3000),
            gain_db=presence_db,
            q=1.0,
        ))

    warmth_db = cfg.get("warmth_boost_db", 1.5)
    if warmth_db != 0:
        filters.append(PeakFilter(
            cutoff_frequency_hz=cfg.get("warmth_boost_hz", 250),
            gain_db=warmth_db,
            q=1.0,
        ))

    if not filters:
        return samples

    board = Pedalboard(filters)
    return board(samples, sample_rate)


def apply_bass(samples: np.ndarray, sample_rate: int, cfg: dict) -> np.ndarray:
    """Bass tone control — low-shelf filter (boost/cut lows)."""
    from pedalboard import LowShelfFilter, Pedalboard

    gain_db = cfg.get("gain_db", 0.0)
    if gain_db == 0:
        return samples

    board = Pedalboard([
        LowShelfFilter(
            cutoff_frequency_hz=cfg.get("cutoff_hz", 200),
            gain_db=gain_db,
            q=cfg.get("q", 0.707),
        )
    ])
    return board(samples, sample_rate)


def apply_treble(samples: np.ndarray, sample_rate: int, cfg: dict) -> np.ndarray:
    """Treble tone control — high-shelf filter (boost/cut highs)."""
    from pedalboard import HighShelfFilter, Pedalboard

    gain_db = cfg.get("gain_db", 0.0)
    if gain_db == 0:
        return samples

    board = Pedalboard([
        HighShelfFilter(
            cutoff_frequency_hz=cfg.get("cutoff_hz", 4000),
            gain_db=gain_db,
            q=cfg.get("q", 0.707),
        )
    ])
    return board(samples, sample_rate)


def apply_reverb(samples: np.ndarray, sample_rate: int, cfg: dict) -> np.ndarray:
    """Add subtle reverb."""
    from pedalboard import Pedalboard, Reverb

    board = Pedalboard([
        Reverb(
            room_size=cfg.get("room_size", 0.3),
            wet_level=cfg.get("wet_level", 0.15),
            dry_level=cfg.get("dry_level", 0.85),
        )
    ])
    return board(samples, sample_rate)


def apply_limiter(samples: np.ndarray, sample_rate: int, cfg: dict) -> np.ndarray:
    """Brick-wall limiter to prevent clipping."""
    from pedalboard import Limiter, Pedalboard

    board = Pedalboard([
        Limiter(threshold_db=cfg.get("threshold_db", -1.0))
    ])
    return board(samples, sample_rate)


def peak_normalize(samples: np.ndarray, sample_rate: int, cfg: dict) -> np.ndarray:
    """Peak normalization — scale so the loudest sample hits ``target_db`` dBFS.

    Distinct from LUFS loudness normalization: this is a simple linear gain
    to a target peak (Audacity's "Normalize"), useful as a final headroom
    stage. ``sample_rate`` is accepted for a uniform processor signature.
    """
    target_db = cfg.get("target_db", -1.0)
    peak = float(np.max(np.abs(samples))) if samples.size else 0.0
    if peak <= 0:
        return samples

    target_amp = 10.0 ** (target_db / 20.0)
    gain = target_amp / peak
    return (samples * gain).astype(np.float32)
