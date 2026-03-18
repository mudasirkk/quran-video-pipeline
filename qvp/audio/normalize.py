"""
Stage 1.5: Loudness Normalization

EBU R128 loudness normalization using pyloudnorm to ensure
consistent volume across recordings and reciters.
"""

import numpy as np


def normalize_loudness(
    samples: np.ndarray,
    sample_rate: int,
    target_lufs: float = -16.0,
) -> np.ndarray:
    """
    Normalize audio loudness to target LUFS (EBU R128).

    Args:
        samples: Float32 array — (num_samples,) for mono,
                 (num_channels, num_samples) for multi-channel.
        sample_rate: Sample rate in Hz.
        target_lufs: Target integrated loudness (default -16, YouTube standard).

    Returns:
        Loudness-normalized array in the same shape as input.
    """
    import pyloudnorm as pyln

    meter = pyln.Meter(sample_rate)

    # pyloudnorm expects (num_samples,) for mono or
    # (num_samples, num_channels) for multi-channel.
    # Our internal format is (num_channels, num_samples), so transpose.
    if samples.ndim > 1:
        measure_data = samples.T
    else:
        measure_data = samples

    # pyloudnorm requires at least 0.4 s of audio
    min_samples = int(sample_rate * 0.4)
    if measure_data.shape[0] < min_samples:
        return samples

    current_lufs = meter.integrated_loudness(measure_data)

    # Silent or near-silent audio — nothing to normalize
    if np.isinf(current_lufs):
        return samples

    normalized = pyln.normalize.loudness(measure_data, current_lufs, target_lufs)

    # Convert back to our (channels, samples) format if multi-channel
    if samples.ndim > 1:
        return normalized.T.astype(np.float32)
    return normalized.astype(np.float32)
