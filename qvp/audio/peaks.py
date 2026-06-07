"""Waveform peak precomputation for the audio editor.

The editor draws an overview of long recordings without shipping raw PCM to the
browser: we precompute a small array of per-pixel peaks server-side and hand it
to wavesurfer.js, which then fetches audio only for playback (range requests).

Backends, in order of preference:
  1. BBC ``audiowaveform`` binary (streams, fast, low memory). Located via PATH
     or the ``QVP_AUDIOWAVEFORM`` env var. https://github.com/bbc/audiowaveform
  2. numpy fallback (no extra binary): chunked read via soundfile when possible,
     else a full load via pydub (handles m4a/mp3 through ffmpeg).
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np


def _audiowaveform_bin() -> str | None:
    env = os.environ.get("QVP_AUDIOWAVEFORM")
    if env and Path(env).is_file():
        return env
    return shutil.which("audiowaveform")


def _peaks_via_audiowaveform(
    bin_path: str, audio_path: str, pixels_per_second: int
) -> dict | None:
    try:
        proc = subprocess.run(
            [
                bin_path,
                "-i",
                audio_path,
                "--output-format",
                "json",
                "-b",
                "8",
                "--pixels-per-second",
                str(pixels_per_second),
            ],
            capture_output=True,
            timeout=120,
            check=False,
        )
    except (subprocess.SubprocessError, OSError):
        return None
    if proc.returncode != 0 or not proc.stdout:
        return None
    try:
        raw = json.loads(proc.stdout.decode("utf-8", "replace"))
    except (json.JSONDecodeError, ValueError):
        return None

    data = raw.get("data") or []
    bits = raw.get("bits", 8)
    channels = raw.get("channels", 1)
    full_scale = float(2 ** (bits - 1))
    stride = 2 * channels

    peaks: list[float] = []
    for i in range(0, len(data) - stride + 1, stride):
        amp = 0.0
        for c in range(channels):
            amp = max(amp, abs(data[i + 2 * c]), abs(data[i + 2 * c + 1]))
        peaks.append(min(1.0, amp / full_scale))

    sample_rate = raw.get("sample_rate", 44100)
    spp = raw.get("samples_per_pixel") or max(1, sample_rate // pixels_per_second)
    duration = (len(peaks) * spp) / float(sample_rate) if sample_rate else 0.0
    return {
        "duration": duration,
        "sample_rate": sample_rate,
        "channels": channels,
        "pixels_per_second": pixels_per_second,
        "length": len(peaks),
        "peaks": peaks,
        "source": "audiowaveform",
    }


def _bucketed_absmax(samples: np.ndarray, n_buckets: int) -> list[float]:
    """Reduce a 1-D float array to ``n_buckets`` abs-max peaks in [0, 1]."""
    n = samples.shape[0]
    if n == 0 or n_buckets <= 0:
        return []
    bounds = np.linspace(0, n, n_buckets + 1, dtype=np.int64)
    peaks: list[float] = []
    for i in range(n_buckets):
        a, b = bounds[i], bounds[i + 1]
        peaks.append(float(min(1.0, np.max(np.abs(samples[a:b])))) if b > a else 0.0)
    return peaks


def _peaks_via_soundfile(audio_path: str, pixels_per_second: int) -> dict | None:
    try:
        import soundfile as sf
    except ImportError:
        return None
    try:
        info = sf.info(audio_path)
    except (RuntimeError, OSError):
        return None

    sr, frames = info.samplerate, info.frames
    n_buckets = max(1, round((frames / sr) * pixels_per_second))
    peaks = np.zeros(n_buckets, dtype=np.float32)
    pos = 0
    for chunk in sf.blocks(audio_path, blocksize=1 << 20, dtype="float32"):
        chunk = np.max(np.abs(chunk), axis=1) if chunk.ndim > 1 else np.abs(chunk)
        idx = (np.arange(pos, pos + chunk.shape[0]) / max(1, frames)) * n_buckets
        idx = np.clip(idx.astype(np.int64), 0, n_buckets - 1)
        np.maximum.at(peaks, idx, chunk)
        pos += chunk.shape[0]
    return {
        "duration": frames / float(sr) if sr else 0.0,
        "sample_rate": sr,
        "channels": info.channels,
        "pixels_per_second": pixels_per_second,
        "length": n_buckets,
        "peaks": np.minimum(1.0, peaks).tolist(),
        "source": "numpy-soundfile",
    }


def _peaks_via_pydub(audio_path: str, pixels_per_second: int) -> dict:
    from pydub import AudioSegment

    audio = AudioSegment.from_file(audio_path)
    raw = np.array(audio.get_array_of_samples(), dtype=np.float32)
    raw /= float(2 ** (audio.sample_width * 8 - 1))
    if audio.channels > 1:
        raw = np.max(np.abs(raw.reshape(-1, audio.channels)), axis=1)
    duration = len(audio) / 1000.0
    n_buckets = max(1, round(duration * pixels_per_second))
    return {
        "duration": duration,
        "sample_rate": audio.frame_rate,
        "channels": audio.channels,
        "pixels_per_second": pixels_per_second,
        "length": n_buckets,
        "peaks": _bucketed_absmax(raw, n_buckets),
        "source": "numpy-pydub",
    }


def compute_peaks(audio_path: str, pixels_per_second: int = 20) -> dict:
    """Compute a normalized waveform-peak overview for *audio_path*.

    Returns a dict with ``peaks`` (abs-max per pixel in [0, 1]), ``duration``
    (seconds), ``sample_rate``, ``channels``, ``length``, and ``source``.
    """
    if not Path(audio_path).is_file():
        raise FileNotFoundError(audio_path)

    bin_path = _audiowaveform_bin()
    if bin_path:
        result = _peaks_via_audiowaveform(bin_path, audio_path, pixels_per_second)
        if result and result["peaks"]:
            return result

    return _peaks_via_soundfile(audio_path, pixels_per_second) or _peaks_via_pydub(
        audio_path, pixels_per_second
    )
