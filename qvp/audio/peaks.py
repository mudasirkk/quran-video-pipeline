"""
Waveform peak precomputation for the interactive audio editor.

The editor draws a waveform overview of long recordings (30-90+ min). We never
ship the raw PCM to the browser just to draw it — instead we precompute a small
array of per-pixel peaks server-side and hand it to wavesurfer.js, which then
fetches audio only for playback (via range requests).

Two backends:
  1. BBC ``audiowaveform`` binary (preferred — streams, fast, low memory).
     Install: https://github.com/bbc/audiowaveform  Found via PATH or the
     ``QVP_AUDIOWAVEFORM`` env var.
  2. numpy fallback (no extra binary): chunked read via soundfile when possible,
     else a full load via pydub (handles m4a/mp3 through ffmpeg).

Both produce a normalized abs-max peak per pixel in ``[0, 1]`` plus duration,
which is all wavesurfer needs for the overview.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np


def _audiowaveform_bin() -> str | None:
    """Locate the BBC audiowaveform binary, if available."""
    env = os.environ.get("QVP_AUDIOWAVEFORM")
    if env and Path(env).is_file():
        return env
    return shutil.which("audiowaveform")


def _peaks_via_audiowaveform(
    bin_path: str, audio_path: str, pixels_per_second: int
) -> dict | None:
    """Run audiowaveform and convert its min/max output to normalized peaks."""
    try:
        proc = subprocess.run(
            [
                bin_path,
                "-i", audio_path,
                "--output-format", "json",
                "-b", "8",
                "--pixels-per-second", str(pixels_per_second),
            ],
            capture_output=True,
            timeout=120,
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

    # audiowaveform interleaves [min, max] per pixel per channel. Reduce to a
    # single mono abs-max per pixel.
    stride = 2 * channels
    peaks: list[float] = []
    for i in range(0, len(data) - stride + 1, stride):
        amp = 0.0
        for c in range(channels):
            lo = abs(data[i + 2 * c])
            hi = abs(data[i + 2 * c + 1])
            amp = max(amp, lo, hi)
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
        if b <= a:
            peaks.append(0.0)
            continue
        peaks.append(float(min(1.0, np.max(np.abs(samples[a:b])))))
    return peaks


def _peaks_via_numpy(audio_path: str, pixels_per_second: int) -> dict:
    """Fallback peak computation using soundfile (chunked) or pydub (full load)."""
    sample_rate = 44100
    n_frames = 0
    source = "numpy-pydub"

    # Prefer soundfile: streams in blocks, no ffmpeg, low memory.
    try:
        import soundfile as sf

        info = sf.info(audio_path)
        sample_rate = info.samplerate
        n_frames = info.frames
        n_buckets = max(1, int(round((n_frames / sample_rate) * pixels_per_second)))
        # Running abs-max per bucket without loading the whole file.
        peaks = np.zeros(n_buckets, dtype=np.float32)
        block = 1 << 20  # ~1M frames per read
        pos = 0
        for chunk in sf.blocks(audio_path, blocksize=block, dtype="float32"):
            if chunk.ndim > 1:
                chunk = np.max(np.abs(chunk), axis=1)
            else:
                chunk = np.abs(chunk)
            # Map this chunk's frames onto bucket indices.
            idx = ((np.arange(pos, pos + chunk.shape[0]) / max(1, n_frames)) * n_buckets)
            idx = np.clip(idx.astype(np.int64), 0, n_buckets - 1)
            np.maximum.at(peaks, idx, chunk)
            pos += chunk.shape[0]
        source = "numpy-soundfile"
        peaks_list = np.minimum(1.0, peaks).tolist()
        duration = n_frames / float(sample_rate) if sample_rate else 0.0
        return {
            "duration": duration,
            "sample_rate": sample_rate,
            "channels": info.channels,
            "pixels_per_second": pixels_per_second,
            "length": len(peaks_list),
            "peaks": peaks_list,
            "source": source,
        }
    except Exception:
        pass

    # Last resort: pydub (handles m4a/mp3 via ffmpeg), full load.
    from pydub import AudioSegment

    audio = AudioSegment.from_file(audio_path)
    sample_rate = audio.frame_rate
    raw = np.array(audio.get_array_of_samples(), dtype=np.float32)
    max_val = float(2 ** (audio.sample_width * 8 - 1))
    raw /= max_val
    if audio.channels > 1:
        raw = raw.reshape(-1, audio.channels)
        raw = np.max(np.abs(raw), axis=1)
    duration = len(audio) / 1000.0
    n_buckets = max(1, int(round(duration * pixels_per_second)))
    peaks_list = _bucketed_absmax(raw, n_buckets)
    return {
        "duration": duration,
        "sample_rate": sample_rate,
        "channels": audio.channels,
        "pixels_per_second": pixels_per_second,
        "length": len(peaks_list),
        "peaks": peaks_list,
        "source": source,
    }


def compute_peaks(audio_path: str, pixels_per_second: int = 20) -> dict:
    """Compute a normalized waveform-peak overview for *audio_path*.

    Returns a dict with ``peaks`` (abs-max per pixel in [0, 1]), ``duration``
    (seconds), ``sample_rate``, ``channels``, ``length``, and ``source``.
    Tries the BBC audiowaveform binary first, then falls back to numpy.
    """
    if not Path(audio_path).is_file():
        raise FileNotFoundError(audio_path)

    bin_path = _audiowaveform_bin()
    if bin_path:
        result = _peaks_via_audiowaveform(bin_path, audio_path, pixels_per_second)
        if result and result["peaks"]:
            return result

    return _peaks_via_numpy(audio_path, pixels_per_second)
