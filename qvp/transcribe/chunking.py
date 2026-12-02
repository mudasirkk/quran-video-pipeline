"""
Pause-based audio chunking for Whisper.

The Tarteel Whisper fine-tune was trained on short (single-ayah) clips.
Decoding a 90-minute recording as one long-form stream makes it drift:
it skips 10-20 s stretches of recitation and glues the skipped time onto
a single "word".  Cutting the audio at the reciter's natural pauses into
clips of at most ~20 s, and decoding each clip independently, matches the
training distribution and removes those failures.  Silent stretches are
never sent to the model at all, which also suppresses hallucinated text
during sujood / breaks.
"""

from __future__ import annotations

import math

import numpy as np

SAMPLE_RATE = 16000
FRAME_S = 0.02  # 20 ms analysis frames
MIN_PAUSE_S = 0.25  # quiet run that counts as a pause
MAX_CHUNK_S = 20.0  # target max clip length
HARD_MAX_CHUNK_S = 28.0  # never exceed (Whisper window is 30 s)
MAX_BRIDGE_GAP_S = 1.5  # don't pack across pauses longer than this
MIN_SPEECH_S = 0.3  # ignore blips shorter than this
PAD_S = 0.15


def frame_db(audio: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    hop = int(sr * FRAME_S)
    n = len(audio) // hop
    if n == 0:
        return np.zeros(0, dtype=np.float32)
    fr = audio[: n * hop].astype(np.float64).reshape(n, hop)
    rms = np.sqrt((fr**2).mean(axis=1))
    return (20 * np.log10(rms + 1e-10)).astype(np.float32)


def quiet_threshold(db: np.ndarray) -> float:
    """Adaptive silence threshold: 20 dB below typical speech level."""
    audible = db[db > -80]
    if audible.size == 0:
        return -60.0
    speech_level = float(np.percentile(audible, 70))
    return speech_level - 20.0


ASR_SPEECH_DB = -20.0  # speech level (dBFS) to bring the audio to for Whisper
ASR_MAX_GAIN_DB = 40.0


def level_for_asr(audio: np.ndarray, sr: int = SAMPLE_RATE) -> tuple[np.ndarray, float]:
    """Amplify quiet recordings to a normal speech level before Whisper.

    Whisper's log-mel features depend on absolute level: a phone recording
    of salah at around -60 dBFS sits near the feature floor and the model
    drops words (on the Region-2 test recording it missed whole ayahs that
    it found once the audio was cleaned and normalized).  Only ever
    amplifies; returns ``(audio, gain_db)``.
    """
    db = frame_db(audio, sr)
    audible = db[db > -90]
    if audible.size == 0:
        return audio, 0.0
    speech = float(np.percentile(audible, 90))
    gain_db = min(ASR_MAX_GAIN_DB, ASR_SPEECH_DB - speech)
    if gain_db <= 1.0:
        return audio, 0.0
    out = audio.astype(np.float32) * np.float32(10 ** (gain_db / 20))
    np.clip(out, -1.0, 1.0, out=out)
    return out, gain_db


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    padded = np.concatenate([[False], mask, [False]]).astype(np.int8)
    d = np.diff(padded)
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1), strict=True))


def speech_segments(
    audio: np.ndarray, sr: int = SAMPLE_RATE, thr: float | None = None
) -> list[tuple[float, float]]:
    """Voiced stretches separated by pauses >= MIN_PAUSE_S (seconds).

    *thr* overrides the adaptive silence threshold (dBFS), e.g. to judge a
    quiet excerpt against the level of the surrounding recitation.
    """
    db = frame_db(audio, sr)
    if db.size == 0:
        return []
    if thr is None:
        thr = quiet_threshold(db)
    loud = db >= thr
    min_pause = int(MIN_PAUSE_S / FRAME_S)
    # Fill short quiet gaps inside speech
    for s, e in _runs(~loud):
        if e - s < min_pause and s > 0 and e < len(loud):
            loud[s:e] = True
    segs = []
    for s, e in _runs(loud):
        if (e - s) * FRAME_S >= MIN_SPEECH_S:
            segs.append((s * FRAME_S, e * FRAME_S))
    return segs


def _split_long(seg: tuple[float, float], db: np.ndarray) -> list[tuple[float, float]]:
    """Split an over-long voiced stretch at its quietest points."""
    s, e = seg
    out = []
    while e - s > HARD_MAX_CHUNK_S:
        lo = int((s + MAX_CHUNK_S * 0.6) / FRAME_S)
        hi = int((s + MAX_CHUNK_S) / FRAME_S)
        window = db[lo:hi]
        if window.size == 0:
            break
        # quietest 200 ms window
        k = 10
        smooth = np.convolve(window, np.ones(k) / k, mode="same")
        cut = (lo + int(np.argmin(smooth))) * FRAME_S
        out.append((s, cut))
        s = cut
    out.append((s, e))
    return out


def plan_chunks(audio: np.ndarray, sr: int = SAMPLE_RATE) -> list[dict]:
    """Return Whisper clip timestamps ``[{"start": s, "end": e}, ...]`` (seconds)."""
    db = frame_db(audio, sr)
    segs = []
    for seg in speech_segments(audio, sr):
        segs.extend(_split_long(seg, db))
    total = len(audio) / sr

    chunks: list[list[float]] = []
    for s, e in segs:
        if chunks:
            cs, ce = chunks[-1]
            if s - ce <= MAX_BRIDGE_GAP_S and e - cs <= MAX_CHUNK_S:
                chunks[-1][1] = e
                continue
        chunks.append([s, e])

    # Pad each clip, but never into its neighbour: overlapping clips make the
    # clips longer than the audio, which faster-whisper rejects (a negative
    # "removed by VAD" time) on recordings with almost no pauses.
    out = []
    for i, (s, e) in enumerate(chunks):
        lo = chunks[i - 1][1] if i else 0.0
        hi = chunks[i + 1][0] if i + 1 < len(chunks) else total
        out.append(
            {
                "start": math.ceil(max(0.0, s - min(PAD_S, (s - lo) / 2)) * 1000)
                / 1000,
                "end": math.floor(min(total, e + min(PAD_S, (hi - e) / 2)) * 1000)
                / 1000,
            }
        )
    return out
