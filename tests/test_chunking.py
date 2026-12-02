"""Pause-based chunking of long recordings for Whisper."""

import numpy as np

from qvp.transcribe.chunking import (
    HARD_MAX_CHUNK_S,
    MAX_CHUNK_S,
    SAMPLE_RATE,
    plan_chunks,
    speech_segments,
)


def _tone(seconds, amp=0.3):
    t = np.arange(int(seconds * SAMPLE_RATE)) / SAMPLE_RATE
    return (amp * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


def _silence(seconds):
    return np.zeros(int(seconds * SAMPLE_RATE), dtype=np.float32) + 1e-5


def test_speech_segments_split_at_pauses():
    audio = np.concatenate([_tone(2), _silence(1), _tone(3)])
    segs = speech_segments(audio)
    assert len(segs) == 2
    assert abs(segs[0][1] - 2.0) < 0.1 and abs(segs[1][0] - 3.0) < 0.1


def test_short_breath_does_not_split():
    audio = np.concatenate([_tone(2), _silence(0.1), _tone(2)])
    assert len(speech_segments(audio)) == 1


def test_silence_is_never_sent_to_whisper():
    audio = np.concatenate([_tone(3), _silence(60), _tone(3)])
    clips = plan_chunks(audio)
    covered = sum(c["end"] - c["start"] for c in clips)
    assert covered < 8  # the 60 s of silence is skipped


def test_chunks_respect_max_length():
    # 10 phrases of 4 s separated by short pauses -> packed into <= 20 s clips
    audio = np.concatenate([np.concatenate([_tone(4), _silence(0.5)])] * 10)
    clips = plan_chunks(audio)
    assert len(clips) >= 2
    assert all(c["end"] - c["start"] <= MAX_CHUNK_S + 1 for c in clips)
    # an unbroken 70 s stretch is force-split below Whisper's 30 s window
    long_clips = plan_chunks(_tone(70))
    assert all(c["end"] - c["start"] <= HARD_MAX_CHUNK_S + 1 for c in long_clips)


def test_level_for_asr_lifts_quiet_audio_only():
    from qvp.transcribe.chunking import ASR_SPEECH_DB, frame_db, level_for_asr

    sr = 16000
    t = np.arange(sr * 4) / sr
    tone = np.sin(2 * np.pi * 300 * t).astype(np.float32)
    quiet = tone * 10 ** (-55 / 20)  # RMS about -58 dBFS
    out, gain = level_for_asr(quiet, sr)
    assert 35 < gain < 40
    level = float(np.percentile(frame_db(out, sr), 90))
    assert abs(level - ASR_SPEECH_DB) < 1.0
    loud = tone * 0.5
    same, gain = level_for_asr(loud, sr)
    assert gain == 0.0 and same is loud  # never attenuates


def test_padded_chunks_never_overlap_or_outgrow_the_audio():
    # Non-stop recitation: long speech is cut with no pause between clips, so
    # padding must not reach into the neighbour (faster-whisper rejects clips
    # that add up to more than the audio).
    audio = _tone(3 * MAX_CHUNK_S + 1)
    chunks = plan_chunks(audio)
    assert len(chunks) > 1
    for a, b in zip(chunks, chunks[1:], strict=False):
        assert b["start"] >= a["end"]
    assert sum(c["end"] - c["start"] for c in chunks) <= len(audio) / SAMPLE_RATE
