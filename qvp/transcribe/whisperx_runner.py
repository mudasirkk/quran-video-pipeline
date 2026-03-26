"""
Stage 2 (WhisperX backend): Full-Audio Transcription & Classification

Alternative to ``whisper_runner.py`` that uses WhisperX for:

1. **Full-audio transcription** in one pass (no per-segment splitting).
2. **wav2vec2 forced alignment** for accurate word-level timestamps.

Activate via config::

    whisper:
      backend: "whisperx"

Falls back to faster-whisper automatically when whisperx is not installed.
"""

import json
import os

from pydub import AudioSegment

from qvp.transcribe.whisper_runner import (
    ClassifiedSegment,
    WordTiming,
    classify_segment,
)


# ─── Availability check ──────────────────────────────────────────


def is_available() -> bool:
    """Return *True* if the ``whisperx`` package is importable."""
    try:
        import whisperx  # noqa: F401

        return True
    except ImportError:
        return False


# ─── Internal helpers ─────────────────────────────────────────────


def _resolve_device(config: dict) -> str:
    """Auto-detect CUDA/CPU when the config says ``"auto"``."""
    whisper_cfg = config.get("whisper", {})
    device = whisper_cfg.get("device", "auto")
    if device == "auto":
        import torch

        device = "cuda" if torch.cuda.is_available() else "cpu"
    return device


def _free_gpu(device: str) -> None:
    """Release cached GPU memory if running on CUDA."""
    import gc

    gc.collect()
    if device == "cuda":
        import torch

        torch.cuda.empty_cache()


def _segments_to_classified(
    wx_segments: list[dict],
    total_duration_ms: int,
) -> list[ClassifiedSegment]:
    """Convert WhisperX aligned segments to :class:`ClassifiedSegment` objects.

    Silence segments are interleaved for every gap > 100 ms between
    speech segments so that downstream stages see the same format as
    the faster-whisper path.
    """
    classified: list[ClassifiedSegment] = []
    seg_id = 0
    cursor_ms = 0

    for wx_seg in wx_segments:
        start_ms = int(wx_seg["start"] * 1000)
        end_ms = int(wx_seg["end"] * 1000)
        text = wx_seg.get("text", "").strip()

        # ── silence gap before this segment ───────────────
        if start_ms > cursor_ms + 100:
            gap = {
                "id": seg_id,
                "start_ms": cursor_ms,
                "end_ms": start_ms,
                "type": "silence",
                "duration_ms": start_ms - cursor_ms,
            }
            cs = classify_segment(gap, "", [])
            cs.id = seg_id
            classified.append(cs)
            seg_id += 1

        # ── convert WhisperX words → WordTiming ──────────
        words: list[WordTiming] = []
        for w in wx_seg.get("words", []):
            w_start = w.get("start")
            w_end = w.get("end")
            if w_start is None or w_end is None:
                continue  # skip words whose timestamps were not resolved
            words.append(
                WordTiming(
                    word=w.get("word", "").strip(),
                    start=float(w_start),
                    end=float(w_end),
                    probability=float(w.get("score", 0.0)),
                )
            )

        # ── classify the speech segment ──────────────────
        seg_dict = {
            "id": seg_id,
            "start_ms": start_ms,
            "end_ms": end_ms,
            "type": "audio",
            "duration_ms": end_ms - start_ms,
        }
        cs = classify_segment(seg_dict, text, words)
        cs.id = seg_id
        classified.append(cs)
        seg_id += 1
        cursor_ms = end_ms

    # ── trailing silence ──────────────────────────────────
    if cursor_ms < total_duration_ms - 100:
        gap = {
            "id": seg_id,
            "start_ms": cursor_ms,
            "end_ms": total_duration_ms,
            "type": "silence",
            "duration_ms": total_duration_ms - cursor_ms,
        }
        cs = classify_segment(gap, "", [])
        cs.id = seg_id
        classified.append(cs)

    return classified


# ─── Entry point ──────────────────────────────────────────────────


def transcribe_full_audio(
    config: dict,
    audio: AudioSegment | None = None,
) -> list[dict]:
    """Transcribe the entire audio with WhisperX + wav2vec2 alignment.

    This is a drop-in replacement for
    :func:`whisper_runner.transcribe_segments` — it returns the same
    ``list[dict]`` of classified segments so downstream stages work
    without changes.

    Args:
        config: Full pipeline config dict.
        audio: Pre-loaded :class:`~pydub.AudioSegment`. When provided
            the duration is read directly and a redundant disk load is
            avoided.  If *None*, audio is loaded from
            ``config["input_audio"]``.

    Returns:
        List of classified-segment dicts (same schema as
        ``whisper_runner.transcribe_segments``).
    """
    import whisperx

    audio_path = config["input_audio"]
    whisper_cfg = config.get("whisper", {})
    language = whisper_cfg.get("language", "ar")
    batch_size = whisper_cfg.get("whisperx_batch_size", 16)
    device = _resolve_device(config)

    # ── duration ──────────────────────────────────────────
    if audio is not None:
        print("  Using pre-loaded audio for duration info")
        total_duration_ms = len(audio)
    else:
        print(f"  Loading audio: {audio_path}")
        audio = AudioSegment.from_file(audio_path)
        total_duration_ms = len(audio)
    print(f"  Duration: {total_duration_ms / 1000:.1f}s")

    # WhisperX loads audio from file (handles resampling to 16 kHz)
    wx_audio = whisperx.load_audio(audio_path)

    # ── 1. Transcribe ─────────────────────────────────────
    model_name = whisper_cfg.get("model", "large-v3")
    compute_type = whisper_cfg.get("compute_type", "float16")
    if device == "cpu" and compute_type == "float16":
        compute_type = "int8"

    print(
        f"  Loading WhisperX model: {model_name} "
        f"(device={device}, compute={compute_type})"
    )
    model = whisperx.load_model(
        model_name,
        device=device,
        compute_type=compute_type,
        language=language,
    )

    print(f"  Transcribing full audio (batch_size={batch_size})...")
    result = model.transcribe(wx_audio, batch_size=batch_size, language=language)
    n_raw = len(result.get("segments", []))
    print(f"  Raw transcription: {n_raw} segments")

    # Free transcription model before loading alignment model
    model = None
    _free_gpu(device)

    # ── 2. Forced alignment ───────────────────────────────
    print(f"  Loading alignment model (wav2vec2, language='{language}')...")
    model_a, metadata = whisperx.load_align_model(
        language_code=language,
        device=device,
    )

    print("  Running forced alignment for word-level timestamps...")
    aligned = whisperx.align(
        result["segments"],
        model_a,
        metadata,
        wx_audio,
        device,
    )

    wx_segments = aligned.get("segments", [])
    n_words = sum(len(s.get("words", [])) for s in wx_segments)
    print(f"  Aligned: {len(wx_segments)} segments, {n_words} words")

    # Free alignment model
    model_a = None
    _free_gpu(device)

    # ── 3. Classify ───────────────────────────────────────
    classified = _segments_to_classified(wx_segments, total_duration_ms)
    classified_dicts = [cs.to_dict() for cs in classified]

    # ── summary stats ─────────────────────────────────────
    type_counts: dict[str, int] = {}
    for cs in classified:
        type_counts[cs.type] = type_counts.get(cs.type, 0) + 1
    summary_parts = [f"{count} {t}" for t, count in sorted(type_counts.items())]
    print(f"  Classified {len(classified)} segments: {', '.join(summary_parts)}")

    recitation_segs = [cs for cs in classified if cs.type == "recitation"]
    total_recitation_s = sum(cs.duration_ms for cs in recitation_segs) / 1000
    print(
        f"  Total recitation: {total_recitation_s:.1f}s "
        f"across {len(recitation_segs)} segments"
    )

    speech_segs = [cs for cs in classified if cs.type == "speech"]
    if speech_segs:
        print(f"  NOTE: {len(speech_segs)} segments classified as non-Arabic speech:")
        for cs in speech_segs:
            snippet = cs.text[:60].replace("\n", " ")
            print(f"    seg {cs.id}: '{snippet}...'")

    uncertain_segs = [cs for cs in classified if cs.type == "uncertain"]
    if uncertain_segs:
        print(f"  NOTE: {len(uncertain_segs)} uncertain segments (low probability):")
        for cs in uncertain_segs:
            snippet = cs.text[:60].replace("\n", " ")
            print(f"    seg {cs.id}: avg_prob={cs.avg_probability:.3f} '{snippet}...'")

    # ── save checkpoint ───────────────────────────────────
    output_dir = config.get("output", {}).get("directory", "output/")
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "classified_segments.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(classified_dicts, f, indent=2, ensure_ascii=False)
    print(f"  Saved: {output_path}")

    return classified_dicts
