#!/usr/bin/env python3
"""
Subprocess worker for full-audio transcription.

Run by ``full_transcriber.transcribe_full()`` in a child process so that
CTranslate2's CUDA destructor crash on Windows (exit code 9) doesn't
kill the parent pipeline.  The worker writes ``word_stream.json`` to
disk before the model object goes out of scope, so even a crash on
cleanup leaves valid output.

Usage (called automatically by the parent):
    python _transcribe_worker.py --config <path> --audio <path> --output <path>
"""

import argparse
import json
import os
import sys
import time

# Ensure repo root is on sys.path so `qvp.*` imports work when run as a subprocess.
_repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _repo_root not in sys.path:
    sys.path.insert(0, _repo_root)

# Force UTF-8 output
if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
if sys.stderr and hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Path to JSON config file")
    parser.add_argument("--audio", required=True, help="Path to audio file")
    parser.add_argument(
        "--output", required=True, help="Path to write word_stream.json"
    )
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        config = json.load(f)

    audio_path = args.audio
    output_path = args.output

    print("  Starting full-audio transcription...")

    # --- Load model -----------------------------------------------------------
    from qvp.transcribe.model_loader import load_model

    model = load_model(config)

    whisper_cfg = config.get("whisper", {})
    language = whisper_cfg.get("language", "ar")

    # --- Transcribe -----------------------------------------------------------
    t0 = time.time()

    transcribe_kwargs = dict(
        language=language,
        word_timestamps=True,
        task="transcribe",
        vad_filter=True,
        vad_parameters=dict(min_silence_duration_ms=500),
    )

    segments_iter, info = model.transcribe(audio_path, **transcribe_kwargs)

    print(
        f"  Detected language: {info.language} (prob={info.language_probability:.2f})"
    )
    print(f"  Audio duration: {info.duration:.1f}s ({info.duration / 60:.1f} min)")

    # --- Collect words --------------------------------------------------------
    word_stream = []
    segment_count = 0
    next_progress_at = 1000

    for segment in segments_iter:
        segment_count += 1

        if segment.words:
            for w in segment.words:
                entry = {
                    "text": w.word.strip(),
                    "start": round(w.start, 3),
                    "end": round(w.end, 3),
                    "probability": round(w.probability, 4),
                }
                word_stream.append(entry)

        if len(word_stream) >= next_progress_at:
            _print_safe(f"  Transcribed {len(word_stream)} words so far...")
            next_progress_at += 1000

    elapsed = time.time() - t0

    # --- Stats ----------------------------------------------------------------
    total_words = len(word_stream)
    audio_duration = info.duration

    if total_words > 0:
        covered_duration = word_stream[-1]["end"] - word_stream[0]["start"]
    else:
        covered_duration = 0.0

    words_per_second = total_words / audio_duration if audio_duration > 0 else 0.0

    print(f"  Transcription complete in {elapsed:.1f}s")
    print(f"  Total words: {total_words}")
    print(f"  Whisper segments processed: {segment_count}")
    print(
        f"  Audio duration: {audio_duration:.1f}s | "
        f"Covered: {covered_duration:.1f}s | "
        f"Avg: {words_per_second:.1f} words/sec"
    )

    # --- Save word stream BEFORE model cleanup --------------------------------
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(word_stream, f, indent=2, ensure_ascii=False)

    print(f"  Saved: {output_path} ({total_words} words)")

    # Drop the model reference.  If CTranslate2's destructor crashes, the
    # word_stream.json is already on disk and the parent process is safe.
    model = None

    # Explicit exit(0) — if we get here, the transcription fully succeeded.
    # The exit might still crash (code 9) during interpreter shutdown when
    # CTranslate2 frees CUDA memory, but the parent checks for the file.
    sys.exit(0)


def _print_safe(text: str) -> None:
    try:
        print(text)
    except UnicodeEncodeError:
        print(
            text.encode(sys.stdout.encoding or "utf-8", errors="replace").decode(
                sys.stdout.encoding or "utf-8", errors="replace"
            )
        )


if __name__ == "__main__":
    main()
