"""
Phase 1: Full-Audio Transcription

Transcribes the entire audio file in one pass with faster-whisper,
producing a continuous word stream with per-word timestamps.

Replaces the old segment-first approach where silence splitting
fragmented recitation across breath pauses, causing 70% data loss
in the ayah detection stage.

The actual transcription runs in a **subprocess** because CTranslate2's
CUDA destructor crashes (exit code 9 / 0xC0000005) on Windows when the
Python garbage collector frees the model.  Running in a child process
isolates the crash: the subprocess exits (cleanly or not), and the
parent reads the saved ``word_stream.json`` from disk.
"""

import contextlib
import json
import os
import subprocess
import sys
import time


def transcribe_full(config: dict, audio_path: str | None = None) -> list[dict]:
    """
    Transcribe the entire audio file in one pass, producing a flat word stream.

    Spawns a subprocess that loads the Whisper model, transcribes the audio,
    and saves ``word_stream.json``.  The parent process reads it back.

    Args:
        config:     Full pipeline config dict.
        audio_path: Explicit path to the audio file.  When *None*, resolved
                    automatically (processed audio preferred over raw input).

    Returns:
        List of WordEntry dicts, each with keys:
        ``text``, ``start``, ``end``, ``probability``.

    Raises:
        FileNotFoundError: If the resolved audio file does not exist.
        RuntimeError: If the subprocess fails to produce word_stream.json.
    """
    output_dir = config.get("output", {}).get("directory", "output/")
    os.makedirs(output_dir, exist_ok=True)
    word_stream_path = os.path.join(output_dir, "word_stream.json")

    # Resolve audio path in the parent so we can report errors early.
    if audio_path is None:
        audio_path = _resolve_audio_path(config)

    if not os.path.isfile(audio_path):
        raise FileNotFoundError(
            f"Audio file not found: {audio_path}\n"
            f"Ensure the file exists or set 'input_audio' in your config."
        )

    # Remove stale outputs from a previous run *before* spawning the worker,
    # so a leftover word_stream.json can never mask a failed transcription.
    # The .meta sidecar (cache identity, see qvp.overlay.pipeline) goes too.
    for stale in (
        word_stream_path,
        os.path.join(output_dir, "word_stream.meta.json"),
    ):
        with contextlib.suppress(OSError):
            os.remove(stale)

    # Serialize config to a temp file for the subprocess
    config_tmp = os.path.join(output_dir, "_transcribe_config.json")
    with open(config_tmp, "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False)

    print(f"  Audio file: {audio_path}")
    print("  Launching transcription subprocess...")

    # Build the subprocess command.  We run _transcribe_worker as __main__.
    worker_path = os.path.join(os.path.dirname(__file__), "_transcribe_worker.py")
    cmd = [
        sys.executable,
        "-X",
        "utf8",
        worker_path,
        "--config",
        config_tmp,
        "--audio",
        audio_path,
        "--output",
        word_stream_path,
    ]

    # Stream stdout/stderr from the child so the pipeline log stays live.
    t0 = time.time()
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,  # line-buffered
    )

    # Relay child output line-by-line
    for line in proc.stdout:
        print(line, end="", flush=True)

    proc.wait()
    elapsed = time.time() - t0

    # Clean up temp config
    with contextlib.suppress(OSError):
        os.remove(config_tmp)

    # The subprocess may crash during cleanup (exit code 9) but still
    # produce valid output.  Check the file, not the exit code — stale files
    # were deleted above, so an existing file is from *this* run.
    if not os.path.isfile(word_stream_path):
        raise RuntimeError(
            f"Transcription failed: subprocess exited with code "
            f"{proc.returncode} and did not produce {word_stream_path}. "
            f"See the transcription log above for the underlying error."
        )

    with open(word_stream_path, encoding="utf-8") as f:
        word_stream = json.load(f)

    if proc.returncode not in (0, 9):
        # Non-zero, non-crash exit — warn but continue if we have data
        print(
            f"  WARNING: subprocess exited with code {proc.returncode}, "
            f"but word_stream.json was produced ({len(word_stream)} words)"
        )
    elif proc.returncode == 9:
        print(
            "  (subprocess exited with code 9 — CTranslate2 CUDA cleanup crash, "
            "data is safe)"
        )

    print(f"  Transcription total: {len(word_stream)} words in {elapsed:.1f}s")
    return word_stream


def _resolve_audio_path(config: dict) -> str:
    """
    Determine the audio file to transcribe.

    Priority:
        1. Processed audio at ``<output_dir>/processed_audio.wav``
        2. Raw input audio from ``config["input_audio"]``
    """
    output_dir = config.get("output", {}).get("directory", "output/")
    processed = os.path.join(output_dir, "processed_audio.wav")

    if os.path.isfile(processed):
        print(f"  Using processed audio: {processed}")
        return processed

    raw = config.get("input_audio", "")
    if raw:
        print(f"  Using raw input audio: {raw}")
        return raw

    raise FileNotFoundError(
        "No audio path available. Set 'input_audio' in your config or provide "
        "an audio_path argument to transcribe_full()."
    )
