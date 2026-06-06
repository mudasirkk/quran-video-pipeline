"""Montage assembly — turn ayah spans into the trimmed recitation timeline.

* Merge adjacent ayah spans (small gaps) into :class:`RecitationRun`s so
  continuous recitation is cut as one piece.
* Derive a rakat label per run (each Al-Fatiha start begins a new rakat) —
  a convenience for the review UI, not load-bearing.
* Cut & concatenate the recitation audio so it matches the overlay frames.
"""

from __future__ import annotations

from qvp.overlay.spans import AyahSpan, RecitationRun

# Spans separated by less than this are kept in the same run (no cut).
DEFAULT_MAX_GAP_MS = 400


def merge_spans_into_runs(
    spans: list[AyahSpan], max_gap_ms: int = DEFAULT_MAX_GAP_MS
) -> list[RecitationRun]:
    """Group time-ordered ayah spans into uncut recitation runs.

    Spans flagged ``drop`` (e.g. a false positive removed in review) are
    excluded so they never reach the montage.
    """
    spans = [s for s in spans if not s.drop]
    if not spans:
        return []
    ordered = sorted(spans, key=lambda s: s.start_ms)
    runs: list[RecitationRun] = []
    cur = RecitationRun(ordered[0].start_ms, ordered[0].end_ms, [ordered[0]])
    for span in ordered[1:]:
        if span.start_ms - cur.end_ms <= max_gap_ms:
            cur.spans.append(span)
            cur.end_ms = max(cur.end_ms, span.end_ms)
        else:
            runs.append(cur)
            cur = RecitationRun(span.start_ms, span.end_ms, [span])
    runs.append(cur)
    return runs


def assign_rakats(runs: list[RecitationRun]) -> None:
    """Tag each run with a rakat number (in place).

    Heuristic: a rakat starts at Al-Fatiha.  The counter increments the
    first time a run's recitation begins with surah 1, ayah 1.  Runs before
    any Fatiha (e.g. an opening) get rakat 1.
    """
    rakat = 0
    for run in runs:
        starts_fatiha = bool(run.spans) and (
            run.spans[0].surah == 1 and run.spans[0].ayah == 1
        )
        if starts_fatiha:
            rakat += 1
        run.rakat = max(1, rakat)


def cut_audio_montage(input_audio: str, runs: list[RecitationRun], out_path: str):
    """Concatenate the audio of all runs into one montage track.

    Uses pydub (ffmpeg under the hood).  The result lines up 1:1 with the
    frames produced by :func:`qvp.overlay.encode.iter_run_frames`.

    Returns ``out_path``.
    """
    from pydub import AudioSegment  # lazy: heavy + needs ffmpeg

    src = AudioSegment.from_file(input_audio)
    montage = AudioSegment.empty()
    for run in runs:
        montage += src[run.start_ms : run.end_ms]
    fmt = out_path.rsplit(".", 1)[-1]
    montage.export(out_path, format=fmt)
    return out_path
