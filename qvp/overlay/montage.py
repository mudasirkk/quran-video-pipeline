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

# Fade applied at each audio splice so cuts don't click (length unchanged).
CUT_FADE_MS = 10

# Montage loudness (EBU R128 integrated).  Phone / room recordings of salah
# are often very quiet (the Region-2 test recording averages around
# -64 dBFS); -16 LUFS is the usual target for online video.  ``None`` keeps
# the source level.
TARGET_LUFS = -16.0
TRUE_PEAK_DB = -1.5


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


def starts_rakat(span: AyahSpan, prev: AyahSpan | None) -> bool:
    """True when ``span`` begins a new Al-Fatiha, i.e. a new rakat.

    Any Fatiha ayah can be the first one heard -- many imams recite the
    Basmala (1:1) silently.  A Fatiha restarts when it follows non-Fatiha
    recitation, or follows another Fatiha without moving forward (a rakat
    with only Al-Fatiha, as in the last rakats of a fard prayer).
    """
    if span.surah != 1:
        return False
    return prev is None or prev.surah != 1 or span.ayah <= prev.ayah


def assign_rakats(runs: list[RecitationRun]) -> None:
    """Tag each run with a rakat number (in place).

    Each new Al-Fatiha (see :func:`starts_rakat`) starts a rakat; a Fatiha
    split into several runs by pauses counts once.  Runs before any Fatiha
    (e.g. an opening) get rakat 1.
    """
    rakat = 0
    prev: AyahSpan | None = None
    for run in runs:
        if run.spans and starts_rakat(run.spans[0], prev):
            rakat += 1
        run.rakat = max(1, rakat)
        if run.spans:
            prev = run.spans[-1]


# Quotations: a later passage in the same rakat that is not a forward
# continuation of the recitation and is at most this many ayahs long.
QUOTE_MAX_AYAHS = 2
# How far ahead (in ayahs, mushaf order) a passage may jump and still count
# as continuing the recitation (skipped ayahs / next surah).
CONTINUATION_MAX_JUMP = 40
# Ayahs the reciter (or Whisper) may skip inside one passage.
PASSAGE_SKIP_TOLERANCE = 2
# A passage that goes back in the mushaf and starts this long after the
# rakat's recitation is du'a however long it is (e.g. the closing 37:180-182
# minutes after Al-Ikhlas).  Recitation within a rakat has no such pause; a
# later passage that moves *forward* may be a rakat whose Fatiha was missed.
QUOTE_LATE_MS = 60_000


def flag_quotations(spans: list[AyahSpan]) -> list[AyahSpan]:
    """Mark short out-of-sequence Quran fragments as ``drop`` (in place).

    Qunut and closing du'a quote short Quranic phrases ("ربنا تقبل منا ..."
    = 2:127, "يعلم خائنة الأعين" = 40:19), and a lone word can collide with
    a one-word ayah ("ألم" of 105:1 vs "الم" = 2:1).  These align to the
    corpus like recitation but do not belong to the rakat's passage.

    Per rakat (Al-Fatiha delimits rakats), spans are grouped into
    mushaf-contiguous passages.  Starting from the rakat's first substantial
    passage, the
    others are kept if they continue it in mushaf order (forwards after it,
    backwards before it) or are long enough to be recitation in their own
    right; short fragments that do neither are flagged, and so are long ones
    that go back in the mushaf over a minute later (see ``QUOTE_LATE_MS``).  Flagged spans stay
    in ``spans.json`` so the review screen can restore them.

    Returns the flagged spans.
    """
    flagged: list[AyahSpan] = []
    for passages in _rakat_passages(spans):
        if len(passages) < 2:
            continue
        # The rakat's recitation: its first substantial passage (else the
        # longest one) -- quotations and collisions are short.
        anchor = next(
            (k for k, p in enumerate(passages) if len(p) > QUOTE_MAX_AYAHS),
            max(range(len(passages)), key=lambda k: len(passages[k])),
        )
        for order, step in (
            (range(anchor + 1, len(passages)), 1),
            (range(anchor - 1, -1, -1), -1),
        ):
            edge = passages[anchor][-1][0] if step == 1 else passages[anchor][0][0]
            edge_end = passages[anchor][-1][1].end_ms
            for k in order:
                p = passages[k]
                late = False
                if step == 1:
                    near = edge - 1 <= p[0][0] <= edge + CONTINUATION_MAX_JUMP
                    late = (
                        p[0][0] < edge and p[0][1].start_ms - edge_end > QUOTE_LATE_MS
                    )
                else:
                    near = edge - CONTINUATION_MAX_JUMP <= p[-1][0] <= edge + 1
                if near or (len(p) > QUOTE_MAX_AYAHS and not late):
                    edge = p[-1][0] if step == 1 else p[0][0]
                    if step == 1:
                        edge_end = p[-1][1].end_ms
                    continue
                for _, s in p:
                    s.drop = True
                    flagged.append(s)
    return flagged


def _rakat_passages(spans: list[AyahSpan]):
    """Yield, per rakat, its non-Fatiha mushaf-contiguous passages.

    Each passage is a list of ``(mushaf_position, span)``.
    """
    from qvp.overlay.corpus import ayah_order

    rakat: list[list[tuple[int, AyahSpan]]] = []
    prev: AyahSpan | None = None
    for span in sorted(spans, key=lambda s: s.start_ms):
        if span.drop:
            continue
        new_rakat = starts_rakat(span, prev)
        prev = span
        if new_rakat and rakat:
            yield rakat
            rakat = []
        if span.surah == 1:
            continue
        pos = ayah_order(span.surah, span.ayah)
        last = rakat[-1][-1][0] if rakat else None
        if last is not None and last <= pos <= last + 1 + PASSAGE_SKIP_TOLERANCE:
            rakat[-1].append((pos, span))
        else:
            rakat.append([(pos, span)])
    if rakat:
        yield rakat


def cut_audio_montage(
    input_audio: str,
    runs: list[RecitationRun],
    out_path: str,
    target_lufs: float | None = TARGET_LUFS,
):
    """Concatenate the audio of all runs into one montage track.

    Uses pydub (ffmpeg under the hood).  The result lines up 1:1 with the
    frames produced by :func:`qvp.overlay.encode.iter_montage_frames`.
    With ``target_lufs`` set, the montage is then loudness-normalized (see
    :func:`normalize_loudness`); the measurement covers recitation only, so
    the removed silences and sujood don't skew the gain.

    Returns ``out_path``.
    """
    from pydub import AudioSegment  # lazy: heavy + needs ffmpeg

    src = AudioSegment.from_file(input_audio)
    montage = AudioSegment.empty()
    for run in runs:
        piece = src[run.start_ms : run.end_ms]
        if len(piece) > 4 * CUT_FADE_MS:  # soften the splice (no clicks)
            piece = piece.fade_in(CUT_FADE_MS).fade_out(CUT_FADE_MS)
        montage += piece
    ext = out_path.rsplit(".", 1)[-1].lower()
    # pydub passes the extension to ffmpeg as the muxer name; "m4a" is not
    # one (its muxer is "ipod"), which used to make every export fail.
    fmt = {"m4a": "ipod"}.get(ext, ext)
    codec = "aac" if ext in ("m4a", "mp4", "aac") else None
    montage.export(out_path, format=fmt, codec=codec)
    if target_lufs is not None and len(montage) >= 1000:
        try:
            normalize_loudness(out_path, target_lufs, sample_rate=montage.frame_rate)
        except Exception as exc:  # never lose the audio over loudness
            print(f"  WARNING: loudness normalization skipped ({exc}).")
    return out_path


def loudnorm_filter(target_lufs: float, measured: dict | None = None) -> str:
    """ffmpeg ``loudnorm`` filter string.

    Without *measured* it is the analysis pass; with the first pass's JSON it
    is the linear second pass (one constant gain, so the recitation's own
    dynamics are kept; ffmpeg only falls back to its dynamic mode when the
    gain would push peaks past ``TRUE_PEAK_DB``).
    """
    f = f"loudnorm=I={target_lufs:g}:TP={TRUE_PEAK_DB:g}:LRA=20"
    if measured:
        f += (
            f":measured_I={measured['input_i']}"
            f":measured_TP={measured['input_tp']}"
            f":measured_LRA={measured['input_lra']}"
            f":measured_thresh={measured['input_thresh']}"
            f":offset={measured['target_offset']}:linear=true"
        )
    return f


def _loudnorm_stats(stderr: str) -> dict:
    """The JSON block ffmpeg's loudnorm prints at the end of a pass."""
    import json

    start = stderr.rfind("{")
    end = stderr.rfind("}")
    if start < 0 or end < start:
        raise RuntimeError("ffmpeg loudnorm printed no measurements")
    return json.loads(stderr[start : end + 1])


def normalize_loudness(
    path: str,
    target_lufs: float = TARGET_LUFS,
    *,
    sample_rate: int | None = None,
    ffmpeg: str = "ffmpeg",
) -> str:
    """Two-pass EBU R128 loudness normalization of *path*, in place.

    Streams through ffmpeg (a 48-minute montage never sits in RAM as
    floats).  Sample rate is preserved -- ``loudnorm`` resamples to 192 kHz
    internally -- so the track keeps lining up with the frames.
    """
    import os
    import subprocess

    base = [ffmpeg, "-hide_banner", "-nostats", "-y", "-i", path]
    probe = subprocess.run(
        [*base, "-af", loudnorm_filter(target_lufs) + ":print_format=json"]
        + ["-f", "null", "-"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if probe.returncode != 0:
        raise RuntimeError(f"ffmpeg loudnorm analysis failed ({probe.returncode})")
    stats = _loudnorm_stats(probe.stderr)
    if stats.get("input_i") in (None, "-inf") or float(stats["input_i"]) < -70:
        return path  # silent: nothing to normalize

    root, ext = os.path.splitext(path)
    tmp = f"{root}.loudnorm{ext}"
    cmd = [*base, "-af", loudnorm_filter(target_lufs, stats)]
    if sample_rate:
        cmd += ["-ar", str(sample_rate)]
    if ext.lower() in (".m4a", ".mp4", ".aac"):
        cmd += ["-c:a", "aac", "-b:a", "192k"]
    subprocess.run(cmd + [tmp], check=True, capture_output=True)
    os.replace(tmp, path)
    return path
