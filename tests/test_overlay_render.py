"""Tests for the alpha renderer, encoder command builder, and montage.

These avoid invoking ffmpeg/Whisper so they run anywhere; they cover the
pure logic (transparency, command construction, run merging, EDL).
"""

import json

import pytest

from qvp.overlay.encode import build_ffmpeg_cmd
from qvp.overlay.montage import assign_rakats, merge_spans_into_runs
from qvp.overlay.render import RenderOptions, render_ayah_frame
from qvp.overlay.spans import AyahSpan, build_edl


def _span(surah, ayah, a, b, text="نص"):
    return AyahSpan(
        surah, ayah, a, b, confidence=0.9, word_count=2, matched_words=2, text=text
    )


def test_frame_is_transparent_rgba():
    span = _span(1, 1, 0, 2000, "بسم الله الرحمن الرحيم")
    opts = RenderOptions(width=640, height=360)
    img = render_ayah_frame(span, 1000, opts, translation="In the name of God")
    assert img.mode == "RGBA"
    assert img.size == (640, 360)
    # Corners are fully transparent (no background).
    assert img.getpixel((0, 0))[3] == 0
    assert img.getpixel((639, 359))[3] == 0
    # Something was drawn, inside the frame.  (Don't probe one pixel row:
    # where the line gaps fall depends on which font the machine has.)
    assert img.getchannel("A").getbbox() is not None
    # The translation is actually rendered below the Arabic (regression
    # guard: fractional alpha must not floor to 0).
    wide = RenderOptions(width=1280, height=720)  # Arabic fits one line
    img = render_ayah_frame(span, 1000, wide, translation="In the name of God")
    bare = render_ayah_frame(span, 1000, wide)
    _, top, _, bottom = img.getchannel("A").getbbox()
    _, bare_top, _, bare_bottom = bare.getchannel("A").getbbox()
    assert bottom - top > bare_bottom - bare_top + opts.translation_size // 2


def test_frame_transparent_outside_ayah_window():
    span = _span(1, 1, 1000, 2000)
    opts = RenderOptions(width=320, height=180)
    # Before the ayah starts → fully transparent frame.
    img = render_ayah_frame(span, 0, opts)
    assert all(img.getpixel((x, 90))[3] == 0 for x in range(0, 320, 16))


def test_build_ffmpeg_cmd_mov():
    cmd = build_ffmpeg_cmd("overlay.mov", 1920, 1080, 30, "audio.m4a")
    assert "prores_ks" in cmd and "yuva444p10le" in cmd
    assert "-pix_fmt" in cmd and "rgba" in cmd  # stdin format
    assert cmd[-1] == "overlay.mov"
    assert "audio.m4a" in cmd


def test_build_ffmpeg_cmd_webm_no_audio():
    cmd = build_ffmpeg_cmd("overlay.webm", 1280, 720, 24)
    assert "libvpx-vp9" in cmd and "yuva420p" in cmd
    assert "-c:a" not in cmd  # no audio input


def test_build_ffmpeg_cmd_rejects_bad_container():
    with pytest.raises(ValueError):
        build_ffmpeg_cmd("overlay.mp4", 1920, 1080, 30)


def test_merge_runs_and_gaps():
    spans = [
        _span(1, 1, 0, 1000),
        _span(1, 2, 1200, 2000),  # 200ms gap → same run
        _span(112, 1, 60000, 61000),  # huge gap → new run
    ]
    runs = merge_spans_into_runs(spans, max_gap_ms=400)
    assert len(runs) == 2
    assert len(runs[0].spans) == 2
    assert runs[0].ayah_range == "1:1-1:2"
    assert runs[1].ayah_range == "112:1"


def test_assign_rakats_on_fatiha():
    runs = merge_spans_into_runs(
        [
            _span(1, 1, 0, 1000),
            _span(1, 2, 1100, 2000),
        ],
        max_gap_ms=400,
    ) + merge_spans_into_runs(
        [
            _span(1, 1, 60000, 61000),
            _span(2, 255, 61100, 62000),
        ],
        max_gap_ms=400,
    )
    assign_rakats(runs)
    assert runs[0].rakat == 1
    assert runs[-1].rakat == 2  # second Fatiha → rakat 2


def test_edl_shape():
    runs = merge_spans_into_runs([_span(1, 1, 1000, 3000)], max_gap_ms=400)
    assign_rakats(runs)
    edl = build_edl("prayer.m4a", runs)
    assert edl["source"] == "prayer.m4a"
    assert edl["runs"][0]["i"] == "00:00:01.000"
    assert edl["runs"][0]["o"] == "00:00:03.000"
    assert edl["total_recitation"] == "00:00:02.000"
    # round-trips through JSON
    assert json.loads(json.dumps(edl))["runs"][0]["ayahs"] == "1:1"


def test_montage_clock_does_not_drift():
    from qvp.overlay.encode import montage_times
    from qvp.overlay.spans import RecitationRun

    # 50 runs of 1017 ms: per-run rounding would gain/lose ~0.5 frame each.
    runs = [
        RecitationRun(
            i * 5000, i * 5000 + 1017, [_span(2, i + 1, i * 5000, i * 5000 + 1017)]
        )
        for i in range(50)
    ]
    times = list(montage_times(runs, 30))
    assert len(times) == round(50 * 1017 * 30 / 1000)
    # the last frame maps into the last run, within one frame of its end
    run, t = times[-1]
    assert run is runs[-1] and run.end_ms - t <= 1000 / 30 + 1
    # every frame's source time lies inside its run
    assert all(r.start_ms <= t < r.end_ms for r, t in times)


def test_long_ayah_wraps_inside_frame():
    from qvp.overlay.render import render_ayah_layer

    # As long as the longest ayah (2:282: 128 words, ~1,300-char translation)
    span = _span(2, 282, 0, 60000, text=" ".join(["كلمة"] * 128))
    opts = RenderOptions()
    layer = render_ayah_layer(span, opts, "a long translation " * 70)
    left, top, right, bottom = layer.getchannel("A").getbbox()
    assert left > 0 and top > 0
    assert right < opts.width and bottom < opts.height


@pytest.mark.parametrize("ext", ["wav", "m4a"])
def test_cut_audio_montage_exports(tmp_path, ext):
    import shutil

    pydub = pytest.importorskip("pydub")
    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg not installed")
    from qvp.overlay.montage import cut_audio_montage

    src = tmp_path / "src.wav"
    pydub.AudioSegment.silent(duration=5000, frame_rate=16000).export(
        str(src), format="wav"
    )
    runs = merge_spans_into_runs([_span(1, 2, 500, 1500), _span(2, 1, 3000, 4200)])
    out = tmp_path / f"montage.{ext}"
    cut_audio_montage(str(src), runs, str(out))
    got = pydub.AudioSegment.from_file(str(out))
    assert abs(len(got) - 2200) < 60  # 1000 ms + 1200 ms of the source


def test_montage_audio_is_loudness_normalized(tmp_path):
    """A very quiet recording comes out near the target loudness, same length."""
    import shutil

    np = pytest.importorskip("numpy")
    pydub = pytest.importorskip("pydub")
    pyln = pytest.importorskip("pyloudnorm")
    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg not installed")
    from qvp.overlay.montage import cut_audio_montage

    sr = 44100
    t = np.arange(sr * 12) / sr
    voice = 0.002 * np.sin(2 * np.pi * 220 * t) * (1 + np.sin(2 * np.pi * 3 * t))
    pcm = (voice * 32767).astype(np.int16)
    src = tmp_path / "quiet.wav"
    pydub.AudioSegment(pcm.tobytes(), sample_width=2, frame_rate=sr, channels=1).export(
        str(src), format="wav"
    )
    runs = merge_spans_into_runs([_span(1, 1, 500, 5500), _span(1, 2, 7000, 11500)])
    out = tmp_path / "montage.wav"
    cut_audio_montage(str(src), runs, str(out), target_lufs=-16.0)

    got = pydub.AudioSegment.from_file(str(out))
    assert got.frame_rate == sr  # loudnorm's 192 kHz must not leak out
    assert abs(len(got) - 9500) <= 5  # still lines up with the frames
    samples = np.array(got.get_array_of_samples(), dtype=np.float64) / 32768
    loud = pyln.Meter(sr).integrated_loudness(samples)
    assert abs(loud - -16.0) < 1.5
    assert np.abs(samples).max() < 0.95  # true-peak ceiling, no clipping


def test_webm_audio_is_opus():
    # WebM can't carry AAC: an overlay with sound must use Opus.
    cmd = build_ffmpeg_cmd("overlay.webm", 1280, 720, 30, "audio.wav")
    assert cmd[cmd.index("-c:a") + 1] == "libopus"
    assert "aac" not in cmd


def test_background_continues_across_parallel_parts(tmp_path):
    from qvp.overlay.backgrounds import composite_filter, input_args
    from qvp.overlay.style import Background

    zoom = Background(kind="gradient", value="#000000,#202020", zoom=True)
    assert "(on+300)" in composite_filter(zoom, 320, 180, 30, start_frame=300)
    assert "(on+0)" in composite_filter(zoom, 320, 180, 30)
    clip = tmp_path / "bg.mp4"
    clip.write_bytes(b"")
    vid = Background(kind="video", value=str(clip))
    assert "-ss" not in input_args(vid, 320, 180, 30)
    import qvp.overlay.backgrounds as bgs

    orig = bgs.video_duration
    bgs.video_duration = lambda path: 10.0
    try:
        args = input_args(vid, 320, 180, 30, start_frame=450)  # 15 s into a 10 s loop
    finally:
        bgs.video_duration = orig
    assert args[args.index("-ss") + 1] == "5.000"


def _montage_runs(n_runs=3, run_ms=50_000):
    from qvp.overlay.spans import RecitationRun

    runs = []
    for i in range(n_runs):
        a = i * 70_000
        spans = [
            _span(2, 3 * i + k + 1, a + k * run_ms // 3, a + (k + 1) * run_ms // 3)
            for k in range(3)
        ]
        runs.append(RecitationRun(a, a + run_ms, spans))
    return runs


@pytest.mark.skipif(__import__("shutil").which("ffmpeg") is None, reason="needs ffmpeg")
def test_parallel_encode_matches_single_pass(tmp_path):
    import hashlib
    import subprocess

    from qvp.overlay.encode import encode_overlay, montage_frame_count

    runs = _montage_runs()
    opts = RenderOptions(width=320, height=180)
    fps = 4  # 150 s at 4 fps: big enough for 2 parts, quick to encode
    outs = {}
    for w in (1, 2):
        out = str(tmp_path / f"w{w}.mov")
        encode_overlay(runs, out, fps=fps, opts=opts, workers=w)
        md5 = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", out, "-f", "framemd5", "-"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        frames = [
            ln.split(",")[-1].strip()
            for ln in md5.splitlines()
            if not ln.startswith("#")
        ]
        outs[w] = frames
    assert len(outs[1]) == montage_frame_count(runs, fps)
    assert outs[1] == outs[2]  # identical pictures, frame for frame
    assert hashlib.md5("".join(outs[2]).encode()).hexdigest()


def test_word_highlight_lights_one_word_and_dims_the_rest():
    import numpy as np

    from qvp.overlay.render import (
        display_words,
        highlight_word,
        render_ayah_layer,
        render_highlight_layer,
        word_at,
    )

    opts = RenderOptions(width=960, height=540, word_highlight=True, surah_header=False)
    sp = _span(1, 2, 0, 4000, text="الحمد لله رب العالمين")
    n = len(display_words(sp))
    sp.words = [[i * 1000, i * 1000 + 900] for i in range(n)]
    base = render_ayah_layer(sp, opts, "")
    hl, boxes = render_highlight_layer(sp, opts, "")
    assert len(boxes) == n and all(boxes)
    # boxes don't overlap and run right to left
    xs = [b[0] for b in boxes]
    assert xs == sorted(xs, reverse=True)
    lit = np.asarray(highlight_word(base, hl, boxes[1], boxes)).astype(int)
    plain = np.asarray(base).astype(int)
    x0, y0, x1, y1 = boxes[1]
    assert np.abs(lit[y0:y1, x0:x1] - plain[y0:y1, x0:x1]).sum() > 0  # lit word changed
    bx0, by0, bx1, by1 = boxes[0]
    assert (
        lit[by0:by1, bx0:bx1, 3].sum() < plain[by0:by1, bx0:bx1, 3].sum()
    )  # others dimmed
    # outside the Arabic nothing changes (the 1:2 label above)
    top = min(b[1] for b in boxes)
    assert (lit[:top] == plain[:top]).all()
    assert word_at(sp, n, -1) is None and word_at(sp, n, 1500) == 1
    assert word_at(sp, n, 10_000) == n - 1
    assert word_at(sp, 2 * n, 1500) == 2  # display text split differently


def test_aligner_keeps_word_times():
    from qvp.overlay.aligner import align_stream
    from qvp.overlay.corpus import load_corpus

    corpus = load_corpus()
    words, t = [], 0.0
    for a in range(2, 8):
        for w in corpus.verse_text[(1, a)].split():
            words.append({"text": w, "start": t, "end": t + 0.5})
            t += 0.6
    for sp in align_stream(words, corpus):
        assert sp.words and len(sp.words) == sp.word_count
        assert sp.words[0][0] >= sp.start_ms and sp.words[-1][1] <= sp.end_ms
        assert all(a <= b for a, b in sp.words)
        assert all(p[0] <= q[0] for p, q in zip(sp.words, sp.words[1:], strict=False))
