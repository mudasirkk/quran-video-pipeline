"""Tests for the alpha encoder: ffmpeg command audio codecs, montage
frame timing (cumulative A/V sync), and ffmpeg failure reporting.

These avoid a real ffmpeg: the command builder and frame iterator are pure,
and the failure paths use tiny fake-ffmpeg shell scripts.
"""

import os
import stat

import pytest

import qvp.overlay.encode as encode_mod
from qvp.overlay.encode import build_ffmpeg_cmd, encode_overlay, iter_run_frames
from qvp.overlay.render import RenderOptions
from qvp.overlay.spans import AyahSpan, RecitationRun


def _span(surah, ayah, a, b, text="نص"):
    return AyahSpan(
        surah, ayah, a, b, confidence=0.9, word_count=2, matched_words=2, text=text
    )


def _run(a, b, spans=None):
    return RecitationRun(a, b, spans if spans is not None else [_span(1, 1, a, b)])


# ---- build_ffmpeg_cmd: per-container audio codec -----------------------


def test_build_ffmpeg_cmd_mov_audio_is_aac():
    cmd = build_ffmpeg_cmd("overlay.mov", 1920, 1080, 30, "audio.m4a")
    assert cmd[cmd.index("-c:a") + 1] == "aac"
    assert "libopus" not in cmd


def test_build_ffmpeg_cmd_webm_audio_is_opus():
    # WebM cannot mux AAC — header write fails — so audio must be Opus.
    cmd = build_ffmpeg_cmd("overlay.webm", 1280, 720, 24, "audio.m4a")
    assert cmd[cmd.index("-c:a") + 1] == "libopus"
    assert "aac" not in cmd
    assert "libvpx-vp9" in cmd and "audio.m4a" in cmd


@pytest.mark.parametrize("out", ["overlay.mov", "overlay.webm"])
def test_build_ffmpeg_cmd_no_audio_has_no_audio_codec(out):
    cmd = build_ffmpeg_cmd(out, 1280, 720, 24)
    assert "-c:a" not in cmd
    assert "aac" not in cmd and "libopus" not in cmd


# ---- iter_run_frames: cumulative frame counting (A/V sync) -------------


def _patch_render(monkeypatch, record=None):
    """Make frames free to produce; optionally record (ref, t_ms) per frame."""

    def fake_render(span, t_ms, opts, translation=""):
        if record is not None:
            record.append((span.ref, t_ms))
        return None

    monkeypatch.setattr(encode_mod, "render_ayah_frame", fake_render)
    monkeypatch.setattr(encode_mod, "frame_bytes", lambda img: b"f")


def test_total_frames_match_total_duration_over_many_runs(monkeypatch):
    # 1016 ms at 24 fps = 24.384 frames: per-run rounding loses ~0.4 frames
    # per run, i.e. ~12 frames (half a second) of A/V drift over 30 runs.
    _patch_render(monkeypatch)
    fps = 24
    runs = [_run(i * 10_000, i * 10_000 + 1016) for i in range(30)]
    opts = RenderOptions(width=16, height=16)

    total = 0
    montage_ms = 0
    for run in runs:
        total += sum(
            1
            for _ in iter_run_frames(
                run, fps, opts, frames_before=total, montage_ms_before=montage_ms
            )
        )
        montage_ms += run.duration_ms

    expected = round(montage_ms * fps / 1000)  # 30480 ms → 732 frames
    assert abs(total - expected) <= 1
    naive = 30 * round(1016 * fps / 1000)  # the old per-run rounding: 720
    assert total != naive


def test_single_run_defaults_keep_per_run_count(monkeypatch):
    _patch_render(monkeypatch)
    run = _run(0, 2000)
    n = sum(1 for _ in iter_run_frames(run, 30, RenderOptions(width=16, height=16)))
    assert n == 60


def test_span_advancement_yields_right_ayah_per_timestamp(monkeypatch):
    record = []
    _patch_render(monkeypatch, record)
    spans = [_span(1, 1, 0, 1000), _span(1, 2, 1000, 2000)]
    run = RecitationRun(0, 2000, spans)
    list(iter_run_frames(run, 10, RenderOptions(width=16, height=16)))

    assert len(record) == 20
    for ref, t_ms in record:
        assert ref == ("1:1" if t_ms < 1000 else "1:2")
    assert record[0] == ("1:1", 0)
    assert record[10][0] == "1:2"


def test_degenerate_spans_are_skipped(monkeypatch):
    record = []
    _patch_render(monkeypatch, record)
    spans = [
        _span(1, 1, 0, 1000),
        _span(99, 9, 1000, 1000),  # zero duration
        _span(98, 8, 1500, 1400),  # negative duration
        _span(1, 2, 1000, 2000),
    ]
    run = RecitationRun(0, 2000, spans)
    frames = list(iter_run_frames(run, 10, RenderOptions(width=16, height=16)))

    assert len(frames) == 20
    refs = {ref for ref, _ in record}
    assert "99:9" not in refs and "98:8" not in refs
    assert refs == {"1:1", "1:2"}


def test_run_with_only_degenerate_spans_yields_blank_frames():
    run = RecitationRun(0, 1000, [_span(1, 1, 500, 500)])
    opts = RenderOptions(width=8, height=8)
    frames = list(iter_run_frames(run, 10, opts))
    assert len(frames) == 10
    assert all(fb == b"\x00" * (8 * 8 * 4) for fb in frames)


# ---- encode_overlay: ffmpeg failure reporting --------------------------


def _fake_ffmpeg(tmp_path, body):
    script = tmp_path / "fake-ffmpeg"
    script.write_text("#!/bin/sh\n" + body)
    script.chmod(script.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return str(script)


def _encode(runs, out_path, ffmpeg, monkeypatch, *, frame_size=64):
    # Cheap frames so the pipe fills fast without exercising Pillow.
    monkeypatch.setattr(encode_mod, "render_ayah_frame", lambda *a, **k: None)
    monkeypatch.setattr(
        encode_mod, "frame_bytes", lambda img: b"\x00" * (frame_size * frame_size * 4)
    )
    return encode_overlay(
        runs,
        out_path,
        fps=30,
        opts=RenderOptions(width=frame_size, height=frame_size),
        ffmpeg=ffmpeg,
    )


def test_early_ffmpeg_death_raises_runtime_error_with_stderr(tmp_path, monkeypatch):
    # Dies before reading stdin: the frame writes hit a broken pipe, which
    # must surface as a RuntimeError carrying ffmpeg's stderr, not as a bare
    # BrokenPipeError.
    ffmpeg = _fake_ffmpeg(
        tmp_path, 'echo "fake-ffmpeg: could not write header (boom)" >&2\nexit 1\n'
    )
    runs = [_run(0, 10_000)]  # 300 frames × 16 KiB ≫ the 64 KiB pipe buffer
    with pytest.raises(RuntimeError) as exc:
        _encode(runs, str(tmp_path / "out.webm"), ffmpeg, monkeypatch)
    msg = str(exc.value)
    assert "could not write header (boom)" in msg
    assert "exited with code 1" in msg


def test_late_ffmpeg_failure_includes_stderr_tail(tmp_path, monkeypatch):
    # Consumes all frames, then fails with >30 stderr lines: only the tail
    # is reported.
    lines = "\n".join(f'echo "marker-{i:03d}" >&2' for i in range(1, 51))
    ffmpeg = _fake_ffmpeg(tmp_path, f"cat > /dev/null\n{lines}\nexit 2\n")
    with pytest.raises(RuntimeError) as exc:
        _encode([_run(0, 1000)], str(tmp_path / "out.mov"), ffmpeg, monkeypatch)
    msg = str(exc.value)
    assert "exited with code 2" in msg
    assert "marker-050" in msg and "marker-021" in msg  # last 30 lines kept
    assert "marker-020" not in msg


def test_encode_overlay_success_returns_out_path(tmp_path, monkeypatch):
    ffmpeg = _fake_ffmpeg(tmp_path, "cat > /dev/null\nexit 0\n")
    out = str(tmp_path / "out.mov")
    assert _encode([_run(0, 1000)], out, ffmpeg, monkeypatch) == out


def test_encode_overlay_total_frames_are_cumulative(tmp_path, monkeypatch):
    # End-to-end through encode_overlay: the byte count piped to "ffmpeg"
    # equals round(total_ms * fps / 1000) frames, not the per-run sum.
    counter = tmp_path / "bytes.txt"
    ffmpeg = _fake_ffmpeg(tmp_path, f"wc -c > {counter}\nexit 0\n")
    runs = [_run(i * 10_000, i * 10_000 + 1016) for i in range(30)]
    _encode(runs, str(tmp_path / "out.mov"), ffmpeg, monkeypatch, frame_size=8)
    frame_len = 8 * 8 * 4
    n_frames = int(counter.read_text().split()[0]) // frame_len
    assert n_frames == round(30 * 1016 * 30 / 1000)  # 30480 ms @ 30 fps = 914


def test_encode_overlay_missing_ffmpeg_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        encode_overlay(
            [_run(0, 1000)],
            str(tmp_path / "out.mov"),
            ffmpeg=os.path.join(str(tmp_path), "no-such-ffmpeg"),
        )
