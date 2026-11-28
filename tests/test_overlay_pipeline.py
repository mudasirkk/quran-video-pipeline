"""End-to-end wiring test for the overlay orchestrator (no Whisper/ffmpeg).

Feeds a synthetic word stream straight into ``run_overlay`` with
``do_encode=False`` so the whole detection → spans → runs → EDL path runs
without heavy dependencies, and asserts the checkpoints are written.
"""

import json

import pytest

pytest.importorskip("pyquran")

from qvp.overlay.corpus import load_corpus
from qvp.overlay.pipeline import run_detect, run_overlay, run_render, runs_for_render


def _stream(text, t):
    out = []
    for tok in text.split():
        out.append({"text": tok, "start": t, "end": t + 0.4, "probability": 0.9})
        t += 0.45
    return out, t


def _build_two_rakats(corpus):
    """Rakat 1: Fatiha. Gap. Takbeer (dropped). Gap. Rakat 2: Fatiha + Ikhlas."""
    stream, t = [], 0.0
    for a in range(1, 8):
        s, t = _stream(corpus.verse_text[(1, a)], t)
        stream += s
    t += 12
    s, t = _stream("الله أكبر الله أكبر", t)
    stream += s
    t += 12
    for a in range(1, 8):
        s, t = _stream(corpus.verse_text[(1, a)], t)
        stream += s
    for a in range(1, 5):
        s, t = _stream(corpus.verse_text[(112, a)], t)
        stream += s
    return stream


def test_run_overlay_writes_checkpoints(tmp_path):
    corpus = load_corpus()
    stream = _build_two_rakats(corpus)

    summary = run_overlay(
        "fake.m4a",
        str(tmp_path / "overlay.mov"),
        out_dir=str(tmp_path),
        word_stream=stream,
        do_encode=False,
    )

    # Two recitation runs (takbeer between them is dropped).
    assert summary["n_runs"] == 2
    assert summary["overlay"] is None  # do_encode=False

    spans = json.loads((tmp_path / "spans.json").read_text(encoding="utf-8"))
    runs = json.loads((tmp_path / "runs.json").read_text(encoding="utf-8"))
    cuts = json.loads((tmp_path / "cuts.json").read_text(encoding="utf-8"))

    refs = {s["ref"] for s in spans}
    assert {"1:1", "112:1", "112:4"} <= refs  # Fatiha + Ikhlas recovered
    assert not any("أكبر" in s["text"] for s in spans)  # takbeer not an ayah

    assert [r["rakat"] for r in runs] == [1, 2]
    assert runs[1]["ayah_range"] == "1:1-112:4"

    # EDL lines up with runs and uses HH:MM:SS.mmm timestamps.
    assert len(cuts["runs"]) == 2
    assert cuts["runs"][0]["i"] == "00:00:00.000"


def test_run_overlay_no_recitation(tmp_path):
    """Pure dhikr in → no runs, no overlay, empty checkpoints."""
    pure, _ = _stream("سبحان ربي الأعلى سبحان ربي الأعلى", 0.0)
    summary = run_overlay(
        "fake.m4a",
        str(tmp_path / "o.mov"),
        out_dir=str(tmp_path),
        word_stream=pure,
        do_encode=False,
    )
    assert summary["n_runs"] == 0
    assert json.loads((tmp_path / "runs.json").read_text(encoding="utf-8")) == []


def test_run_detect_reports_needs_review(tmp_path):
    corpus = load_corpus()
    stream = _build_two_rakats(corpus)
    summary = run_detect("fake.m4a", out_dir=str(tmp_path), word_stream=stream)
    assert summary["n_runs"] == 2
    assert "overlay" not in summary  # detect never renders
    assert summary["needs_review"] is False  # synthetic stream is high-confidence
    assert (tmp_path / "spans.json").exists()


def test_runs_for_render_reflects_reviewed_spans(tmp_path):
    """render reads spans.json, so dropping a span there changes the montage."""
    corpus = load_corpus()
    run_detect("fake.m4a", out_dir=str(tmp_path), word_stream=_build_two_rakats(corpus))
    assert len(runs_for_render(str(tmp_path))) == 2
    # Simulate a reviewer dropping every span in the first rakat.
    spans = json.loads((tmp_path / "spans.json").read_text(encoding="utf-8"))
    for s in spans:
        if s["surah"] == 1 and s["start_ms"] < 10_000:
            s["drop"] = True
    (tmp_path / "spans.json").write_text(
        json.dumps(spans, ensure_ascii=False), encoding="utf-8"
    )
    assert len(runs_for_render(str(tmp_path))) == 1  # first rakat removed


def test_run_render_wiring(tmp_path, monkeypatch):
    """run_render rebuilds runs and calls the encoder (encode/cut stubbed)."""
    import qvp.overlay.pipeline as pl

    corpus = load_corpus()
    run_detect("p.m4a", out_dir=str(tmp_path), word_stream=_build_two_rakats(corpus))

    captured = {}

    def fake_encode(runs, out_path, **kw):
        captured["n_runs"] = len(runs)
        captured["out"] = out_path
        return out_path

    # cut_audio_montage would need ffmpeg/pydub; encode would need ffmpeg.
    monkeypatch.setattr(pl, "cut_audio_montage", lambda *a, **k: a[-1])
    monkeypatch.setattr("qvp.overlay.encode.encode_overlay", fake_encode)

    out = run_render(str(tmp_path), str(tmp_path / "overlay.mov"), audio_path="p.m4a")
    assert out["overlay"].endswith("overlay.mov")
    assert captured["n_runs"] == 2
