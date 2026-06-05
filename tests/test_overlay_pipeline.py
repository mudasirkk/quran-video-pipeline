"""End-to-end wiring test for the overlay orchestrator (no Whisper/ffmpeg).

Feeds a synthetic word stream straight into ``run_overlay`` with
``do_encode=False`` so the whole detection → spans → runs → EDL path runs
without heavy dependencies, and asserts the checkpoints are written.
"""

import json

import pytest

pytest.importorskip("pyquran")

from qvp.overlay.corpus import load_corpus
from qvp.overlay.pipeline import run_overlay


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

    spans = json.loads((tmp_path / "spans.json").read_text())
    runs = json.loads((tmp_path / "runs.json").read_text())
    cuts = json.loads((tmp_path / "cuts.json").read_text())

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
    assert json.loads((tmp_path / "runs.json").read_text()) == []
