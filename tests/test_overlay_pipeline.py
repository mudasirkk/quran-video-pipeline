"""End-to-end wiring test for the overlay orchestrator (no Whisper/ffmpeg).

Feeds a synthetic word stream straight into ``run_overlay`` with
``do_encode=False`` so the whole detection → spans → runs → EDL path runs
without heavy dependencies, and asserts the checkpoints are written.
"""

import json
import os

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
    spans = json.loads((tmp_path / "spans.json").read_text())
    for s in spans:
        if s["surah"] == 1 and s["start_ms"] < 10_000:
            s["drop"] = True
    (tmp_path / "spans.json").write_text(json.dumps(spans, ensure_ascii=False))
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
    monkeypatch.setattr("qvp.quran.api.get_english", lambda s, a: "")

    out = run_render(str(tmp_path), str(tmp_path / "overlay.mov"), audio_path="p.m4a")
    assert out["overlay"].endswith("overlay.mov")
    assert captured["n_runs"] == 2


# ---- Transcript cache invalidation -------------------------------------


def _fake_transcriber(calls):
    """A transcribe_full stand-in that records calls and writes the cache file
    exactly like the real subprocess worker does."""

    def fake_transcribe_full(cfg, audio_path=None):
        calls.append(audio_path)
        words = [{"text": "بسم", "start": 0.0, "end": 0.4, "probability": 0.9}]
        out_dir = cfg["output"]["directory"]
        os.makedirs(out_dir, exist_ok=True)
        with open(
            os.path.join(out_dir, "word_stream.json"), "w", encoding="utf-8"
        ) as f:
            json.dump(words, f)
        return words

    return fake_transcribe_full


def test_transcribe_cache_reuse_and_invalidation(tmp_path, monkeypatch):
    """Same source → cached transcript reused; different source / edited file /
    other model in the *same* out_dir → re-transcribe (the stale-cache bug)."""
    import qvp.transcribe.full_transcriber as ft
    from qvp.overlay import pipeline as pl

    calls = []
    monkeypatch.setattr(ft, "transcribe_full", _fake_transcriber(calls))

    a = tmp_path / "a.m4a"
    a.write_bytes(b"recording-a")
    b = tmp_path / "b.m4a"
    b.write_bytes(b"recording-b-longer")
    out_dir = str(tmp_path / "output")

    pl.transcribe(str(a), out_dir)
    assert len(calls) == 1
    assert os.path.exists(os.path.join(out_dir, "word_stream.meta.json"))

    # Same source, same out_dir → reuse, no second Whisper pass.
    pl.transcribe(str(a), out_dir)
    assert len(calls) == 1

    # Different recording into the SAME out_dir (the CLI default) must NOT
    # silently reuse recording A's transcript.
    pl.transcribe(str(b), out_dir)
    assert len(calls) == 2

    # Same path but edited content (e.g. --audio-edit rewrote it) → re-run.
    b.write_bytes(b"recording-b-cleaned-and-different-size")
    pl.transcribe(str(b), out_dir)
    assert len(calls) == 3

    # Different Whisper model → re-run.
    pl.transcribe(str(b), out_dir, config={"whisper": {"model": "other-model"}})
    assert len(calls) == 4


def test_transcribe_missing_meta_invalidates(tmp_path, monkeypatch):
    """A word_stream.json without its meta sidecar (pre-fix cache) is not trusted."""
    import qvp.transcribe.full_transcriber as ft
    from qvp.overlay import pipeline as pl

    calls = []
    monkeypatch.setattr(ft, "transcribe_full", _fake_transcriber(calls))

    a = tmp_path / "a.m4a"
    a.write_bytes(b"recording-a")
    out_dir = tmp_path / "output"
    out_dir.mkdir()
    (out_dir / "word_stream.json").write_text("[]")  # stale, no meta

    pl.transcribe(str(a), str(out_dir))
    assert len(calls) == 1


# ---- Audio-cut failure surfacing ----------------------------------------


def test_run_render_surfaces_audio_error(tmp_path, monkeypatch):
    """cut_audio_montage failing → silent encode + audio_error in the summary."""
    import qvp.overlay.pipeline as pl

    corpus = load_corpus()
    run_detect("p.m4a", out_dir=str(tmp_path), word_stream=_build_two_rakats(corpus))

    captured = {}

    def fake_encode(runs, out_path, **kw):
        captured["audio_path"] = kw.get("audio_path")
        return out_path

    def boom(*a, **k):
        raise RuntimeError("pydub exploded")

    monkeypatch.setattr(pl, "cut_audio_montage", boom)
    monkeypatch.setattr("qvp.overlay.encode.encode_overlay", fake_encode)
    monkeypatch.setattr("qvp.quran.api.get_english", lambda s, a: "")

    out = run_render(str(tmp_path), str(tmp_path / "o.mov"), audio_path="p.m4a")
    assert out["overlay"].endswith("o.mov")  # still rendered
    assert "pydub exploded" in out["audio_error"]
    assert captured["audio_path"] is None  # encoded silent


def test_run_overlay_propagates_audio_error(tmp_path, monkeypatch):
    import qvp.overlay.pipeline as pl

    corpus = load_corpus()

    def boom(*a, **k):
        raise RuntimeError("no ffmpeg")

    monkeypatch.setattr(pl, "cut_audio_montage", boom)
    monkeypatch.setattr(
        "qvp.overlay.encode.encode_overlay", lambda runs, out_path, **kw: out_path
    )
    monkeypatch.setattr("qvp.quran.api.get_english", lambda s, a: "")

    summary = run_overlay(
        "p.m4a",
        str(tmp_path / "o.mov"),
        out_dir=str(tmp_path),
        word_stream=_build_two_rakats(corpus),
        do_encode=True,
    )
    assert "no ffmpeg" in summary["audio_error"]
    assert summary["overlay"].endswith("o.mov")


# ---- Translations wiring -------------------------------------------------


def test_run_render_passes_translations(tmp_path, monkeypatch):
    """show_translation on → encode receives {span.ref: english}."""
    import qvp.overlay.pipeline as pl

    corpus = load_corpus()
    run_detect("p.m4a", out_dir=str(tmp_path), word_stream=_build_two_rakats(corpus))

    captured = {}

    def fake_encode(runs, out_path, **kw):
        captured["translations"] = kw.get("translations")
        return out_path

    monkeypatch.setattr(pl, "cut_audio_montage", lambda *a, **k: a[-1])
    monkeypatch.setattr("qvp.overlay.encode.encode_overlay", fake_encode)
    monkeypatch.setattr("qvp.quran.api.get_english", lambda s, a: f"EN {s}:{a}")

    run_render(str(tmp_path), str(tmp_path / "o.mov"), audio_path="p.m4a")
    tr = captured["translations"]
    assert tr["1:1"] == "EN 1:1"
    assert tr["112:4"] == "EN 112:4"


def test_run_render_translations_fail_soft(tmp_path, monkeypatch):
    """Translation lookup blowing up (offline, no cache) must not abort the
    render — encode gets an empty dict instead."""
    import qvp.overlay.pipeline as pl

    corpus = load_corpus()
    run_detect("p.m4a", out_dir=str(tmp_path), word_stream=_build_two_rakats(corpus))

    captured = {}

    def fake_encode(runs, out_path, **kw):
        captured["translations"] = kw.get("translations")
        return out_path

    def offline(s, a):
        raise OSError("no network, no cache")

    monkeypatch.setattr(pl, "cut_audio_montage", lambda *a, **k: a[-1])
    monkeypatch.setattr("qvp.overlay.encode.encode_overlay", fake_encode)
    monkeypatch.setattr("qvp.quran.api.get_english", offline)

    out = run_render(str(tmp_path), str(tmp_path / "o.mov"), audio_path="p.m4a")
    assert captured["translations"] == {}
    assert out["overlay"].endswith("o.mov")


def test_run_render_no_translation_skips_lookup(tmp_path, monkeypatch):
    import qvp.overlay.pipeline as pl
    from qvp.overlay.render import RenderOptions

    corpus = load_corpus()
    run_detect("p.m4a", out_dir=str(tmp_path), word_stream=_build_two_rakats(corpus))

    captured = {}

    def fake_encode(runs, out_path, **kw):
        captured["translations"] = kw.get("translations")
        return out_path

    def never(s, a):
        raise AssertionError("get_english must not be called")

    monkeypatch.setattr(pl, "cut_audio_montage", lambda *a, **k: a[-1])
    monkeypatch.setattr("qvp.overlay.encode.encode_overlay", fake_encode)
    monkeypatch.setattr("qvp.quran.api.get_english", never)

    run_render(
        str(tmp_path),
        str(tmp_path / "o.mov"),
        opts=RenderOptions(show_translation=False),
        audio_path="p.m4a",
    )
    assert captured["translations"] == {}
