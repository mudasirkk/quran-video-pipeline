"""Tests for the Phase 3 review screen (backend logic + Flask endpoints).

Uses Flask's test client — no browser. Builds a small output dir with
``spans.json`` and exercises load / auto-skip / edit-and-re-derive.
"""

import json

import pytest

pytest.importorskip("pyquran")
pytest.importorskip("flask")

from qvp.overlay.review import (
    apply_edits,
    create_app,
    load_spans,
    needs_review,
)


def _write_spans(out_dir, spans):
    (out_dir / "spans.json").write_text(
        json.dumps(spans, ensure_ascii=False), encoding="utf-8"
    )


def _span(surah, ayah, a, b, conf=0.9, drop=False):
    return {
        "surah": surah,
        "ayah": ayah,
        "start_ms": a,
        "end_ms": b,
        "confidence": conf,
        "word_count": 4,
        "matched_words": 4,
        "text": "نص",
        "drop": drop,
    }


def test_needs_review_thresholds():
    spans = load_from([_span(1, 1, 0, 1000, conf=0.95)])
    assert needs_review(spans, 0.8) is False
    spans = load_from([_span(1, 1, 0, 1000, conf=0.4)])
    assert needs_review(spans, 0.8) is True
    # all dropped → nothing kept → worth a look
    assert needs_review(load_from([_span(1, 1, 0, 1000, conf=0.95, drop=True)])) is True
    assert needs_review([]) is True


def test_load_spans_roundtrip(tmp_path):
    _write_spans(tmp_path, [_span(2, 255, 0, 3000)])
    spans = load_spans(str(tmp_path))
    assert len(spans) == 1
    assert spans[0].ref == "2:255"


def test_apply_edits_rederives_and_refreshes_text(tmp_path):
    # Two spans; correct the second's ayah and drop nothing.
    _write_spans(tmp_path, [_span(1, 1, 0, 1000), _span(1, 9, 1100, 2000)])
    # User fixes 1:9 -> 1:2 and adjusts timing.
    edited = [
        _span(1, 1, 0, 1000),
        {**_span(1, 2, 1100, 2050), "text": "", "word_count": 0},
    ]
    summary = apply_edits(str(tmp_path), edited)
    assert summary["n_runs"] == 1  # 100ms gap → one run
    assert summary["n_spans"] == 2

    saved = json.loads((tmp_path / "spans.json").read_text(encoding="utf-8"))
    # Canonical text refreshed from corpus for the edited span.
    s2 = next(s for s in saved if s["ayah"] == 2)
    assert s2["text"].strip() != "" and s2["confidence"] == 1.0
    # runs.json + cuts.json were re-derived.
    assert (tmp_path / "runs.json").exists()
    cuts = json.loads((tmp_path / "cuts.json").read_text(encoding="utf-8"))
    assert cuts["runs"][0]["o"] == "00:00:02.050"


def test_apply_edits_drop_excludes_from_runs(tmp_path):
    _write_spans(tmp_path, [_span(1, 1, 0, 1000), _span(112, 1, 60000, 61000)])
    edited = [_span(1, 1, 0, 1000), _span(112, 1, 60000, 61000, drop=True)]
    summary = apply_edits(str(tmp_path), edited)
    assert summary["n_spans"] == 1
    assert summary["n_runs"] == 1
    runs = json.loads((tmp_path / "runs.json").read_text(encoding="utf-8"))
    assert runs[0]["ayah_range"] == "1:1"


# ---- Flask endpoints ----


def test_endpoints(tmp_path):
    _write_spans(tmp_path, [_span(1, 1, 0, 1000, conf=0.4)])
    app = create_app(str(tmp_path), threshold=0.8)
    client = app.test_client()

    assert client.get("/").status_code == 200  # page renders

    state = client.get("/api/state").get_json()
    assert state["needs_review"] is True
    assert state["duration_ms"] == 1000
    assert state["spans"][0]["ref"] == "1:1"

    resp = client.post("/api/spans", json={"spans": [_span(1, 1, 0, 1500)]})
    assert resp.status_code == 200
    assert resp.get_json()["n_runs"] == 1

    # Audio missing in this fixture → 404, not a crash.
    assert client.get("/audio").status_code == 404

    # Malformed payload is rejected.
    assert client.post("/api/spans", json={"nope": 1}).status_code == 400


def test_finish_endpoint_sets_event(tmp_path):
    import threading

    _write_spans(tmp_path, [_span(1, 1, 0, 1000)])
    ev = threading.Event()
    app = create_app(str(tmp_path), finish_event=ev)
    client = app.test_client()
    assert ev.is_set() is False
    assert client.post("/api/finish").get_json()["ok"] is True
    assert ev.is_set() is True


def load_from(span_dicts):
    from qvp.overlay.review import _span_from_dict

    return [_span_from_dict(d) for d in span_dicts]
