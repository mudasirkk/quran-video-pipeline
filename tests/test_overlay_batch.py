"""Tests for qvp.overlay.batch — sequential multi-recording batch mode.

``run_overlay`` is monkeypatched to a lightweight simulation so these tests
exercise the batch orchestration (output isolation, sequencing, failure
isolation, streaming callbacks) without Whisper or ffmpeg.
"""

import os

from qvp.overlay import batch
from qvp.overlay.batch import (
    BatchItem,
    expand_inputs,
    plan_batch,
    run_batch,
)

# ─── Slug + planning ───────────────────────────────────────────────────


class TestSlugify:
    def test_basic(self):
        assert batch._slugify("Night 1") == "night-1"

    def test_unicode_punct_stripped(self):
        assert batch._slugify("Night 1 — Taraweeh!") == "night-1-taraweeh"

    def test_empty_falls_back(self):
        assert batch._slugify("") == "recording"

    def test_unique_dedupes(self):
        used: set[str] = set()
        assert [batch._unique_slug("Night", used) for _ in range(3)] == [
            "night",
            "night-2",
            "night-3",
        ]


class TestPlanBatch:
    def test_isolated_dirs_and_ext(self):
        items = plan_batch(["/a/Night 1.m4a", "/b/Night 2.mp3"], "out", fmt="mov")
        assert [i.out_dir for i in items] == [
            os.path.join("out", "night-1"),
            os.path.join("out", "night-2"),
        ]
        assert all(i.out_path.endswith("overlay.mov") for i in items)

    def test_webm_ext(self):
        items = plan_batch(["/a/x.m4a"], "out", fmt="webm")
        assert items[0].out_path.endswith("overlay.webm")

    def test_same_stem_different_dirs_dedupes(self):
        items = plan_batch(["/a/rec.m4a", "/b/rec.m4a"], "out")
        dirs = [i.out_dir for i in items]
        assert dirs[0] != dirs[1]  # no collision


class TestExpandInputs:
    def test_files_passthrough(self):
        assert expand_inputs(["a.m4a", "b.mp3"]) == ["a.m4a", "b.mp3"]

    def test_directory_expands_to_audio(self, tmp_path):
        (tmp_path / "2.mp3").touch()
        (tmp_path / "1.m4a").touch()
        (tmp_path / "notes.txt").touch()
        out = expand_inputs([str(tmp_path)])
        assert [os.path.basename(p) for p in out] == ["1.m4a", "2.mp3"]


# ─── Orchestration (run_overlay stubbed) ───────────────────────────────


def _patch_run_overlay(monkeypatch, *, fail_substr="fail"):
    """Replace run_overlay with a simulation. Records call order; a recording
    whose output dir basename contains *fail_substr* raises."""
    order: list[str] = []

    def fake_run_overlay(
        audio_path,
        out_path,
        *,
        out_dir,
        fps,
        opts,
        do_encode=True,
        config=None,
        word_stream=None,
        target_lufs=None,
        style=None,
        workers=None,
    ):
        order.append(out_dir)
        os.makedirs(out_dir, exist_ok=True)
        if fail_substr in os.path.basename(out_dir):
            raise RuntimeError("boom")
        return {"overlay": out_path if do_encode else None, "n_runs": 2}

    monkeypatch.setattr(batch, "run_overlay", fake_run_overlay)
    return order


class TestRunBatch:
    def test_sequential_all_done(self, tmp_path, monkeypatch):
        order = _patch_run_overlay(monkeypatch)
        items = run_batch(
            ["a.m4a", "b.m4a", "c.m4a"], out_dir=str(tmp_path), do_encode=True
        )
        assert [i.status for i in items] == ["done", "done", "done"]
        assert all(i.summary["overlay"] for i in items)
        assert order == [i.out_dir for i in items]  # one at a time, in order

    def test_failure_isolation(self, tmp_path, monkeypatch):
        _patch_run_overlay(monkeypatch)
        items = run_batch(["good.m4a", "fail.m4a", "good2.m4a"], out_dir=str(tmp_path))
        assert [i.status for i in items] == ["done", "error", "done"]
        assert items[1].error == "boom"

    def test_callbacks_stream(self, tmp_path, monkeypatch):
        _patch_run_overlay(monkeypatch)
        starts: list[int] = []
        dones: list[tuple[int, str]] = []
        run_batch(
            ["a.m4a", "b.m4a"],
            out_dir=str(tmp_path),
            on_item_start=lambda it, i, n: starts.append(i),
            on_item_done=lambda it, i, n: dones.append((i, it.status)),
        )
        assert starts == [0, 1]
        assert dones == [(0, "done"), (1, "done")]

    def test_returns_batch_items(self, tmp_path, monkeypatch):
        _patch_run_overlay(monkeypatch)
        items = run_batch(["a.m4a"], out_dir=str(tmp_path))
        assert isinstance(items[0], BatchItem)
