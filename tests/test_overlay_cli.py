"""CLI dispatch tests — no Whisper, no ffmpeg, no real pipeline.

``run_overlay`` / ``run_batch`` are monkeypatched at the names ``cli.main``
actually calls, so these tests cover argument parsing, input validation,
single-vs-batch dispatch, ignored-flag warnings, and ``--model`` plumbing.
"""

import json

import pytest

pytest.importorskip("pyquran")

import qvp.overlay.cli as cli
from qvp.overlay.batch import BatchItem

SUMMARY = {
    "n_spans": 3,
    "n_runs": 1,
    "total_recitation": "00:01:00.000",
    "runs": "output/runs.json",
    "cuts": "output/cuts.json",
    "overlay": "overlay.mov",
}


@pytest.fixture
def fake_overlay(monkeypatch):
    """Capture run_overlay calls; return the captured kwargs dict."""
    captured = {}

    def fake(audio_path, out, **kw):
        captured["audio_path"] = audio_path
        captured["out"] = out
        captured.update(kw)
        return dict(SUMMARY)

    monkeypatch.setattr(cli, "run_overlay", fake)
    return captured


@pytest.fixture
def fake_batch(monkeypatch):
    """Capture run_batch calls; items come back as successful BatchItems."""
    captured = {}

    def fake(audios, **kw):
        captured["audios"] = audios
        captured.update(kw)
        return [
            BatchItem(
                audio_path=a,
                out_dir=f"output/{i}",
                out_path=f"output/{i}/overlay.mov",
                status="done",
                summary=dict(SUMMARY),
            )
            for i, a in enumerate(audios)
        ]

    monkeypatch.setattr(cli, "run_batch", fake)
    return captured


def _audio(tmp_path, name="prayer.m4a"):
    f = tmp_path / name
    f.write_bytes(b"fake audio bytes")
    return str(f)


# ---- Dispatch ------------------------------------------------------------


def test_single_recording_dispatch(tmp_path, fake_overlay):
    audio = _audio(tmp_path)
    assert cli.main([audio]) == 0
    assert fake_overlay["audio_path"] == audio
    assert fake_overlay["out"] == "overlay.mov"
    assert fake_overlay["do_encode"] is True
    assert fake_overlay["config"] is None


def test_webm_flag_rewrites_extension(tmp_path, fake_overlay):
    audio = _audio(tmp_path)
    assert cli.main([audio, "--webm"]) == 0
    assert fake_overlay["out"] == "overlay.webm"


def test_batch_dispatch(tmp_path, fake_batch, fake_overlay):
    a = _audio(tmp_path, "night1.m4a")
    b = _audio(tmp_path, "night2.m4a")
    assert cli.main([a, b]) == 0
    assert fake_batch["audios"] == [a, b]
    assert "audio_path" not in fake_overlay  # single path not used


def test_batch_folder_expansion(tmp_path, fake_batch):
    _audio(tmp_path, "n1.m4a")
    _audio(tmp_path, "n2.m4a")
    (tmp_path / "notes.txt").write_text("not audio")
    assert cli.main([str(tmp_path)]) == 0
    assert [a.split("/")[-1] for a in fake_batch["audios"]] == ["n1.m4a", "n2.m4a"]


def test_batch_failure_sets_exit_code(tmp_path, monkeypatch):
    a = _audio(tmp_path, "n1.m4a")
    b = _audio(tmp_path, "n2.m4a")

    def fake(audios, **kw):
        return [
            BatchItem(
                audio_path=audios[0],
                out_dir="d",
                out_path="o",
                status="done",
                summary=dict(SUMMARY),
            ),
            BatchItem(
                audio_path=audios[1],
                out_dir="d",
                out_path="o",
                status="error",
                error="boom",
            ),
        ]

    monkeypatch.setattr(cli, "run_batch", fake)
    assert cli.main([a, b]) == 1


def test_word_stream_no_encode(tmp_path, fake_overlay):
    words = [{"text": "بسم", "start": 0.0, "end": 0.4, "probability": 0.9}]
    ws = tmp_path / "word_stream.json"
    ws.write_text(json.dumps(words, ensure_ascii=False), encoding="utf-8")

    assert cli.main(["--word-stream", str(ws), "--no-encode"]) == 0
    assert fake_overlay["audio_path"] is None
    assert fake_overlay["word_stream"] == words
    assert fake_overlay["do_encode"] is False


# ---- Input validation ----------------------------------------------------


def test_no_inputs_errors():
    with pytest.raises(SystemExit) as exc:
        cli.main([])
    assert exc.value.code != 0


def test_empty_folder_errors(tmp_path, capsys, fake_overlay):
    empty = tmp_path / "recordings"
    empty.mkdir()
    assert cli.main([str(empty)]) == 2
    assert "no audio files found" in capsys.readouterr().err
    assert "audio_path" not in fake_overlay  # never reached the pipeline


def test_missing_file_errors(tmp_path, capsys, fake_overlay):
    assert cli.main([str(tmp_path / "nope.m4a")]) == 2
    err = capsys.readouterr().err
    assert "not found" in err and "nope.m4a" in err
    assert "audio_path" not in fake_overlay


def test_missing_word_stream_errors(tmp_path, capsys, fake_overlay):
    assert cli.main(["--word-stream", str(tmp_path / "nope.json")]) == 2
    assert "word stream not found" in capsys.readouterr().err


# ---- Ignored-flag warnings ------------------------------------------------


def test_review_with_no_encode_warns(tmp_path, capsys, fake_overlay):
    audio = _audio(tmp_path)
    assert cli.main([audio, "--review", "--no-encode"]) == 0
    assert "--review is ignored" in capsys.readouterr().err
    assert fake_overlay["do_encode"] is False  # still ran detection


def test_batch_warns_on_ignored_flags(tmp_path, capsys, fake_batch):
    a = _audio(tmp_path, "n1.m4a")
    b = _audio(tmp_path, "n2.m4a")
    assert cli.main([a, b, "--audio-edit", "-o", "custom.mov"]) == 0
    err = capsys.readouterr().err
    assert "--audio-edit" in err and "ignored in batch mode" in err
    assert "-o/--out" in err


def test_word_stream_with_extra_audio_warns(tmp_path, capsys, fake_overlay):
    a = _audio(tmp_path, "n1.m4a")
    b = _audio(tmp_path, "n2.m4a")
    words = [{"text": "x", "start": 0.0, "end": 0.1, "probability": 1.0}]
    ws = tmp_path / "ws.json"
    ws.write_text(json.dumps(words))

    assert cli.main([a, b, "--word-stream", str(ws), "--no-encode"]) == 0
    assert "extra audio files are ignored" in capsys.readouterr().err
    assert fake_overlay["audio_path"] == a  # single mode, first file is the source


# ---- --model plumbing ------------------------------------------------------


def test_model_flag_single(tmp_path, fake_overlay):
    audio = _audio(tmp_path)
    assert cli.main([audio, "--model", "IJyad/whisper-large-v3-Tarteel"]) == 0
    assert fake_overlay["config"] == {
        "whisper": {"model": "IJyad/whisper-large-v3-Tarteel"}
    }


def test_model_flag_batch(tmp_path, fake_batch):
    a = _audio(tmp_path, "n1.m4a")
    b = _audio(tmp_path, "n2.m4a")
    assert cli.main([a, b, "--model", "tiny-model"]) == 0
    assert fake_batch["config"] == {"whisper": {"model": "tiny-model"}}


def test_no_model_flag_passes_none(tmp_path, fake_batch):
    a = _audio(tmp_path, "n1.m4a")
    b = _audio(tmp_path, "n2.m4a")
    assert cli.main([a, b]) == 0
    assert fake_batch["config"] is None
