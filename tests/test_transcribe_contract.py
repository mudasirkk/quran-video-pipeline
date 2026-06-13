"""Contract tests for the transcription boundary — no real Whisper.

Two things are pinned down here:

1. The ``word_stream.json`` schema: a flat JSON list of word dicts that the
   overlay pipeline consumes via ``Word.from_stream`` (``qvp.overlay.spans``)
   and reloads verbatim from the cache in ``qvp.overlay.pipeline.transcribe``.
2. ``transcribe_full`` process hygiene: stale outputs are deleted *before*
   the worker subprocess spawns (so a leftover ``word_stream.json`` can never
   mask a failed run), and a worker that produces nothing raises with its
   return code.
"""

import json
import os

import pytest

from qvp.overlay.spans import Word
from qvp.transcribe import full_transcriber

# The canonical word entry shape the subprocess worker writes, checked in
# here so a schema drift on either side fails loudly.
CANONICAL_STREAM = [
    {"text": "بسم", "start": 0.0, "end": 0.42, "probability": 0.97},
    {"text": "الله", "start": 0.45, "end": 0.88, "probability": 0.99},
    {"text": "الرحمن", "start": 0.9, "end": 1.4, "probability": 0.95},
]


# ---- Schema contract (consumer side) ------------------------------------


def test_word_from_stream_canonical_shape():
    words = [Word.from_stream(d) for d in CANONICAL_STREAM]
    w = words[0]
    assert w.text == "بسم"
    assert w.start == 0.0 and w.end == 0.42
    assert w.probability == 0.97
    assert w.start_ms == 0 and w.end_ms == 420
    # norm is filled lazily by the aligner; from_stream leaves it empty.
    assert w.norm == ""


def test_word_from_stream_tolerates_aliases():
    """The other Whisper backend emits word/confidence instead."""
    w = Word.from_stream({"word": "الله", "start": 1.0, "confidence": 0.8})
    assert w.text == "الله"
    assert w.end == 1.0  # end defaults to start
    assert w.probability == 0.8


def test_word_stream_json_roundtrip(tmp_path):
    """What the worker writes is exactly what the pipeline cache reloads."""
    path = tmp_path / "word_stream.json"
    path.write_text(json.dumps(CANONICAL_STREAM, ensure_ascii=False), encoding="utf-8")
    loaded = json.loads(path.read_text(encoding="utf-8"))
    assert loaded == CANONICAL_STREAM
    for d in loaded:
        assert {"text", "start", "end", "probability"} <= set(d)
        Word.from_stream(d)  # must not raise


# ---- transcribe_full process hygiene -------------------------------------


def _config(tmp_path):
    audio = tmp_path / "prayer.m4a"
    audio.write_bytes(b"fake audio")
    out_dir = tmp_path / "output"
    out_dir.mkdir()
    return {"input_audio": str(audio), "output": {"directory": str(out_dir)}}, out_dir


class _FakeProc:
    """Stands in for the worker subprocess Popen handle."""

    def __init__(self, returncode=0, output_path=None, words=None):
        self.stdout = iter(())
        self.returncode = returncode
        if output_path is not None:
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(words or [], f, ensure_ascii=False)

    def wait(self):
        return self.returncode


def test_stale_outputs_cleared_before_spawn(tmp_path, monkeypatch):
    config, out_dir = _config(tmp_path)
    (out_dir / "word_stream.json").write_text('[{"text": "STALE"}]')
    (out_dir / "word_stream.meta.json").write_text("{}")

    seen = {}

    def fake_popen(cmd, **kw):
        # By spawn time the stale outputs must already be gone.
        seen["stale_gone"] = not (out_dir / "word_stream.json").exists()
        seen["meta_gone"] = not (out_dir / "word_stream.meta.json").exists()
        out = cmd[cmd.index("--output") + 1]
        return _FakeProc(returncode=0, output_path=out, words=CANONICAL_STREAM)

    monkeypatch.setattr(full_transcriber.subprocess, "Popen", fake_popen)

    words = full_transcriber.transcribe_full(config)
    assert seen["stale_gone"] and seen["meta_gone"]
    assert words == CANONICAL_STREAM  # fresh output, not the stale file


def test_worker_failure_raises_with_return_code(tmp_path, monkeypatch):
    """A worker that dies without writing output must raise — a stale file
    from a previous run can no longer mask the failure."""
    config, out_dir = _config(tmp_path)
    (out_dir / "word_stream.json").write_text('[{"text": "STALE"}]')

    monkeypatch.setattr(
        full_transcriber.subprocess,
        "Popen",
        lambda cmd, **kw: _FakeProc(returncode=3),
    )

    with pytest.raises(RuntimeError, match="code 3"):
        full_transcriber.transcribe_full(config)
    assert not os.path.exists(out_dir / "word_stream.json")


def test_missing_audio_raises_before_spawn(tmp_path, monkeypatch):
    def no_spawn(*a, **kw):
        raise AssertionError("subprocess must not spawn for missing audio")

    monkeypatch.setattr(full_transcriber.subprocess, "Popen", no_spawn)
    config = {
        "input_audio": str(tmp_path / "nope.m4a"),
        "output": {"directory": str(tmp_path / "out")},
    }
    with pytest.raises(FileNotFoundError):
        full_transcriber.transcribe_full(config)
