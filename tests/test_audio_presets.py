"""Tests for saveable named presets (qvp/audio/presets.py)."""

import pytest

from qvp.audio import presets as P


@pytest.fixture(autouse=True)
def store(tmp_path, monkeypatch):
    monkeypatch.setenv("QVP_PRESETS_FILE", str(tmp_path / "presets.json"))


def test_builtins_always_present():
    listed = P.list_presets()
    for name in P.BUILTIN_PRESETS:
        assert name in listed


def test_save_list_get_delete_roundtrip():
    fx = {
        "reverb": {"enabled": False},
        "loudness": {"enabled": True, "target_lufs": -14},
    }
    updated = P.save_preset("My night setup", fx)
    assert "My night setup" in updated
    assert P.get_preset("My night setup") == fx
    # Survives a fresh load (persisted to disk).
    assert "My night setup" in P.list_presets()

    P.delete_preset("My night setup")
    assert P.get_preset("My night setup") is None


def test_cannot_overwrite_builtin():
    with pytest.raises(ValueError, match="built-in"):
        P.save_preset(next(iter(P.BUILTIN_PRESETS)), {})


def test_blank_name_rejected():
    with pytest.raises(ValueError, match="name is required"):
        P.save_preset("   ", {})


def test_delete_builtin_is_noop():
    name = next(iter(P.BUILTIN_PRESETS))
    P.delete_preset(name)  # built-ins live in code, not the store
    assert name in P.list_presets()


def test_presets_are_per_account():
    P.save_preset("acctA-only", {"limiter": {"enabled": True}}, account="acctA")
    assert "acctA-only" in P.list_presets("acctA")
    assert "acctA-only" not in P.list_presets("acctB")
