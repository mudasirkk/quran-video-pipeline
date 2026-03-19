"""
Tests for qvp.ui.server — Flask review UI and checkpoint flow.

Tests the server routes, checkpoint blocking mechanism, theme
loading/saving, and data serialization without requiring a browser.
"""

import json
import threading
import time

import pytest

from qvp.ui.server import (
    _CheckpointState,
    _create_app,
    _deep_merge,
    _get_sample_words,
    _list_themes,
    _load_theme,
    _state,
)


# ─── Fixtures ──────────────────────────────────────────────────────


@pytest.fixture
def app():
    """Create a Flask test app with a segments checkpoint."""
    _state.reset(
        checkpoint_type="segments",
        config={"review": {"port": 5050}, "visuals": {"theme": "midnight-navy"}},
        data=[
            {
                "id": 0,
                "start_ms": 0,
                "end_ms": 5000,
                "type": "recitation",
                "duration_ms": 5000,
                "text": "بِسْمِ ٱللَّهِ",
                "keep": True,
            },
            {
                "id": 1,
                "start_ms": 5000,
                "end_ms": 6000,
                "type": "silence",
                "duration_ms": 1000,
                "text": "",
                "keep": False,
            },
        ],
        extra=[{"rakat": 1, "start_ms": 0, "end_ms": 60000}],
    )
    flask_app = _create_app()
    flask_app.config["TESTING"] = True
    return flask_app


@pytest.fixture
def client(app):
    return app.test_client()


@pytest.fixture
def ayah_app():
    """Create a Flask test app with an ayahs checkpoint."""
    _state.reset(
        checkpoint_type="ayahs",
        config={"review": {"port": 5050}},
        data=[
            {
                "ayah": "2:255",
                "words": [
                    {"text": "ٱللَّهُ", "start_ms": 0, "end_ms": 400, "status": "clean"},
                    {"text": "لَا", "start_ms": 400, "end_ms": 600, "status": "clean"},
                ],
                "mistakes": [],
                "has_mistakes": False,
            }
        ],
    )
    flask_app = _create_app()
    flask_app.config["TESTING"] = True
    return flask_app


@pytest.fixture
def ayah_client(ayah_app):
    return ayah_app.test_client()


@pytest.fixture
def theme_app():
    """Create a Flask test app with a theme checkpoint."""
    _state.reset(
        checkpoint_type="theme",
        config={"review": {"port": 5050}, "visuals": {"theme": "midnight-navy"}},
        data=None,
    )
    flask_app = _create_app()
    flask_app.config["TESTING"] = True
    return flask_app


@pytest.fixture
def theme_client(theme_app):
    return theme_app.test_client()


# ─── Route tests ───────────────────────────────────────────────────


class TestSegmentCheckpointRoutes:
    def test_index_renders_segment_review(self, client):
        resp = client.get("/")
        assert resp.status_code == 200
        html = resp.data.decode("utf-8")
        assert "Checkpoint 1" in html
        assert "Segment Review" in html

    def test_api_data_returns_segments(self, client):
        resp = client.get("/api/data")
        assert resp.status_code == 200
        data = resp.get_json()
        assert data["checkpoint_type"] == "segments"
        assert len(data["data"]) == 2
        assert data["data"][0]["type"] == "recitation"

    def test_api_submit_sets_result(self, client):
        modified = [{"id": 0, "type": "recitation", "keep": True}]
        resp = client.post(
            "/api/submit",
            data=json.dumps({"data": modified}),
            content_type="application/json",
        )
        assert resp.status_code == 200
        assert resp.get_json()["status"] == "ok"
        assert _state.result == modified
        assert _state.submitted.is_set()

    def test_api_submit_defaults_to_original_data(self, client):
        resp = client.post(
            "/api/submit",
            data=json.dumps({}),
            content_type="application/json",
        )
        assert resp.status_code == 200
        # Should fall back to original data
        assert _state.result == _state.data


class TestAyahCheckpointRoutes:
    def test_index_renders_ayah_review(self, ayah_client):
        resp = ayah_client.get("/")
        assert resp.status_code == 200
        html = resp.data.decode("utf-8")
        assert "Checkpoint 2" in html
        assert "Ayah" in html

    def test_api_data_returns_timeline(self, ayah_client):
        resp = ayah_client.get("/api/data")
        data = resp.get_json()
        assert data["checkpoint_type"] == "ayahs"
        assert data["data"][0]["ayah"] == "2:255"


class TestThemeCheckpointRoutes:
    def test_index_renders_theme_picker(self, theme_client):
        resp = theme_client.get("/")
        assert resp.status_code == 200
        html = resp.data.decode("utf-8")
        assert "Theme Selection" in html

    def test_api_themes_list(self, theme_client):
        resp = theme_client.get("/api/themes")
        assert resp.status_code == 200
        themes = resp.get_json()
        assert isinstance(themes, list)
        # Should have the 8 preset themes
        names = [t.get("_filename", "") for t in themes]
        assert "midnight-navy" in names

    def test_api_theme_get(self, theme_client):
        resp = theme_client.get("/api/themes/midnight-navy")
        assert resp.status_code == 200
        theme = resp.get_json()
        assert theme["name"] == "Midnight Navy"
        assert "colors" in theme

    def test_api_theme_not_found(self, theme_client):
        resp = theme_client.get("/api/themes/nonexistent")
        assert resp.status_code == 404


# ─── Unit tests ────────────────────────────────────────────────────


class TestCheckpointState:
    def test_reset_clears_previous(self):
        state = _CheckpointState()
        state.result = {"old": True}
        state.submitted.set()

        state.reset("test", {}, {"new": True})
        assert state.result is None
        assert not state.submitted.is_set()
        assert state.checkpoint_type == "test"

    def test_submitted_event_blocks_and_releases(self):
        state = _CheckpointState()
        state.reset("test", {}, {})

        results = []

        def waiter():
            state.submitted.wait(timeout=2)
            results.append("done")

        t = threading.Thread(target=waiter)
        t.start()

        time.sleep(0.1)
        assert len(results) == 0  # still blocking

        state.submitted.set()
        t.join(timeout=1)
        assert results == ["done"]


class TestDeepMerge:
    def test_flat_merge(self):
        base = {"a": 1, "b": 2}
        override = {"b": 3, "c": 4}
        result = _deep_merge(base, override)
        assert result == {"a": 1, "b": 3, "c": 4}

    def test_nested_merge(self):
        base = {"colors": {"bg": "#000", "fg": "#fff"}, "size": 10}
        override = {"colors": {"bg": "#111"}}
        result = _deep_merge(base, override)
        assert result["colors"]["bg"] == "#111"
        assert result["colors"]["fg"] == "#fff"
        assert result["size"] == 10

    def test_does_not_mutate_base(self):
        base = {"colors": {"bg": "#000"}}
        override = {"colors": {"bg": "#111"}}
        _deep_merge(base, override)
        assert base["colors"]["bg"] == "#000"


class TestSampleWords:
    def test_returns_list(self):
        words = _get_sample_words()
        assert isinstance(words, list)
        assert len(words) > 0

    def test_word_structure(self):
        words = _get_sample_words()
        for w in words:
            assert "text" in w
            assert "start_ms" in w
            assert "end_ms" in w
            assert "status" in w


class TestThemeHelpers:
    def test_list_themes_returns_presets(self):
        themes = _list_themes()
        assert len(themes) >= 8
        names = [t.get("name", "") for t in themes]
        assert "Midnight Navy" in names

    def test_load_theme_midnight_navy(self):
        theme = _load_theme("midnight-navy")
        assert theme["name"] == "Midnight Navy"
        assert "colors" in theme
        assert "typography" in theme

    def test_load_theme_nonexistent_returns_empty(self):
        theme = _load_theme("does-not-exist")
        assert theme == {}
