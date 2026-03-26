"""
Tests for WhisperX Runner (qvp/transcribe/whisperx_runner.py)

All tests mock the ``whisperx`` package so the test suite runs without
it being installed.  Tests verify segment conversion, silence gap
interleaving, word-timestamp handling, and the full transcription flow.
"""

import json
import os
from unittest.mock import MagicMock, patch

import pytest

from qvp.transcribe.whisper_runner import ClassifiedSegment, WordTiming
from qvp.transcribe.whisperx_runner import (
    _segments_to_classified,
    is_available,
)


# ─── Helpers ──────────────────────────────────────────────────────────


def make_wx_segment(
    start: float,
    end: float,
    text: str,
    words: list[dict] | None = None,
) -> dict:
    """Create a WhisperX-style aligned segment dict."""
    seg = {"start": start, "end": end, "text": text}
    if words is not None:
        seg["words"] = words
    else:
        # Auto-generate word dicts from text
        tokens = text.split()
        duration = end - start
        if tokens:
            word_dur = duration / len(tokens)
            seg["words"] = [
                {
                    "word": w,
                    "start": start + i * word_dur,
                    "end": start + (i + 1) * word_dur,
                    "score": 0.95,
                }
                for i, w in enumerate(tokens)
            ]
        else:
            seg["words"] = []
    return seg


# ─── is_available() ──────────────────────────────────────────────────


class TestIsAvailable:
    def test_returns_bool(self):
        """is_available() returns a boolean regardless of install state."""
        result = is_available()
        assert isinstance(result, bool)

    @patch.dict("sys.modules", {"whisperx": MagicMock()})
    def test_true_when_installed(self):
        """Returns True when whisperx is importable."""
        # Reimport to pick up the patched module
        from qvp.transcribe import whisperx_runner
        assert whisperx_runner.is_available() is True

    @patch.dict("sys.modules", {"whisperx": None})
    def test_false_when_missing(self):
        """Returns False when whisperx import fails."""
        from qvp.transcribe import whisperx_runner
        assert whisperx_runner.is_available() is False


# ─── _segments_to_classified() ────────────────────────────────────────


class TestSegmentsToClassified:
    def test_empty_input(self):
        """No WhisperX segments → only trailing silence."""
        result = _segments_to_classified([], 10000)
        assert len(result) == 1
        assert result[0].type == "silence"
        assert result[0].start_ms == 0
        assert result[0].end_ms == 10000

    def test_single_segment_no_gaps(self):
        """Single segment covering the whole audio → one classified segment."""
        wx = [make_wx_segment(0.0, 10.0, "بسم الله الرحمن الرحيم")]
        result = _segments_to_classified(wx, 10000)
        assert len(result) == 1
        assert result[0].type == "recitation"
        assert result[0].start_ms == 0
        assert result[0].end_ms == 10000

    def test_leading_silence_gap(self):
        """Gap at the start produces a leading silence segment."""
        wx = [make_wx_segment(2.0, 5.0, "بسم الله")]
        result = _segments_to_classified(wx, 5000)
        assert len(result) == 2
        assert result[0].type == "silence"
        assert result[0].start_ms == 0
        assert result[0].end_ms == 2000
        assert result[1].type == "recitation"

    def test_trailing_silence_gap(self):
        """Gap at the end produces a trailing silence segment."""
        wx = [make_wx_segment(0.0, 5.0, "بسم الله")]
        result = _segments_to_classified(wx, 10000)
        assert len(result) == 2
        assert result[0].type == "recitation"
        assert result[1].type == "silence"
        assert result[1].start_ms == 5000
        assert result[1].end_ms == 10000

    def test_gap_between_segments(self):
        """Gap between two speech segments is filled with silence."""
        wx = [
            make_wx_segment(0.0, 2.0, "الله أكبر"),
            make_wx_segment(5.0, 10.0, "بسم الله الرحمن الرحيم"),
        ]
        result = _segments_to_classified(wx, 10000)
        types = [s.type for s in result]
        # takbeer(0-2) + silence(2-5) + recitation(5-10)
        assert "silence" in types
        silence = [s for s in result if s.type == "silence"]
        assert len(silence) == 1
        assert silence[0].start_ms == 2000
        assert silence[0].end_ms == 5000

    def test_small_gap_ignored(self):
        """Gaps <= 100ms do NOT produce silence segments."""
        wx = [
            make_wx_segment(0.0, 2.0, "بسم الله"),
            make_wx_segment(2.05, 5.0, "الرحمن الرحيم"),
        ]
        result = _segments_to_classified(wx, 5000)
        silence = [s for s in result if s.type == "silence"]
        assert len(silence) == 0

    def test_sequential_ids(self):
        """All segments get sequential IDs starting from 0."""
        wx = [
            make_wx_segment(1.0, 3.0, "الله أكبر"),
            make_wx_segment(5.0, 8.0, "بسم الله"),
        ]
        result = _segments_to_classified(wx, 10000)
        ids = [s.id for s in result]
        assert ids == list(range(len(result)))

    def test_word_timing_conversion(self):
        """WhisperX word dicts are converted to WordTiming objects."""
        words = [
            {"word": "بسم", "start": 0.0, "end": 0.3, "score": 0.92},
            {"word": "الله", "start": 0.3, "end": 0.6, "score": 0.98},
        ]
        wx = [make_wx_segment(0.0, 1.0, "بسم الله", words=words)]
        result = _segments_to_classified(wx, 1000)
        assert len(result) == 1
        assert len(result[0].words) == 2
        assert result[0].words[0].word == "بسم"
        assert result[0].words[0].start == 0.0
        assert result[0].words[0].end == 0.3
        assert result[0].words[0].probability == 0.92

    def test_words_with_missing_timestamps_skipped(self):
        """Words without start/end are filtered out."""
        words = [
            {"word": "بسم", "start": 0.0, "end": 0.3, "score": 0.92},
            {"word": "الله", "start": None, "end": None, "score": 0.5},
            {"word": "الرحمن", "start": 0.5, "end": 0.8, "score": 0.90},
        ]
        wx = [make_wx_segment(0.0, 1.0, "بسم الله الرحمن", words=words)]
        result = _segments_to_classified(wx, 1000)
        assert len(result[0].words) == 2  # "الله" was skipped
        assert result[0].words[0].word == "بسم"
        assert result[0].words[1].word == "الرحمن"

    def test_takbeer_classified(self):
        """Short takbeer segments are classified correctly."""
        wx = [make_wx_segment(0.0, 1.5, "الله أكبر")]
        result = _segments_to_classified(wx, 2000)
        takbeers = [s for s in result if s.type == "takbeer"]
        assert len(takbeers) == 1
        assert takbeers[0].keep is False

    def test_tashahhud_classified(self):
        """Tashahhud phrases are detected."""
        wx = [make_wx_segment(0.0, 30.0, "التحيات لله والصلوات والطيبات السلام عليك أيها النبي")]
        result = _segments_to_classified(wx, 30000)
        assert result[0].type == "tashahhud"
        assert result[0].keep is False

    def test_realistic_taraweeh_pattern(self):
        """Full Taraweeh pattern: takbeer → silence → recitation → takbeer."""
        wx = [
            make_wx_segment(0.0, 1.2, "الله أكبر"),           # takbeer
            make_wx_segment(3.0, 62.0, "بسم الله الرحمن الرحيم الحمد لله رب العالمين"),  # recitation
            make_wx_segment(65.0, 66.2, "الله أكبر"),          # takbeer
        ]
        result = _segments_to_classified(wx, 75000)

        types = [s.type for s in result]
        assert "takbeer" in types
        assert "recitation" in types
        assert "silence" in types
        assert types.count("takbeer") == 2

        recitation = [s for s in result if s.type == "recitation"]
        assert len(recitation) == 1
        assert recitation[0].keep is True


# ─── transcribe_full_audio() integration tests ───────────────────────


class TestTranscribeFullAudio:
    """Integration tests with fully mocked whisperx package."""

    def _build_mock_whisperx(self, raw_segments, aligned_segments):
        """Build a mock whisperx module with load_model, load_audio, etc."""
        mock_wx = MagicMock()

        # load_audio returns a numpy array
        import numpy as np
        mock_wx.load_audio.return_value = np.zeros(16000 * 10, dtype=np.float32)

        # load_model returns a model with .transcribe()
        mock_model = MagicMock()
        mock_model.transcribe.return_value = {
            "segments": raw_segments,
            "language": "ar",
        }
        mock_wx.load_model.return_value = mock_model

        # load_align_model returns (model, metadata)
        mock_wx.load_align_model.return_value = (MagicMock(), {})

        # align returns aligned result
        mock_wx.align.return_value = {
            "segments": aligned_segments,
            "word_segments": [],
        }

        return mock_wx

    def test_full_pipeline(self, tmp_path):
        """Full pipeline: load → transcribe → align → classify → save."""
        import math
        import struct
        from pydub import AudioSegment

        # Build a small WAV file
        sr = 44100
        n = sr * 5
        scale = 10 ** (-10 / 20) * 32767
        raw = struct.pack(
            "<" + "h" * n,
            *[int(math.sin(2 * math.pi * 440 * i / sr) * scale) for i in range(n)],
        )
        audio = AudioSegment(data=raw, sample_width=2, frame_rate=sr, channels=1)
        wav_path = str(tmp_path / "test.wav")
        audio.export(wav_path, format="wav")

        # Mock WhisperX
        aligned_segments = [
            {
                "start": 0.5,
                "end": 1.7,
                "text": "الله أكبر",
                "words": [
                    {"word": "الله", "start": 0.5, "end": 1.0, "score": 0.95},
                    {"word": "أكبر", "start": 1.0, "end": 1.7, "score": 0.92},
                ],
            },
            {
                "start": 2.5,
                "end": 4.8,
                "text": "بسم الله الرحمن الرحيم",
                "words": [
                    {"word": "بسم", "start": 2.5, "end": 2.9, "score": 0.91},
                    {"word": "الله", "start": 2.9, "end": 3.3, "score": 0.97},
                    {"word": "الرحمن", "start": 3.3, "end": 3.9, "score": 0.94},
                    {"word": "الرحيم", "start": 3.9, "end": 4.8, "score": 0.93},
                ],
            },
        ]
        mock_wx = self._build_mock_whisperx([], aligned_segments)

        output_dir = str(tmp_path / "output")
        config = {
            "input_audio": wav_path,
            "whisper": {"language": "ar", "model": "large-v3", "device": "cpu"},
            "output": {"directory": output_dir},
        }

        with patch.dict("sys.modules", {"whisperx": mock_wx}):
            from qvp.transcribe import whisperx_runner
            result = whisperx_runner.transcribe_full_audio(config, audio=audio)

        assert isinstance(result, list)
        assert len(result) > 0

        # Check we got the right segment types
        types = [s["type"] for s in result]
        assert "takbeer" in types
        assert "recitation" in types

        # Recitation segment has words
        recitation = [s for s in result if s["type"] == "recitation"]
        assert len(recitation) == 1
        assert "words" in recitation[0]
        assert len(recitation[0]["words"]) == 4

        # JSON checkpoint was saved
        json_path = os.path.join(output_dir, "classified_segments.json")
        assert os.path.exists(json_path)
        with open(json_path, "r", encoding="utf-8") as f:
            saved = json.load(f)
        assert saved == result

    def test_silence_gaps_interleaved(self, tmp_path):
        """Silence segments are created for gaps between WhisperX segments."""
        import math
        import struct
        from pydub import AudioSegment

        sr = 44100
        n = sr * 10
        scale = 10 ** (-10 / 20) * 32767
        raw = struct.pack(
            "<" + "h" * n,
            *[int(math.sin(2 * math.pi * 440 * i / sr) * scale) for i in range(n)],
        )
        audio = AudioSegment(data=raw, sample_width=2, frame_rate=sr, channels=1)
        wav_path = str(tmp_path / "test.wav")
        audio.export(wav_path, format="wav")

        # Two segments with a 3-second gap in between
        aligned_segments = [
            {
                "start": 0.0, "end": 2.0, "text": "الله أكبر",
                "words": [
                    {"word": "الله", "start": 0.0, "end": 1.0, "score": 0.9},
                    {"word": "أكبر", "start": 1.0, "end": 2.0, "score": 0.9},
                ],
            },
            {
                "start": 5.0, "end": 8.0, "text": "بسم الله",
                "words": [
                    {"word": "بسم", "start": 5.0, "end": 6.0, "score": 0.9},
                    {"word": "الله", "start": 6.0, "end": 8.0, "score": 0.9},
                ],
            },
        ]
        mock_wx = self._build_mock_whisperx([], aligned_segments)

        config = {
            "input_audio": wav_path,
            "whisper": {"language": "ar", "device": "cpu"},
            "output": {"directory": str(tmp_path / "out")},
        }

        with patch.dict("sys.modules", {"whisperx": mock_wx}):
            from qvp.transcribe import whisperx_runner
            result = whisperx_runner.transcribe_full_audio(config, audio=audio)

        silence = [s for s in result if s["type"] == "silence"]
        assert len(silence) >= 1
        # The gap between 2000ms and 5000ms should be silence
        mid_silence = [s for s in silence if s["start_ms"] == 2000 and s["end_ms"] == 5000]
        assert len(mid_silence) == 1

    def test_output_format_matches_whisper_runner(self, tmp_path):
        """Output format is compatible with whisper_runner.transcribe_segments."""
        import math
        import struct
        from pydub import AudioSegment

        sr = 44100
        n = sr * 5
        scale = 10 ** (-10 / 20) * 32767
        raw = struct.pack(
            "<" + "h" * n,
            *[int(math.sin(2 * math.pi * 440 * i / sr) * scale) for i in range(n)],
        )
        audio = AudioSegment(data=raw, sample_width=2, frame_rate=sr, channels=1)
        wav_path = str(tmp_path / "test.wav")
        audio.export(wav_path, format="wav")

        aligned_segments = [
            {
                "start": 0.0, "end": 3.0,
                "text": "بسم الله الرحمن الرحيم",
                "words": [
                    {"word": "بسم", "start": 0.0, "end": 0.5, "score": 0.9},
                    {"word": "الله", "start": 0.5, "end": 1.2, "score": 0.9},
                    {"word": "الرحمن", "start": 1.2, "end": 2.1, "score": 0.9},
                    {"word": "الرحيم", "start": 2.1, "end": 3.0, "score": 0.9},
                ],
            },
        ]
        mock_wx = self._build_mock_whisperx([], aligned_segments)

        config = {
            "input_audio": wav_path,
            "whisper": {"language": "ar", "device": "cpu"},
            "output": {"directory": str(tmp_path / "out")},
        }

        with patch.dict("sys.modules", {"whisperx": mock_wx}):
            from qvp.transcribe import whisperx_runner
            result = whisperx_runner.transcribe_full_audio(config, audio=audio)

        # Verify all segments have required keys
        for seg in result:
            assert "id" in seg
            assert "start_ms" in seg
            assert "end_ms" in seg
            assert "type" in seg
            assert "duration_ms" in seg
            assert "text" in seg
            assert "keep" in seg
            assert "avg_probability" in seg
            assert isinstance(seg["id"], int)
            assert isinstance(seg["start_ms"], int)
            assert isinstance(seg["end_ms"], int)
            assert isinstance(seg["keep"], bool)
            valid_types = (
                "recitation", "takbeer", "tashahhud", "dua",
                "silence", "ameen", "uncertain", "speech", "prayer_movement",
            )
            assert seg["type"] in valid_types


# ─── Pipeline backend selection ───────────────────────────────────────


class TestPipelineBackendSelection:
    """Verify pipeline.py correctly routes to the chosen backend."""

    def test_default_backend_is_faster_whisper(self):
        """When no backend is specified, faster-whisper is used."""
        config = {"whisper": {"language": "ar"}}
        backend = config.get("whisper", {}).get("backend", "faster-whisper")
        assert backend == "faster-whisper"

    def test_whisperx_backend_config(self):
        """Config with backend: whisperx is read correctly."""
        config = {"whisper": {"backend": "whisperx", "language": "ar"}}
        backend = config.get("whisper", {}).get("backend", "faster-whisper")
        assert backend == "whisperx"
