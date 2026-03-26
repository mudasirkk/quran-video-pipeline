"""
Tests for Stage 2a: Whisper Runner (qvp/transcribe/whisper_runner.py)

Tests classification logic with known text patterns — no Whisper model
or real audio files needed. The pure classify_segment() and
classify_segments() functions are tested directly.
"""

import json
import os
from unittest.mock import MagicMock, patch

import pytest

from qvp.quran.text_utils import normalize_arabic
from qvp.transcribe.whisper_runner import (
    ClassifiedSegment,
    WordTiming,
    _text_contains_phrase,
    classify_segment,
    classify_segments,
    transcribe_segments,
)


# ─── Helpers ──────────────────────────────────────────────────────────


def make_segment(
    id: int, start_ms: int, end_ms: int, seg_type: str = "audio"
) -> dict:
    """Create a Stage 1 segment dict."""
    return {
        "id": id,
        "start_ms": start_ms,
        "end_ms": end_ms,
        "type": seg_type,
        "duration_ms": end_ms - start_ms,
    }


def make_words(texts: list[str], start_s: float = 0.0, duration_s: float = 0.5) -> list[WordTiming]:
    """Create a list of WordTiming objects with evenly spaced times."""
    words = []
    cursor = start_s
    for text in texts:
        words.append(
            WordTiming(
                word=text,
                start=cursor,
                end=cursor + duration_s,
                probability=0.95,
            )
        )
        cursor += duration_s
    return words


# ─── WordTiming dataclass tests ───────────────────────────────────────


class TestWordTiming:
    def test_to_dict(self):
        wt = WordTiming(word="بِسْمِ", start=0.0, end=0.42, probability=0.95)
        d = wt.to_dict()
        assert d == {
            "word": "بِسْمِ",
            "start": 0.0,
            "end": 0.42,
            "probability": 0.95,
        }

    def test_to_dict_rounds_values(self):
        wt = WordTiming(word="test", start=1.23456, end=2.78901, probability=0.87654)
        d = wt.to_dict()
        assert d["start"] == 1.235
        assert d["end"] == 2.789
        assert d["probability"] == 0.877


# ─── ClassifiedSegment dataclass tests ────────────────────────────────


class TestClassifiedSegment:
    def test_to_dict_minimal(self):
        cs = ClassifiedSegment(
            id=0,
            start_ms=0,
            end_ms=5000,
            type="silence",
            duration_ms=5000,
        )
        d = cs.to_dict()
        assert d == {
            "id": 0,
            "start_ms": 0,
            "end_ms": 5000,
            "type": "silence",
            "duration_ms": 5000,
            "text": "",
            "keep": False,
            "avg_probability": 0.0,
        }
        assert "words" not in d  # No words key when empty

    def test_to_dict_with_words(self):
        words = [WordTiming(word="الله", start=0.0, end=0.5, probability=0.9)]
        cs = ClassifiedSegment(
            id=1,
            start_ms=1000,
            end_ms=3000,
            type="recitation",
            duration_ms=2000,
            text="الله",
            keep=True,
            words=words,
        )
        d = cs.to_dict()
        assert d["text"] == "الله"
        assert d["keep"] is True
        assert len(d["words"]) == 1
        assert d["words"][0]["word"] == "الله"

    def test_to_dict_recitation(self):
        cs = ClassifiedSegment(
            id=2,
            start_ms=3000,
            end_ms=62000,
            type="recitation",
            duration_ms=59000,
            text="بسم الله الرحمن الرحيم",
            keep=True,
        )
        d = cs.to_dict()
        assert d["type"] == "recitation"
        assert d["keep"] is True


# ─── Arabic normalization tests ───────────────────────────────────────


class TestNormalizeArabic:
    def test_strips_tashkeel(self):
        assert normalize_arabic("بِسْمِ") == "بسم"

    def test_normalizes_alef(self):
        assert normalize_arabic("إأآٱ") == "اااا"

    def test_normalizes_taa_marbuta(self):
        assert normalize_arabic("الرحمة") == "الرحمه"

    def test_normalizes_alef_maqsura(self):
        assert normalize_arabic("على") == "علي"

    def test_collapses_whitespace(self):
        assert normalize_arabic("  الله   أكبر  ") == "الله اكبر"

    def test_empty_string(self):
        assert normalize_arabic("") == ""


class TestTextContainsPhrase:
    def test_exact_match(self):
        assert _text_contains_phrase("الله أكبر", ["الله أكبر"])

    def test_phrase_within_text(self):
        assert _text_contains_phrase("قال الله أكبر بعد", ["الله أكبر"])

    def test_no_match(self):
        assert not _text_contains_phrase("بسم الله", ["الله أكبر"])

    def test_matches_with_diacritics(self):
        assert _text_contains_phrase("ٱللَّهُ أَكْبَرُ", ["الله أكبر"])


# ─── classify_segment() unit tests ───────────────────────────────────


class TestClassifySegment:
    def test_silence_passthrough(self):
        """Silence segments pass through unchanged."""
        seg = make_segment(0, 0, 3000, "silence")
        cs = classify_segment(seg, "", [])
        assert cs.type == "silence"
        assert cs.keep is False
        assert cs.text == ""

    def test_empty_transcription_becomes_silence(self):
        """Audio segment with no detected text becomes silence."""
        seg = make_segment(1, 3000, 6000, "audio")
        cs = classify_segment(seg, "", [])
        assert cs.type == "silence"
        assert cs.keep is False

    def test_whitespace_only_becomes_silence(self):
        """Audio segment with whitespace-only text becomes silence."""
        seg = make_segment(1, 3000, 6000, "audio")
        cs = classify_segment(seg, "   \n  ", [])
        assert cs.type == "silence"
        assert cs.keep is False

    def test_takbeer_short_segment(self):
        """Short segment with takbeer text is classified as takbeer."""
        seg = make_segment(1, 0, 1500, "audio")  # 1.5s — under threshold
        cs = classify_segment(seg, "الله أكبر", [])
        assert cs.type == "takbeer"
        assert cs.keep is False

    def test_takbeer_with_diacritics(self):
        """Takbeer with full tashkeel is still detected."""
        seg = make_segment(1, 0, 1200, "audio")
        cs = classify_segment(seg, "ٱللَّهُ أَكْبَرُ", [])
        assert cs.type == "takbeer"
        assert cs.keep is False

    def test_takbeer_too_long_becomes_recitation(self):
        """Long segment with takbeer text is NOT classified as takbeer."""
        seg = make_segment(1, 0, 5000, "audio")  # 5s — over threshold
        cs = classify_segment(seg, "الله أكبر", [])
        assert cs.type == "recitation"
        assert cs.keep is True

    def test_ameen_classification(self):
        """Ameen phrase is detected."""
        seg = make_segment(1, 0, 2000, "audio")
        cs = classify_segment(seg, "آمين", [])
        assert cs.type == "ameen"
        assert cs.keep is False

    def test_tashahhud_classification(self):
        """Tashahhud phrases are detected."""
        seg = make_segment(1, 0, 30000, "audio")
        cs = classify_segment(seg, "التحيات لله والصلوات والطيبات السلام عليك أيها النبي", [])
        assert cs.type == "tashahhud"
        assert cs.keep is False

    def test_recitation_default(self):
        """Unrecognized Arabic text defaults to recitation."""
        seg = make_segment(2, 3000, 62000, "audio")
        words = make_words(["بسم", "الله", "الرحمن", "الرحيم"], start_s=3.0)
        cs = classify_segment(seg, "بسم الله الرحمن الرحيم", words)
        assert cs.type == "recitation"
        assert cs.keep is True
        assert len(cs.words) == 4

    def test_recitation_preserves_text(self):
        """Classified recitation segment preserves the transcribed text."""
        seg = make_segment(0, 0, 10000, "audio")
        text = "ذلك الكتاب لا ريب فيه"
        cs = classify_segment(seg, text, [])
        assert cs.text == text

    def test_segment_ids_preserved(self):
        """Segment ID from Stage 1 is preserved."""
        seg = make_segment(42, 100000, 150000, "audio")
        cs = classify_segment(seg, "بسم الله", [])
        assert cs.id == 42

    def test_timing_preserved(self):
        """Start/end times from Stage 1 are preserved."""
        seg = make_segment(0, 5000, 15000, "audio")
        cs = classify_segment(seg, "بسم الله", [])
        assert cs.start_ms == 5000
        assert cs.end_ms == 15000
        assert cs.duration_ms == 10000


# ─── classify_segments() unit tests ──────────────────────────────────


class TestClassifySegments:
    def test_empty_input(self):
        """Empty segments list returns empty result."""
        result = classify_segments([], [])
        assert result == []

    def test_silence_only(self):
        """All-silence input produces all-silence output."""
        segments = [make_segment(0, 0, 3000, "silence")]
        result = classify_segments(segments, [])
        assert len(result) == 1
        assert result[0].type == "silence"

    def test_mixed_segments(self):
        """Mix of audio and silence segments are classified correctly."""
        segments = [
            make_segment(0, 0, 1500, "audio"),      # takbeer
            make_segment(1, 1500, 4500, "silence"),  # silence
            make_segment(2, 4500, 60000, "audio"),   # recitation
        ]
        transcriptions = [
            ("الله أكبر", []),
            ("بسم الله الرحمن الرحيم الحمد لله رب العالمين", make_words(["بسم", "الله"])),
        ]

        result = classify_segments(segments, transcriptions)

        assert len(result) == 3
        assert result[0].type == "takbeer"
        assert result[1].type == "silence"
        assert result[2].type == "recitation"

    def test_sequential_ids_reassigned(self):
        """IDs are reassigned sequentially starting from 0."""
        segments = [
            make_segment(5, 0, 1000, "audio"),
            make_segment(10, 1000, 3000, "silence"),
            make_segment(15, 3000, 10000, "audio"),
        ]
        transcriptions = [
            ("الله أكبر", []),
            ("بسم الله", []),
        ]

        result = classify_segments(segments, transcriptions)

        assert result[0].id == 0
        assert result[1].id == 1
        assert result[2].id == 2

    def test_transcription_order_matches_audio_segments(self):
        """Transcriptions are consumed in order, skipping silence segments."""
        segments = [
            make_segment(0, 0, 5000, "silence"),
            make_segment(1, 5000, 7000, "audio"),   # 2s — short enough for takbeer
            make_segment(2, 7000, 12000, "silence"),
            make_segment(3, 12000, 20000, "audio"),  # 8s — long enough for recitation
        ]
        transcriptions = [
            ("الله أكبر", []),     # maps to segment 1
            ("بسم الله", []),       # maps to segment 3
        ]

        result = classify_segments(segments, transcriptions)

        assert result[0].type == "silence"  # seg 0
        assert result[1].type == "takbeer"  # seg 1 → first transcription
        assert result[2].type == "silence"  # seg 2
        assert result[3].type == "recitation"  # seg 3 → second transcription

    def test_realistic_taraweeh_pattern(self):
        """Simulates a realistic Taraweeh pattern with mixed segment types."""
        segments = [
            make_segment(0, 0, 1200, "audio"),        # opening takbeer
            make_segment(1, 1200, 3000, "silence"),    # standing silence
            make_segment(2, 3000, 62000, "audio"),     # recitation
            make_segment(3, 62000, 65000, "silence"),  # pause
            make_segment(4, 65000, 66200, "audio"),    # takbeer for rukoo
            make_segment(5, 66200, 75000, "silence"),  # rukoo
        ]

        transcriptions = [
            ("الله أكبر", []),                            # takbeer
            ("بسم الله الرحمن الرحيم الحمد لله رب العالمين", make_words(["بسم", "الله", "الرحمن"])),
            ("الله أكبر", []),                            # takbeer
        ]

        result = classify_segments(segments, transcriptions)

        assert len(result) == 6
        assert result[0].type == "takbeer"
        assert result[0].keep is False
        assert result[1].type == "silence"
        assert result[2].type == "recitation"
        assert result[2].keep is True
        assert len(result[2].words) == 3
        assert result[3].type == "silence"
        assert result[4].type == "takbeer"
        assert result[5].type == "silence"


# ─── transcribe_segments() integration tests ─────────────────────────


class TestTranscribeSegments:
    def _make_mock_model(self, transcription_results):
        """
        Create a mock WhisperModel that returns predefined results.

        transcription_results: list of (text, [(word, start, end, prob), ...])
        """
        model = MagicMock()
        call_count = [0]

        def mock_transcribe(audio_path, **kwargs):
            idx = call_count[0]
            call_count[0] += 1
            text, word_data = transcription_results[idx]

            mock_seg = MagicMock()
            mock_seg.text = text
            mock_words = []
            for w_text, w_start, w_end, w_prob in word_data:
                mw = MagicMock()
                mw.word = w_text
                mw.start = w_start
                mw.end = w_end
                mw.probability = w_prob
                mock_words.append(mw)
            mock_seg.words = mock_words

            info = MagicMock()
            return iter([mock_seg]), info

        model.transcribe = mock_transcribe
        return model

    @patch("qvp.transcribe.whisper_runner._load_model")
    def test_full_pipeline(self, mock_load_model, tmp_path):
        """Integration test: config → transcribe → classify → save JSON."""
        import math
        import struct

        from pydub import AudioSegment

        # Build synthetic audio: tone → silence → tone
        sample_rate = 44100
        def make_tone_raw(duration_ms, freq=440, volume_dbfs=-10):
            num_samples = int(sample_rate * duration_ms / 1000)
            scale = 10 ** (volume_dbfs / 20) * 32767
            raw = struct.pack(
                "<" + "h" * num_samples,
                *[int(math.sin(2 * math.pi * freq * i / sample_rate) * scale) for i in range(num_samples)],
            )
            return AudioSegment(data=raw, sample_width=2, frame_rate=sample_rate, channels=1)

        audio = make_tone_raw(2000) + AudioSegment.silent(duration=1500, frame_rate=44100) + make_tone_raw(3000)
        wav_path = str(tmp_path / "test.wav")
        audio.export(wav_path, format="wav")

        # Set up mock model
        mock_model = self._make_mock_model([
            ("الله أكبر", [("الله", 0.0, 0.5, 0.95), ("أكبر", 0.5, 1.0, 0.90)]),
            ("بسم الله الرحمن الرحيم", [
                ("بسم", 0.0, 0.4, 0.92),
                ("الله", 0.4, 0.8, 0.88),
                ("الرحمن", 0.8, 1.5, 0.91),
                ("الرحيم", 1.5, 2.0, 0.89),
            ]),
        ])
        mock_load_model.return_value = mock_model

        segments = [
            {"id": 0, "start_ms": 0, "end_ms": 2000, "type": "audio", "duration_ms": 2000},
            {"id": 1, "start_ms": 2000, "end_ms": 3500, "type": "silence", "duration_ms": 1500},
            {"id": 2, "start_ms": 3500, "end_ms": 6500, "type": "audio", "duration_ms": 3000},
        ]

        output_dir = str(tmp_path / "output")
        config = {
            "input_audio": wav_path,
            "whisper": {"language": "ar"},
            "output": {"directory": output_dir},
        }

        result = transcribe_segments(config, segments)

        # Returns list of dicts
        assert isinstance(result, list)
        assert len(result) == 3

        # Check types
        assert result[0]["type"] == "takbeer"
        assert result[1]["type"] == "silence"
        assert result[2]["type"] == "recitation"

        # Check required keys
        for seg in result:
            assert "id" in seg
            assert "start_ms" in seg
            assert "end_ms" in seg
            assert "type" in seg
            assert "duration_ms" in seg
            assert "text" in seg
            assert "keep" in seg

        # Recitation should have words with absolute timestamps
        assert "words" in result[2]
        assert len(result[2]["words"]) == 4
        # Words should be offset by segment start (3500ms = 3.5s)
        first_word = result[2]["words"][0]
        assert first_word["start"] == pytest.approx(3.5, abs=0.01)

        # JSON was saved
        json_path = os.path.join(output_dir, "classified_segments.json")
        assert os.path.exists(json_path)
        with open(json_path, "r", encoding="utf-8") as f:
            saved = json.load(f)
        assert saved == result

    @patch("qvp.transcribe.whisper_runner._load_model")
    def test_output_dir_created(self, mock_load_model, tmp_path):
        """Output directory is created if it doesn't exist."""
        import math
        import struct

        from pydub import AudioSegment

        sample_rate = 44100
        num_samples = int(sample_rate * 1)
        scale = 10 ** (-10 / 20) * 32767
        raw = struct.pack(
            "<" + "h" * num_samples,
            *[int(math.sin(2 * math.pi * 440 * i / sample_rate) * scale) for i in range(num_samples)],
        )
        audio = AudioSegment(data=raw, sample_width=2, frame_rate=sample_rate, channels=1)
        wav_path = str(tmp_path / "test.wav")
        audio.export(wav_path, format="wav")

        mock_model = self._make_mock_model([
            ("بسم الله", [("بسم", 0.0, 0.3, 0.9), ("الله", 0.3, 0.6, 0.9)]),
        ])
        mock_load_model.return_value = mock_model

        segments = [{"id": 0, "start_ms": 0, "end_ms": 1000, "type": "audio", "duration_ms": 1000}]
        nested_dir = str(tmp_path / "deeply" / "nested" / "output")
        config = {
            "input_audio": wav_path,
            "whisper": {"language": "ar"},
            "output": {"directory": nested_dir},
        }

        transcribe_segments(config, segments)
        assert os.path.exists(os.path.join(nested_dir, "classified_segments.json"))

    @patch("qvp.transcribe.whisper_runner._load_model")
    def test_default_whisper_params(self, mock_load_model, tmp_path):
        """Config without whisper section uses defaults."""
        import math
        import struct

        from pydub import AudioSegment

        sample_rate = 44100
        num_samples = int(sample_rate * 1)
        scale = 10 ** (-10 / 20) * 32767
        raw = struct.pack(
            "<" + "h" * num_samples,
            *[int(math.sin(2 * math.pi * 440 * i / sample_rate) * scale) for i in range(num_samples)],
        )
        audio = AudioSegment(data=raw, sample_width=2, frame_rate=sample_rate, channels=1)
        wav_path = str(tmp_path / "test.wav")
        audio.export(wav_path, format="wav")

        mock_model = self._make_mock_model([
            ("الله أكبر", [("الله", 0.0, 0.5, 0.95), ("أكبر", 0.5, 1.0, 0.90)]),
        ])
        mock_load_model.return_value = mock_model

        segments = [{"id": 0, "start_ms": 0, "end_ms": 1000, "type": "audio", "duration_ms": 1000}]
        config = {
            "input_audio": wav_path,
            "output": {"directory": str(tmp_path / "out")},
        }

        result = transcribe_segments(config, segments)
        assert len(result) == 1

    @patch("qvp.transcribe.whisper_runner._load_model")
    def test_json_is_valid(self, mock_load_model, tmp_path):
        """Saved JSON is valid and re-parseable with correct types."""
        import math
        import struct

        from pydub import AudioSegment

        sample_rate = 44100
        num_samples = int(sample_rate * 2)
        scale = 10 ** (-10 / 20) * 32767
        raw = struct.pack(
            "<" + "h" * num_samples,
            *[int(math.sin(2 * math.pi * 440 * i / sample_rate) * scale) for i in range(num_samples)],
        )
        audio = AudioSegment(data=raw, sample_width=2, frame_rate=sample_rate, channels=1)
        wav_path = str(tmp_path / "test.wav")
        audio.export(wav_path, format="wav")

        mock_model = self._make_mock_model([
            ("بسم الله", [("بسم", 0.0, 0.3, 0.9), ("الله", 0.3, 0.8, 0.85)]),
        ])
        mock_load_model.return_value = mock_model

        segments = [{"id": 0, "start_ms": 0, "end_ms": 2000, "type": "audio", "duration_ms": 2000}]
        config = {
            "input_audio": wav_path,
            "whisper": {"language": "ar"},
            "output": {"directory": str(tmp_path / "out")},
        }

        transcribe_segments(config, segments)

        json_path = os.path.join(str(tmp_path / "out"), "classified_segments.json")
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        for seg in data:
            assert isinstance(seg["id"], int)
            assert isinstance(seg["start_ms"], int)
            assert isinstance(seg["end_ms"], int)
            assert isinstance(seg["type"], str)
            assert isinstance(seg["duration_ms"], int)
            assert isinstance(seg["text"], str)
            assert isinstance(seg["keep"], bool)
            assert seg["type"] in ("recitation", "takbeer", "tashahhud", "dua", "silence", "ameen", "uncertain", "speech", "prayer_movement")
            assert seg["end_ms"] > seg["start_ms"]
            assert seg["duration_ms"] == seg["end_ms"] - seg["start_ms"]
