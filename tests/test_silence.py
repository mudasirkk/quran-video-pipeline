"""
Tests for Stage 1: Silence Detection (qvp/audio/silence.py)

Uses synthetic audio built with pydub to test silence detection
with known patterns — no real audio files or ffmpeg needed.
"""

import json
import math
import os
import struct

import pytest
from pydub import AudioSegment

from qvp.audio.silence import Segment, detect_silence, find_segments


# ─── Helpers ──────────────────────────────────────────────────────────


def make_tone(duration_ms: int, freq: int = 440, volume_dbfs: float = -10) -> AudioSegment:
    """Generate a sine wave tone at the given frequency and volume."""
    sample_rate = 44100
    num_samples = int(sample_rate * duration_ms / 1000)

    scale = 10 ** (volume_dbfs / 20) * 32767
    raw = struct.pack(
        "<" + "h" * num_samples,
        *[int(math.sin(2 * math.pi * freq * i / sample_rate) * scale) for i in range(num_samples)],
    )

    seg = AudioSegment(
        data=raw,
        sample_width=2,
        frame_rate=sample_rate,
        channels=1,
    )
    return seg


def make_silence(duration_ms: int) -> AudioSegment:
    """Generate pure digital silence."""
    return AudioSegment.silent(duration=duration_ms, frame_rate=44100)


def build_audio(*parts: AudioSegment) -> AudioSegment:
    """Concatenate audio parts sequentially."""
    result = parts[0]
    for part in parts[1:]:
        result = result + part
    return result


def save_wav(audio: AudioSegment, path: str):
    """Export an AudioSegment as a WAV file."""
    audio.export(path, format="wav")


# ─── Segment dataclass tests ─────────────────────────────────────────


class TestSegment:
    def test_to_dict(self):
        seg = Segment(id=0, start_ms=0, end_ms=5000, type="audio", duration_ms=5000)
        d = seg.to_dict()
        assert d == {
            "id": 0,
            "start_ms": 0,
            "end_ms": 5000,
            "type": "audio",
            "duration_ms": 5000,
        }

    def test_to_dict_silence(self):
        seg = Segment(id=3, start_ms=1000, end_ms=3000, type="silence", duration_ms=2000)
        d = seg.to_dict()
        assert d["type"] == "silence"
        assert d["duration_ms"] == 2000


# ─── find_segments() unit tests ──────────────────────────────────────


class TestFindSegments:
    def test_empty_audio(self):
        """Empty audio returns no segments."""
        audio = AudioSegment.empty()
        segments = find_segments(audio)
        assert segments == []

    def test_pure_silence(self):
        """All-silent audio returns one silence segment."""
        audio = make_silence(3000)
        segments = find_segments(audio, min_silence_duration_ms=500)
        assert len(segments) == 1
        assert segments[0].type == "silence"
        assert segments[0].start_ms == 0

    def test_pure_audio(self):
        """Continuous tone with no silence returns one audio segment."""
        audio = make_tone(5000, volume_dbfs=-10)
        segments = find_segments(audio, threshold_dbfs=-40, min_silence_duration_ms=500)
        assert len(segments) == 1
        assert segments[0].type == "audio"
        assert segments[0].start_ms == 0
        assert segments[0].duration_ms == pytest.approx(5000, abs=50)

    def test_tone_silence_tone(self):
        """Classic pattern: audio → silence → audio."""
        audio = build_audio(
            make_tone(2000, volume_dbfs=-10),
            make_silence(1500),
            make_tone(2000, volume_dbfs=-10),
        )
        segments = find_segments(
            audio,
            threshold_dbfs=-40,
            min_silence_duration_ms=800,
            min_segment_duration_ms=500,
        )
        assert len(segments) == 3
        assert segments[0].type == "audio"
        assert segments[1].type == "silence"
        assert segments[2].type == "audio"

    def test_multiple_silence_gaps(self):
        """Multiple audio segments separated by silence gaps."""
        audio = build_audio(
            make_tone(3000, volume_dbfs=-10),
            make_silence(1000),
            make_tone(2000, volume_dbfs=-10),
            make_silence(1200),
            make_tone(4000, volume_dbfs=-10),
        )
        segments = find_segments(
            audio,
            threshold_dbfs=-40,
            min_silence_duration_ms=800,
        )
        assert len(segments) == 5
        types = [s.type for s in segments]
        assert types == ["audio", "silence", "audio", "silence", "audio"]

    def test_short_silence_not_detected(self):
        """Silence shorter than min_silence_duration_ms is treated as audio."""
        audio = build_audio(
            make_tone(2000, volume_dbfs=-10),
            make_silence(300),  # Too short to be a gap
            make_tone(2000, volume_dbfs=-10),
        )
        segments = find_segments(
            audio,
            threshold_dbfs=-40,
            min_silence_duration_ms=800,
        )
        # Should be one continuous audio segment (short silence ignored)
        assert len(segments) == 1
        assert segments[0].type == "audio"

    def test_short_audio_segment_filtered(self):
        """Audio segments shorter than min_segment_duration_ms become silence."""
        audio = build_audio(
            make_silence(1000),
            make_tone(200, volume_dbfs=-10),  # Too short
            make_silence(1000),
        )
        segments = find_segments(
            audio,
            threshold_dbfs=-40,
            min_silence_duration_ms=800,
            min_segment_duration_ms=500,
        )
        # Short audio merged into surrounding silence
        assert len(segments) == 1
        assert segments[0].type == "silence"

    def test_segments_are_contiguous(self):
        """Segments should cover the entire audio without gaps or overlaps."""
        audio = build_audio(
            make_tone(3000, volume_dbfs=-10),
            make_silence(1500),
            make_tone(2000, volume_dbfs=-10),
            make_silence(2000),
            make_tone(1000, volume_dbfs=-10),
        )
        segments = find_segments(
            audio,
            threshold_dbfs=-40,
            min_silence_duration_ms=800,
        )
        # First segment starts at 0
        assert segments[0].start_ms == 0

        # Each segment starts where the previous ended
        for i in range(1, len(segments)):
            assert segments[i].start_ms == segments[i - 1].end_ms, (
                f"Gap between segment {i - 1} and {i}: "
                f"{segments[i - 1].end_ms} vs {segments[i].start_ms}"
            )

        # Last segment ends at total duration
        total_ms = len(audio)
        assert segments[-1].end_ms == total_ms

    def test_sequential_ids(self):
        """Segment IDs are sequential starting from 0."""
        audio = build_audio(
            make_tone(2000, volume_dbfs=-10),
            make_silence(1000),
            make_tone(2000, volume_dbfs=-10),
        )
        segments = find_segments(audio, threshold_dbfs=-40, min_silence_duration_ms=800)
        for i, seg in enumerate(segments):
            assert seg.id == i

    def test_duration_matches_bounds(self):
        """duration_ms == end_ms - start_ms for every segment."""
        audio = build_audio(
            make_tone(3000, volume_dbfs=-10),
            make_silence(1500),
            make_tone(2000, volume_dbfs=-10),
        )
        segments = find_segments(audio, threshold_dbfs=-40, min_silence_duration_ms=800)
        for seg in segments:
            assert seg.duration_ms == seg.end_ms - seg.start_ms

    def test_threshold_sensitivity(self):
        """Lower threshold detects quieter sounds as audio, not silence."""
        # Quiet tone that sits between two thresholds
        quiet_tone = make_tone(3000, volume_dbfs=-35)

        # At -30 dBFS threshold, this tone IS silence
        segs_strict = find_segments(quiet_tone, threshold_dbfs=-30, min_silence_duration_ms=500)
        assert segs_strict[0].type == "silence"

        # At -45 dBFS threshold, this tone is NOT silence (it's audio)
        segs_sensitive = find_segments(quiet_tone, threshold_dbfs=-45, min_silence_duration_ms=500)
        assert segs_sensitive[0].type == "audio"

    def test_leading_silence(self):
        """Audio that starts with silence."""
        audio = build_audio(
            make_silence(2000),
            make_tone(3000, volume_dbfs=-10),
        )
        segments = find_segments(audio, threshold_dbfs=-40, min_silence_duration_ms=800)
        assert segments[0].type == "silence"
        assert segments[0].start_ms == 0
        assert segments[1].type == "audio"

    def test_trailing_silence(self):
        """Audio that ends with silence."""
        audio = build_audio(
            make_tone(3000, volume_dbfs=-10),
            make_silence(2000),
        )
        segments = find_segments(audio, threshold_dbfs=-40, min_silence_duration_ms=800)
        assert segments[-1].type == "silence"
        assert segments[0].type == "audio"

    def test_no_consecutive_same_type(self):
        """No two adjacent segments should have the same type."""
        audio = build_audio(
            make_tone(2000, volume_dbfs=-10),
            make_silence(1000),
            make_tone(500, volume_dbfs=-10),
            make_silence(1200),
            make_tone(3000, volume_dbfs=-10),
        )
        segments = find_segments(
            audio,
            threshold_dbfs=-40,
            min_silence_duration_ms=800,
            min_segment_duration_ms=300,
        )
        for i in range(1, len(segments)):
            assert segments[i].type != segments[i - 1].type, (
                f"Consecutive segments {i - 1} and {i} both have type '{segments[i].type}'"
            )


# ─── detect_silence() integration tests ──────────────────────────────


class TestDetectSilence:
    def test_full_pipeline_with_wav(self, tmp_path):
        """Integration test: config → load file → detect → save JSON."""
        # Build synthetic audio
        audio = build_audio(
            make_tone(3000, volume_dbfs=-10),
            make_silence(1500),
            make_tone(2000, volume_dbfs=-10),
        )
        wav_path = str(tmp_path / "test_input.wav")
        save_wav(audio, wav_path)

        output_dir = str(tmp_path / "output")
        config = {
            "input_audio": wav_path,
            "silence": {
                "threshold_dbfs": -40,
                "min_silence_duration_ms": 800,
                "min_segment_duration_ms": 500,
            },
            "output": {"directory": output_dir},
        }

        result = detect_silence(config)

        # Returns list of dicts
        assert isinstance(result, list)
        assert len(result) >= 1
        for seg in result:
            assert "id" in seg
            assert "start_ms" in seg
            assert "end_ms" in seg
            assert "type" in seg
            assert "duration_ms" in seg
            assert seg["type"] in ("audio", "silence")

        # segments.json was saved
        json_path = os.path.join(output_dir, "segments.json")
        assert os.path.exists(json_path)
        with open(json_path, "r") as f:
            saved = json.load(f)
        assert saved == result

    def test_default_silence_params(self, tmp_path):
        """Config without silence section uses defaults."""
        audio = make_tone(2000, volume_dbfs=-10)
        wav_path = str(tmp_path / "test.wav")
        save_wav(audio, wav_path)

        config = {
            "input_audio": wav_path,
            "output": {"directory": str(tmp_path / "out")},
        }

        result = detect_silence(config)
        assert len(result) >= 1

    def test_output_dir_created(self, tmp_path):
        """Output directory is created if it doesn't exist."""
        audio = make_tone(1000, volume_dbfs=-10)
        wav_path = str(tmp_path / "test.wav")
        save_wav(audio, wav_path)

        nested_dir = str(tmp_path / "deeply" / "nested" / "output")
        config = {
            "input_audio": wav_path,
            "output": {"directory": nested_dir},
        }

        detect_silence(config)
        assert os.path.exists(os.path.join(nested_dir, "segments.json"))

    def test_realistic_pattern(self, tmp_path):
        """Simulates a simplified Taraweeh-like pattern with recitation and gaps."""
        # Simulate: recitation → long silence (rukoo) → recitation → silence → recitation
        audio = build_audio(
            make_tone(15000, freq=300, volume_dbfs=-10),   # recitation ~15s
            make_silence(5000),                             # rukoo ~5s
            make_tone(12000, freq=350, volume_dbfs=-12),   # recitation ~12s
            make_silence(3000),                             # sujood ~3s
            make_tone(8000, freq=280, volume_dbfs=-10),    # recitation ~8s
            make_silence(1500),                             # gap ~1.5s
            make_tone(20000, freq=320, volume_dbfs=-11),   # recitation ~20s
        )
        wav_path = str(tmp_path / "taraweeh_sim.wav")
        save_wav(audio, wav_path)

        config = {
            "input_audio": wav_path,
            "silence": {
                "threshold_dbfs": -40,
                "min_silence_duration_ms": 800,
                "min_segment_duration_ms": 500,
            },
            "output": {"directory": str(tmp_path / "out")},
        }

        result = detect_silence(config)

        audio_segs = [s for s in result if s["type"] == "audio"]
        silence_segs = [s for s in result if s["type"] == "silence"]

        # Should detect 4 audio and 3 silence segments
        assert len(audio_segs) == 4
        assert len(silence_segs) == 3

        # Total duration should match
        total = sum(s["duration_ms"] for s in result)
        expected_total = len(audio)
        assert total == expected_total

    def test_segment_json_is_valid(self, tmp_path):
        """Saved JSON is valid and re-parseable."""
        audio = build_audio(
            make_tone(2000, volume_dbfs=-10),
            make_silence(1000),
            make_tone(2000, volume_dbfs=-10),
        )
        wav_path = str(tmp_path / "test.wav")
        save_wav(audio, wav_path)

        config = {
            "input_audio": wav_path,
            "silence": {
                "threshold_dbfs": -40,
                "min_silence_duration_ms": 800,
                "min_segment_duration_ms": 500,
            },
            "output": {"directory": str(tmp_path / "out")},
        }

        detect_silence(config)

        json_path = os.path.join(str(tmp_path / "out"), "segments.json")
        with open(json_path, "r") as f:
            data = json.load(f)

        # All required keys present with correct types
        for seg in data:
            assert isinstance(seg["id"], int)
            assert isinstance(seg["start_ms"], int)
            assert isinstance(seg["end_ms"], int)
            assert isinstance(seg["type"], str)
            assert isinstance(seg["duration_ms"], int)
            assert seg["end_ms"] > seg["start_ms"]
            assert seg["duration_ms"] == seg["end_ms"] - seg["start_ms"]
