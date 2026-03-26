"""
Tests for Stage 5: Compose (assembler + ffmpeg_runner)
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from unittest import mock

import pytest

from qvp.compose.ffmpeg_runner import (
    build_frame_list_file,
    check_ffmpeg,
    run_ffmpeg_compose,
)
from qvp.compose.assembler import (
    cleanup_work_dir,
    compose_videos,
    extract_audio_segment,
    group_rakats,
    merge_frame_dirs,
    resolve_frame_dirs_for_group,
)


# ══════════════════════════════════════════════════════════════════════
# Helpers
# ══════════════════════════════════════════════════════════════════════


def _make_frame_dir(parent: str, name: str, num_frames: int = 5) -> str:
    """Create a directory with dummy frame_XXXXXX.png files."""
    d = os.path.join(parent, name)
    os.makedirs(d, exist_ok=True)
    for i in range(num_frames):
        path = os.path.join(d, f"frame_{i:06d}.png")
        # Write a tiny valid-ish file (1x1 pixel PNG header isn't needed for listing)
        with open(path, "wb") as f:
            f.write(b"\x89PNG\r\n")
    return d


def _make_rakat_boundaries(count: int = 10, duration_ms: int = 30000) -> list[dict]:
    """Create a list of rakat boundary dicts for testing."""
    boundaries = []
    for r in range(1, count + 1):
        boundaries.append({
            "rakat": r,
            "start_ms": (r - 1) * duration_ms,
            "end_ms": r * duration_ms,
            "fatiha_segment_id": r - 1,
        })
    return boundaries


def _make_config(**overrides) -> dict:
    """Build a minimal pipeline config dict."""
    cfg = {
        "rakat_per_video": 2,
        "visuals": {"fps": 30, "resolution": [1920, 1080]},
        "output": {
            "directory": "output/",
            "filename_pattern": "taraweeh_rakat_{start:02d}-{end:02d}.mp4",
            "video_codec": "libx264",
            "video_bitrate": "4000k",
            "video_preset": "medium",
            "video_crf": 18,
            "audio_codec": "aac",
            "audio_bitrate": "192k",
        },
    }
    cfg.update(overrides)
    return cfg


# ══════════════════════════════════════════════════════════════════════
# ffmpeg_runner tests
# ══════════════════════════════════════════════════════════════════════


class TestCheckFfmpeg:
    """Tests for check_ffmpeg()."""

    def test_ffmpeg_found(self):
        with mock.patch("shutil.which", return_value="/usr/bin/ffmpeg"):
            with mock.patch("subprocess.run") as mock_run:
                mock_run.return_value = mock.Mock(returncode=0, stderr="")
                assert check_ffmpeg() == "/usr/bin/ffmpeg"

    def test_ffmpeg_not_found(self):
        with mock.patch("shutil.which", return_value=None):
            with pytest.raises(FileNotFoundError, match="ffmpeg not found"):
                check_ffmpeg()


class TestBuildFrameListFile:
    """Tests for build_frame_list_file()."""

    def test_generates_correct_format(self, tmp_path):
        frame_dir = _make_frame_dir(str(tmp_path), "frames", num_frames=3)
        output = os.path.join(str(tmp_path), "list.txt")

        result = build_frame_list_file(frame_dir, fps=30, output_path=output)

        assert result == output
        assert os.path.isfile(output)

        content = open(output, "r", encoding="utf-8").read()
        lines = content.strip().split("\n")

        # 3 frames × 2 lines each (file + duration) + 1 trailing file = 7 lines
        assert len(lines) == 7

        # Check first frame
        assert lines[0].startswith("file '")
        assert "frame_000000.png" in lines[0]
        assert lines[1].startswith("duration ")

        # Check duration value
        duration_val = float(lines[1].split()[1])
        assert abs(duration_val - 1.0 / 30) < 0.001

        # Last line should be file only (no duration after it)
        assert lines[-1].startswith("file '")
        assert "frame_000002.png" in lines[-1]

    def test_different_fps(self, tmp_path):
        frame_dir = _make_frame_dir(str(tmp_path), "frames", num_frames=2)
        output = os.path.join(str(tmp_path), "list.txt")

        build_frame_list_file(frame_dir, fps=60, output_path=output)

        content = open(output, "r", encoding="utf-8").read()
        # Duration should be ~0.016667 for 60fps
        for line in content.split("\n"):
            if line.startswith("duration"):
                val = float(line.split()[1])
                assert abs(val - 1.0 / 60) < 0.0001

    def test_empty_directory_raises(self, tmp_path):
        empty_dir = os.path.join(str(tmp_path), "empty")
        os.makedirs(empty_dir)

        with pytest.raises(ValueError, match="No frame_.*files found"):
            build_frame_list_file(empty_dir)

    def test_ignores_non_frame_files(self, tmp_path):
        frame_dir = os.path.join(str(tmp_path), "mixed")
        os.makedirs(frame_dir)

        # Create valid frames
        for i in range(2):
            with open(os.path.join(frame_dir, f"frame_{i:06d}.png"), "wb") as f:
                f.write(b"\x89PNG\r\n")
        # Create non-frame files
        with open(os.path.join(frame_dir, "readme.txt"), "w") as f:
            f.write("not a frame")
        with open(os.path.join(frame_dir, "thumbnail.png"), "w") as f:
            f.write("not a frame")

        output = os.path.join(str(tmp_path), "list.txt")
        build_frame_list_file(frame_dir, output_path=output)

        content = open(output, "r", encoding="utf-8").read()
        assert "readme" not in content
        assert "thumbnail" not in content
        # 2 frames: 2×(file+duration) + 1 trailing = 5 lines
        assert len(content.strip().split("\n")) == 5

    def test_uses_temp_file_when_no_output_path(self, tmp_path):
        frame_dir = _make_frame_dir(str(tmp_path), "frames", num_frames=1)

        result = build_frame_list_file(frame_dir, fps=30)

        try:
            assert os.path.isfile(result)
            assert result.endswith(".txt")
        finally:
            os.unlink(result)

    def test_forward_slashes_in_paths(self, tmp_path):
        frame_dir = _make_frame_dir(str(tmp_path), "frames", num_frames=1)
        output = os.path.join(str(tmp_path), "list.txt")

        build_frame_list_file(frame_dir, output_path=output)

        content = open(output, "r", encoding="utf-8").read()
        # No backslashes in file paths (Windows compatibility)
        for line in content.split("\n"):
            if line.startswith("file"):
                assert "\\" not in line

    def test_frames_sorted_numerically(self, tmp_path):
        frame_dir = os.path.join(str(tmp_path), "frames")
        os.makedirs(frame_dir)

        # Create frames out of order
        for i in [5, 0, 3, 1, 2, 4]:
            with open(os.path.join(frame_dir, f"frame_{i:06d}.png"), "wb") as f:
                f.write(b"\x89PNG\r\n")

        output = os.path.join(str(tmp_path), "list.txt")
        build_frame_list_file(frame_dir, output_path=output)

        content = open(output, "r", encoding="utf-8").read()
        file_lines = [l for l in content.split("\n") if l.startswith("file")]
        # Should be in order: 000000, 000001, ..., 000005, 000005 (trailing)
        for idx, line in enumerate(file_lines[:-1]):
            assert f"frame_{idx:06d}.png" in line


class TestRunFfmpegCompose:
    """Tests for run_ffmpeg_compose()."""

    def test_builds_correct_command(self, tmp_path):
        config = _make_config()
        frame_list = os.path.join(str(tmp_path), "frames.txt")
        audio_file = os.path.join(str(tmp_path), "audio.wav")
        output_file = os.path.join(str(tmp_path), "output.mp4")

        with open(frame_list, "w") as f:
            f.write("file 'frame.png'\n")
        with open(audio_file, "wb") as f:
            f.write(b"RIFF")

        # Create a fake output file to pass the existence check
        with open(output_file, "wb") as f:
            f.write(b"fake mp4")

        with mock.patch("qvp.compose.ffmpeg_runner.check_ffmpeg", return_value="ffmpeg"):
            with mock.patch("subprocess.run") as mock_run:
                mock_run.return_value = mock.Mock(returncode=0, stderr="")

                result = run_ffmpeg_compose(frame_list, audio_file, output_file, config)

        assert result == output_file

        # Verify command arguments
        cmd = mock_run.call_args[0][0]
        assert cmd[0] == "ffmpeg"
        assert "-f" in cmd and "concat" in cmd
        assert "-safe" in cmd and "0" in cmd
        assert "-c:v" in cmd and "libx264" in cmd
        assert "-preset" in cmd and "medium" in cmd
        assert "-crf" in cmd and "18" in cmd
        assert "-b:v" in cmd and "4000k" in cmd
        assert "-c:a" in cmd and "aac" in cmd
        assert "-b:a" in cmd and "192k" in cmd
        assert "-pix_fmt" in cmd and "yuv420p" in cmd
        assert "-movflags" in cmd and "+faststart" in cmd
        assert "-shortest" in cmd
        assert "-y" in cmd

    def test_ffmpeg_failure_raises(self, tmp_path):
        config = _make_config()
        frame_list = os.path.join(str(tmp_path), "frames.txt")
        audio_file = os.path.join(str(tmp_path), "audio.wav")
        output_file = os.path.join(str(tmp_path), "output.mp4")

        with open(frame_list, "w") as f:
            f.write("file 'frame.png'\n")

        with mock.patch("qvp.compose.ffmpeg_runner.check_ffmpeg", return_value="ffmpeg"):
            with mock.patch("subprocess.run") as mock_run:
                mock_run.return_value = mock.Mock(
                    returncode=1, stderr="Error: codec not found"
                )

                with pytest.raises(RuntimeError, match="FFmpeg failed"):
                    run_ffmpeg_compose(frame_list, audio_file, output_file, config)

    def test_custom_config_values(self, tmp_path):
        config = _make_config()
        config["output"]["video_codec"] = "libx265"
        config["output"]["video_preset"] = "slow"
        config["output"]["video_crf"] = 22
        config["output"]["video_bitrate"] = "8000k"
        config["output"]["audio_codec"] = "libopus"
        config["output"]["audio_bitrate"] = "128k"
        config["visuals"]["fps"] = 60

        frame_list = os.path.join(str(tmp_path), "frames.txt")
        audio_file = os.path.join(str(tmp_path), "audio.wav")
        output_file = os.path.join(str(tmp_path), "output.mp4")

        with open(frame_list, "w") as f:
            f.write("file 'frame.png'\n")
        with open(output_file, "wb") as f:
            f.write(b"fake")

        with mock.patch("qvp.compose.ffmpeg_runner.check_ffmpeg", return_value="ffmpeg"):
            with mock.patch("subprocess.run") as mock_run:
                mock_run.return_value = mock.Mock(returncode=0, stderr="")
                run_ffmpeg_compose(frame_list, audio_file, output_file, config)

        cmd = mock_run.call_args[0][0]
        assert "libx265" in cmd
        assert "slow" in cmd
        assert "22" in cmd
        assert "8000k" in cmd
        assert "libopus" in cmd
        assert "128k" in cmd
        assert "60" in cmd


# ══════════════════════════════════════════════════════════════════════
# assembler tests
# ══════════════════════════════════════════════════════════════════════


class TestGroupRakats:
    """Tests for group_rakats()."""

    def test_groups_by_two(self):
        boundaries = _make_rakat_boundaries(10)
        groups = group_rakats(boundaries, rakat_per_video=2)

        assert len(groups) == 5
        assert groups[0][0]["rakat"] == 1
        assert groups[0][1]["rakat"] == 2
        assert groups[4][0]["rakat"] == 9
        assert groups[4][1]["rakat"] == 10

    def test_groups_by_four(self):
        boundaries = _make_rakat_boundaries(8)
        groups = group_rakats(boundaries, rakat_per_video=4)

        assert len(groups) == 2
        assert len(groups[0]) == 4
        assert len(groups[1]) == 4

    def test_uneven_grouping(self):
        boundaries = _make_rakat_boundaries(5)
        groups = group_rakats(boundaries, rakat_per_video=2)

        assert len(groups) == 3
        assert len(groups[0]) == 2
        assert len(groups[1]) == 2
        assert len(groups[2]) == 1  # odd rakat out

    def test_single_rakat_per_video(self):
        boundaries = _make_rakat_boundaries(3)
        groups = group_rakats(boundaries, rakat_per_video=1)

        assert len(groups) == 3
        assert all(len(g) == 1 for g in groups)

    def test_sorts_by_rakat_number(self):
        boundaries = [
            {"rakat": 3, "start_ms": 60000, "end_ms": 90000},
            {"rakat": 1, "start_ms": 0, "end_ms": 30000},
            {"rakat": 2, "start_ms": 30000, "end_ms": 60000},
            {"rakat": 4, "start_ms": 90000, "end_ms": 120000},
        ]
        groups = group_rakats(boundaries, rakat_per_video=2)

        assert groups[0][0]["rakat"] == 1
        assert groups[0][1]["rakat"] == 2
        assert groups[1][0]["rakat"] == 3
        assert groups[1][1]["rakat"] == 4

    def test_empty_boundaries(self):
        groups = group_rakats([], rakat_per_video=2)
        assert groups == []


class TestExtractAudioSegment:
    """Tests for extract_audio_segment()."""

    def test_extracts_correct_range(self, tmp_path):
        """Extract a segment and verify duration matches."""
        # Create a 10-second silent audio file
        from pydub import AudioSegment as AS
        from pydub.generators import Sine

        tone = Sine(440).to_audio_segment(duration=10000)
        source_path = os.path.join(str(tmp_path), "source.wav")
        tone.export(source_path, format="wav")

        output_path = os.path.join(str(tmp_path), "segment.wav")
        extract_audio_segment(source_path, 2000, 5000, output_path)

        segment = AS.from_file(output_path)
        # Duration should be ~3000ms (5000 - 2000)
        assert abs(len(segment) - 3000) < 50

    def test_output_file_created(self, tmp_path):
        from pydub.generators import Sine

        tone = Sine(440).to_audio_segment(duration=5000)
        source_path = os.path.join(str(tmp_path), "source.wav")
        tone.export(source_path, format="wav")

        output_path = os.path.join(str(tmp_path), "out.wav")
        result = extract_audio_segment(source_path, 0, 2000, output_path)

        assert result == output_path
        assert os.path.isfile(output_path)

    def test_accepts_audiosegment(self, tmp_path):
        """Passing an AudioSegment directly avoids disk reload."""
        from pydub import AudioSegment as AS
        from pydub.generators import Sine

        tone = Sine(440).to_audio_segment(duration=10000)
        output_path = os.path.join(str(tmp_path), "segment.wav")

        extract_audio_segment(tone, 1000, 4000, output_path)

        segment = AS.from_file(output_path)
        assert abs(len(segment) - 3000) < 50


class TestResolveFrameDirsForGroup:
    """Tests for resolve_frame_dirs_for_group()."""

    def test_one_dir_per_group(self):
        dirs = ["frames/set_01", "frames/set_02", "frames/set_03"]
        group = [{"rakat": 1}, {"rakat": 2}]

        result = resolve_frame_dirs_for_group(dirs, 0, group, total_groups=3)
        assert result == ["frames/set_01"]

        result = resolve_frame_dirs_for_group(dirs, 2, group, total_groups=3)
        assert result == ["frames/set_03"]

    def test_one_dir_per_rakat(self):
        dirs = [f"frames/rakat_{i:02d}" for i in range(1, 7)]
        group = [{"rakat": 3}, {"rakat": 4}]

        result = resolve_frame_dirs_for_group(dirs, 1, group, total_groups=3)
        assert result == ["frames/rakat_03", "frames/rakat_04"]


class TestMergeFrameDirs:
    """Tests for merge_frame_dirs()."""

    def test_single_dir_returned_directly(self, tmp_path):
        d = _make_frame_dir(str(tmp_path), "frames", num_frames=3)

        result = merge_frame_dirs([d], str(tmp_path / "work"), 0)
        assert result == d  # No merging needed

    def test_multiple_dirs_merged(self, tmp_path):
        d1 = _make_frame_dir(str(tmp_path), "rakat_01", num_frames=3)
        d2 = _make_frame_dir(str(tmp_path), "rakat_02", num_frames=4)
        work = str(tmp_path / "work")
        os.makedirs(work, exist_ok=True)

        result = merge_frame_dirs([d1, d2], work, 0)

        # Should have 7 frames total with sequential numbering
        merged_frames = sorted(
            f for f in os.listdir(result)
            if f.startswith("frame_") and f.endswith(".png")
        )
        assert len(merged_frames) == 7
        assert merged_frames[0] == "frame_000000.png"
        assert merged_frames[-1] == "frame_000006.png"

    def test_merged_frames_exist(self, tmp_path):
        d1 = _make_frame_dir(str(tmp_path), "a", num_frames=2)
        d2 = _make_frame_dir(str(tmp_path), "b", num_frames=2)
        work = str(tmp_path / "work")
        os.makedirs(work)

        result = merge_frame_dirs([d1, d2], work, 0)

        for i in range(4):
            path = os.path.join(result, f"frame_{i:06d}.png")
            assert os.path.exists(path), f"Missing {path}"


class TestCleanupWorkDir:
    """Tests for cleanup_work_dir()."""

    def test_removes_directory(self, tmp_path):
        work = str(tmp_path / "work")
        os.makedirs(work)
        with open(os.path.join(work, "test.txt"), "w") as f:
            f.write("test")

        cleanup_work_dir(work)
        assert not os.path.exists(work)

    def test_handles_missing_dir(self, tmp_path):
        # Should not raise
        cleanup_work_dir(str(tmp_path / "nonexistent"))


class TestComposeVideos:
    """Integration tests for compose_videos() with mocked FFmpeg."""

    def test_produces_correct_number_of_videos(self, tmp_path):
        config = _make_config()
        config["output"]["directory"] = str(tmp_path / "output")

        # Create frame dirs (one per group)
        frame_dirs = []
        for i in range(5):
            d = _make_frame_dir(str(tmp_path), f"set_{i:02d}", num_frames=10)
            frame_dirs.append(d)

        # Create a source audio file (10 * 30s = 300s)
        from pydub.generators import Sine
        audio = Sine(440).to_audio_segment(duration=300000)
        audio_path = str(tmp_path / "processed.wav")
        audio.export(audio_path, format="wav")

        boundaries = _make_rakat_boundaries(10, duration_ms=30000)

        with mock.patch("qvp.compose.assembler.run_ffmpeg_compose") as mock_ffmpeg:
            def fake_compose(frame_list, audio_file, output_file, cfg, **kw):
                with open(output_file, "wb") as f:
                    f.write(b"fake mp4")
                return output_file

            mock_ffmpeg.side_effect = fake_compose

            result = compose_videos(config, frame_dirs, audio_path, boundaries)

        assert len(result) == 5
        assert mock_ffmpeg.call_count == 5

    def test_output_filenames_match_pattern(self, tmp_path):
        config = _make_config()
        config["output"]["directory"] = str(tmp_path / "output")

        frame_dirs = [
            _make_frame_dir(str(tmp_path), f"set_{i}", num_frames=5)
            for i in range(5)
        ]

        from pydub.generators import Sine
        audio = Sine(440).to_audio_segment(duration=300000)
        audio_path = str(tmp_path / "audio.wav")
        audio.export(audio_path, format="wav")

        boundaries = _make_rakat_boundaries(10, duration_ms=30000)

        with mock.patch("qvp.compose.assembler.run_ffmpeg_compose") as mock_ffmpeg:
            mock_ffmpeg.side_effect = lambda fl, af, of, c, **kw: (
                open(of, "wb").write(b"fake") or of
            )

            result = compose_videos(config, frame_dirs, audio_path, boundaries)

        expected_names = [
            "taraweeh_rakat_01-02.mp4",
            "taraweeh_rakat_03-04.mp4",
            "taraweeh_rakat_05-06.mp4",
            "taraweeh_rakat_07-08.mp4",
            "taraweeh_rakat_09-10.mp4",
        ]
        for path, expected_name in zip(result, expected_names):
            assert os.path.basename(path) == expected_name

    def test_audio_segments_have_correct_ranges(self, tmp_path):
        config = _make_config()
        config["output"]["directory"] = str(tmp_path / "output")

        frame_dirs = [
            _make_frame_dir(str(tmp_path), f"set_{i}", num_frames=5)
            for i in range(2)
        ]

        from pydub import AudioSegment
        from pydub.generators import Sine
        audio = Sine(440).to_audio_segment(duration=120000)
        audio_path = str(tmp_path / "audio.wav")
        audio.export(audio_path, format="wav")

        boundaries = _make_rakat_boundaries(4, duration_ms=30000)

        with mock.patch("qvp.compose.assembler.extract_audio_segment") as mock_extract:
            mock_extract.side_effect = lambda src, start, end, out: (
                open(out, "wb").write(b"RIFF") or out
            )
            with mock.patch("qvp.compose.assembler.run_ffmpeg_compose") as mock_ffmpeg:
                mock_ffmpeg.side_effect = lambda fl, af, of, c, **kw: (
                    open(of, "wb").write(b"fake") or of
                )

                compose_videos(config, frame_dirs, audio_path, boundaries)

        # Check extract_audio_segment was called with correct ranges
        calls = mock_extract.call_args_list
        assert len(calls) == 2

        # First arg is now an AudioSegment (loaded once by compose_videos)
        assert isinstance(calls[0][0][0], AudioSegment)

        # First group: rakat 1-2 → 0ms to 60000ms
        assert calls[0][0][1] == 0       # start_ms
        assert calls[0][0][2] == 60000   # end_ms

        # Second group: rakat 3-4 → 60000ms to 120000ms
        assert calls[1][0][1] == 60000
        assert calls[1][0][2] == 120000

    def test_per_rakat_frame_dirs(self, tmp_path):
        """When frame_dirs has one dir per rakat, they should be merged."""
        config = _make_config()
        config["output"]["directory"] = str(tmp_path / "output")

        # 4 rakats, one frame dir each
        frame_dirs = [
            _make_frame_dir(str(tmp_path), f"rakat_{i + 1:02d}", num_frames=3)
            for i in range(4)
        ]

        from pydub.generators import Sine
        audio = Sine(440).to_audio_segment(duration=120000)
        audio_path = str(tmp_path / "audio.wav")
        audio.export(audio_path, format="wav")

        boundaries = _make_rakat_boundaries(4, duration_ms=30000)

        with mock.patch("qvp.compose.assembler.run_ffmpeg_compose") as mock_ffmpeg:
            mock_ffmpeg.side_effect = lambda fl, af, of, c, **kw: (
                open(of, "wb").write(b"fake") or of
            )

            result = compose_videos(config, frame_dirs, audio_path, boundaries)

        assert len(result) == 2

    def test_cleanup_on_success(self, tmp_path):
        config = _make_config()
        output_dir = str(tmp_path / "output")
        config["output"]["directory"] = output_dir

        frame_dirs = [_make_frame_dir(str(tmp_path), "set_0", num_frames=5)]

        from pydub.generators import Sine
        audio = Sine(440).to_audio_segment(duration=60000)
        audio_path = str(tmp_path / "audio.wav")
        audio.export(audio_path, format="wav")

        boundaries = _make_rakat_boundaries(2, duration_ms=30000)

        with mock.patch("qvp.compose.assembler.run_ffmpeg_compose") as mock_ffmpeg:
            mock_ffmpeg.side_effect = lambda fl, af, of, c, **kw: (
                open(of, "wb").write(b"fake") or of
            )

            compose_videos(config, frame_dirs, audio_path, boundaries)

        # Temp directory should be cleaned up
        work_dir = os.path.join(output_dir, "_compose_temp")
        assert not os.path.exists(work_dir)

    def test_cleanup_on_failure(self, tmp_path):
        config = _make_config()
        output_dir = str(tmp_path / "output")
        config["output"]["directory"] = output_dir

        frame_dirs = [_make_frame_dir(str(tmp_path), "set_0", num_frames=5)]

        from pydub.generators import Sine
        audio = Sine(440).to_audio_segment(duration=60000)
        audio_path = str(tmp_path / "audio.wav")
        audio.export(audio_path, format="wav")

        boundaries = _make_rakat_boundaries(2, duration_ms=30000)

        with mock.patch("qvp.compose.assembler.run_ffmpeg_compose") as mock_ffmpeg:
            mock_ffmpeg.side_effect = RuntimeError("FFmpeg crashed")

            with pytest.raises(RuntimeError):
                compose_videos(config, frame_dirs, audio_path, boundaries)

        # Temp directory should still be cleaned up
        work_dir = os.path.join(output_dir, "_compose_temp")
        assert not os.path.exists(work_dir)

    def test_accepts_audiosegment_directly(self, tmp_path):
        """Passing an AudioSegment avoids the disk load inside compose_videos."""
        config = _make_config()
        config["output"]["directory"] = str(tmp_path / "output")

        frame_dirs = [
            _make_frame_dir(str(tmp_path), f"set_{i}", num_frames=5)
            for i in range(2)
        ]

        from pydub.generators import Sine
        audio = Sine(440).to_audio_segment(duration=120000)

        boundaries = _make_rakat_boundaries(4, duration_ms=30000)

        with mock.patch("qvp.compose.assembler.run_ffmpeg_compose") as mock_ffmpeg:
            mock_ffmpeg.side_effect = lambda fl, af, of, c, **kw: (
                open(of, "wb").write(b"fake") or of
            )

            # Pass AudioSegment directly (no file path)
            result = compose_videos(config, frame_dirs, audio, boundaries)

        assert len(result) == 2

    def test_custom_rakat_per_video(self, tmp_path):
        config = _make_config()
        config["rakat_per_video"] = 4
        config["output"]["directory"] = str(tmp_path / "output")

        frame_dirs = [
            _make_frame_dir(str(tmp_path), f"set_{i}", num_frames=5)
            for i in range(2)
        ]

        from pydub.generators import Sine
        audio = Sine(440).to_audio_segment(duration=240000)
        audio_path = str(tmp_path / "audio.wav")
        audio.export(audio_path, format="wav")

        boundaries = _make_rakat_boundaries(8, duration_ms=30000)

        with mock.patch("qvp.compose.assembler.run_ffmpeg_compose") as mock_ffmpeg:
            mock_ffmpeg.side_effect = lambda fl, af, of, c, **kw: (
                open(of, "wb").write(b"fake") or of
            )

            result = compose_videos(config, frame_dirs, audio_path, boundaries)

        # 8 rakats / 4 per video = 2 videos
        assert len(result) == 2
