"""Audio processing: silence detection, effects, normalization."""

import os
import shutil

# Add ffmpeg-downloader's bin directory to PATH so pydub (and subprocess
# calls to ffmpeg/ffprobe) can find the binaries on any platform.
if not shutil.which("ffmpeg"):
    try:
        import ffmpeg_downloader as ffdl

        ffmpeg_dir = os.path.dirname(ffdl.ffmpeg_path)
        os.environ["PATH"] = ffmpeg_dir + os.pathsep + os.environ.get("PATH", "")
    except (ImportError, AttributeError):
        pass  # ffmpeg-downloader not installed; pydub will warn at runtime
