#!/usr/bin/env python3
"""HTTP download manager with progress reporting and cancellation support.

Uses only the Python standard library (``urllib.request``), so no
external dependencies are needed.  This module runs before pip has
installed any third-party packages.
"""

from __future__ import annotations

import io
import json
import logging
import os
import shutil
import tempfile
import threading
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import Callable, Optional, Union

logger = logging.getLogger("qvp.download")

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class DownloadError(RuntimeError):
    """Raised when a download fails after all retry attempts."""


# ---------------------------------------------------------------------------
# Types
# ---------------------------------------------------------------------------
ProgressCallback = Callable[[int, int, float], None]
"""(bytes_downloaded, total_bytes, speed_bps) -- called periodically."""

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
_DEFAULT_CHUNK_SIZE = 8192
_MAX_RETRIES = 3
_BACKOFF_BASE = 2  # seconds; exponential back-off multiplier
_PROGRESS_INTERVAL = 0.25  # seconds between progress callbacks

_FFMPEG_URL = (
    "https://github.com/BtbN/FFmpeg-Builds/releases/download/"
    "latest/ffmpeg-master-latest-win64-gpl.zip"
)

_QURAN_API_BASE = "https://api.alquran.cloud/v1"


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def download_file(
    url: str,
    dest_path: str,
    progress_callback: Optional[ProgressCallback] = None,
    chunk_size: int = _DEFAULT_CHUNK_SIZE,
    cancel_event: Optional[threading.Event] = None,
) -> str:
    """Download *url* to *dest_path* with progress reporting.

    Parameters
    ----------
    url:
        The HTTP(S) URL to download.
    dest_path:
        Destination file path.  Parent directories are created if needed.
    progress_callback:
        ``(downloaded_bytes, total_bytes, speed_bps)`` called roughly
        every 250 ms.  *total_bytes* is ``0`` when the server does not
        send ``Content-Length``.
    chunk_size:
        Number of bytes per read chunk (default 8192).
    cancel_event:
        Optional ``threading.Event``.  If set during the download, the
        operation is aborted and a ``DownloadError`` is raised.

    Returns
    -------
    str
        The *dest_path* on success.

    Raises
    ------
    DownloadError
        If all retry attempts are exhausted or the download is cancelled.
    """
    dest = Path(dest_path).resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)

    last_error: Optional[Exception] = None

    for attempt in range(1, _MAX_RETRIES + 1):
        try:
            return str(
                _download_attempt(
                    url, dest, progress_callback, chunk_size, cancel_event
                )
            )
        except DownloadError:
            raise  # cancellation -- do not retry
        except Exception as exc:
            last_error = exc
            if attempt < _MAX_RETRIES:
                wait = _BACKOFF_BASE ** attempt
                logger.warning(
                    "Download attempt %d/%d failed (%s). Retrying in %ds...",
                    attempt,
                    _MAX_RETRIES,
                    exc,
                    wait,
                )
                time.sleep(wait)
            else:
                logger.error(
                    "Download failed after %d attempts: %s", _MAX_RETRIES, exc
                )

    raise DownloadError(
        f"Download of {url} failed after {_MAX_RETRIES} attempts: {last_error}"
    )


def download_ffmpeg(
    dest_dir: str,
    progress_callback: Optional[ProgressCallback] = None,
    cancel_event: Optional[threading.Event] = None,
) -> str:
    """Download FFmpeg binaries for Windows.

    Downloads the GPL shared build from
    ``https://github.com/BtbN/FFmpeg-Builds/releases`` and extracts
    ``ffmpeg.exe`` and ``ffprobe.exe`` into *dest_dir*.

    Parameters
    ----------
    dest_dir:
        Directory where ``ffmpeg.exe`` and ``ffprobe.exe`` will be placed.
    progress_callback:
        ``(downloaded_bytes, total_bytes, speed_bps)`` called during download.
    cancel_event:
        Optional ``threading.Event`` for cancellation.

    Returns
    -------
    str
        Path to the extracted ``ffmpeg.exe``.

    Raises
    ------
    DownloadError
        If the download or extraction fails.
    """
    dest = Path(dest_dir).resolve()
    dest.mkdir(parents=True, exist_ok=True)

    ffmpeg_exe = dest / "ffmpeg.exe"
    ffprobe_exe = dest / "ffprobe.exe"
    version_marker = dest / ".ffmpeg_version"

    # Skip if already present AND version marker matches (guards against
    # stale downloads from the old shared build that are missing DLLs).
    if ffmpeg_exe.exists() and ffprobe_exe.exists() and version_marker.exists():
        logger.info("FFmpeg already present at %s -- skipping download.", dest)
        return str(ffmpeg_exe)

    # If the exe exists but the marker is missing, delete the old binaries
    # so we get a clean re-download of the static build.
    if ffmpeg_exe.exists() and not version_marker.exists():
        logger.warning(
            "FFmpeg present but version marker missing -- forcing re-download."
        )
        ffmpeg_exe.unlink(missing_ok=True)
        ffprobe_exe.unlink(missing_ok=True)

    # Download to a temp file.
    zip_path = dest / "ffmpeg-download.zip"
    logger.info("Downloading FFmpeg from %s", _FFMPEG_URL)

    try:
        download_file(
            url=_FFMPEG_URL,
            dest_path=str(zip_path),
            progress_callback=progress_callback,
            cancel_event=cancel_event,
        )
    except Exception as exc:
        zip_path.unlink(missing_ok=True)
        raise DownloadError(f"FFmpeg download failed: {exc}") from exc

    # Extract ffmpeg.exe and ffprobe.exe from the zip.
    logger.info("Extracting FFmpeg binaries...")
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            # The zip contains a top-level directory like
            # "ffmpeg-master-latest-win64-gpl-shared/" with a "bin/" subfolder.
            extracted_ffmpeg = False
            extracted_ffprobe = False

            for member in zf.namelist():
                basename = os.path.basename(member)
                if basename == "ffmpeg.exe":
                    _extract_member_to(zf, member, ffmpeg_exe)
                    extracted_ffmpeg = True
                elif basename == "ffprobe.exe":
                    _extract_member_to(zf, member, ffprobe_exe)
                    extracted_ffprobe = True
                elif basename.endswith(".dll"):
                    # Defense-in-depth: extract DLLs alongside the exe
                    # in case someone switches back to the shared build.
                    dll_dest = dest / basename
                    _extract_member_to(zf, member, dll_dest)
                    logger.debug("Extracted DLL: %s", basename)

            if not extracted_ffmpeg:
                raise DownloadError(
                    "ffmpeg.exe not found inside the downloaded zip archive."
                )
            if not extracted_ffprobe:
                logger.warning("ffprobe.exe was not found in the zip archive.")

    except zipfile.BadZipFile as exc:
        raise DownloadError(f"FFmpeg zip is corrupt: {exc}") from exc
    finally:
        zip_path.unlink(missing_ok=True)

    # Write version marker so future runs know this is a valid download.
    version_marker.write_text(_FFMPEG_URL, encoding="utf-8")
    logger.info("FFmpeg extracted to %s", dest)
    return str(ffmpeg_exe)


def download_quran_data(
    dest_dir: str,
    progress_callback: Optional[ProgressCallback] = None,
    cancel_event: Optional[threading.Event] = None,
) -> None:
    """Download Quran text data from the Al Quran Cloud API.

    Fetches two editions:

    - **quran-uthmani** -- Arabic Uthmani script
    - **en.sahih** -- Sahih International English translation

    Each is saved as a JSON file in *dest_dir*.

    Parameters
    ----------
    dest_dir:
        Directory to save the JSON files in.
    progress_callback:
        ``(downloaded_bytes, total_bytes, speed_bps)`` called during download.
        Because the API does not return ``Content-Length`` reliably, *total_bytes*
        may be ``0``.
    cancel_event:
        Optional ``threading.Event`` for cancellation.

    Raises
    ------
    DownloadError
        If any API request fails.
    """
    dest = Path(dest_dir).resolve()
    dest.mkdir(parents=True, exist_ok=True)

    editions = [
        ("quran-uthmani", "quran-uthmani.json"),
        ("en.sahih", "en-sahih.json"),
    ]

    for i, (edition, filename) in enumerate(editions):
        if cancel_event and cancel_event.is_set():
            raise DownloadError("Download cancelled.")

        output_file = dest / filename
        if output_file.exists():
            logger.info("%s already exists -- skipping.", output_file)
            # Report progress for the skipped file.
            if progress_callback:
                file_size = output_file.stat().st_size
                progress_callback(file_size, file_size, 0.0)
            continue

        url = f"{_QURAN_API_BASE}/quran/{edition}"
        logger.info("Fetching %s from %s", edition, url)

        try:
            request = urllib.request.Request(url)
            request.add_header("Accept", "application/json")

            with urllib.request.urlopen(request, timeout=120) as response:
                content_length_hdr = response.headers.get("Content-Length")
                total_bytes = int(content_length_hdr) if content_length_hdr else 0
                chunks: list[bytes] = []
                downloaded = 0
                last_progress_time = time.monotonic()
                speed_window_start = time.monotonic()
                speed_window_bytes = 0

                while True:
                    if cancel_event and cancel_event.is_set():
                        raise DownloadError("Download cancelled.")

                    chunk = response.read(_DEFAULT_CHUNK_SIZE)
                    if not chunk:
                        break

                    chunks.append(chunk)
                    downloaded += len(chunk)
                    speed_window_bytes += len(chunk)

                    now = time.monotonic()
                    if progress_callback and (now - last_progress_time) >= _PROGRESS_INTERVAL:
                        elapsed = now - speed_window_start
                        speed = speed_window_bytes / elapsed if elapsed > 0 else 0.0
                        progress_callback(downloaded, total_bytes, speed)
                        last_progress_time = now
                        speed_window_start = now
                        speed_window_bytes = 0

            raw_data = b"".join(chunks)

            # Validate JSON before writing.
            data = json.loads(raw_data.decode("utf-8"))

            # Pretty-print to file.
            output_file.write_text(
                json.dumps(data, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            logger.info("Saved %s (%d bytes)", output_file, len(raw_data))

            # Final progress callback for this file.
            if progress_callback:
                progress_callback(downloaded, downloaded, 0.0)

        except DownloadError:
            raise
        except (urllib.error.URLError, urllib.error.HTTPError) as exc:
            raise DownloadError(
                f"Failed to download {edition}: {exc}"
            ) from exc
        except json.JSONDecodeError as exc:
            raise DownloadError(
                f"Invalid JSON response for {edition}: {exc}"
            ) from exc


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------
def _download_attempt(
    url: str,
    dest: Path,
    progress_callback: Optional[ProgressCallback],
    chunk_size: int,
    cancel_event: Optional[threading.Event],
) -> Path:
    """Single download attempt with optional resume support."""
    existing_size = 0
    mode = "wb"

    # If a partial file already exists, attempt to resume.
    if dest.exists():
        existing_size = dest.stat().st_size
        if existing_size > 0:
            mode = "ab"

    request = urllib.request.Request(url)
    if existing_size > 0:
        request.add_header("Range", f"bytes={existing_size}-")
        logger.info("Resuming download from byte %d", existing_size)

    with urllib.request.urlopen(request, timeout=60) as response:
        # Determine total size.
        content_length = response.headers.get("Content-Length")
        remaining = int(content_length) if content_length is not None else 0

        # If the server responded with 200 (not 206), we must start over.
        if existing_size > 0 and response.status == 200:
            logger.info("Server does not support resume -- restarting download.")
            existing_size = 0
            mode = "wb"

        total_bytes = (existing_size + remaining) if remaining else 0
        bytes_downloaded = existing_size

        last_progress_time = time.monotonic()
        speed_window_start = time.monotonic()
        speed_window_bytes = 0

        with open(dest, mode) as fh:
            while True:
                if cancel_event and cancel_event.is_set():
                    raise DownloadError("Download cancelled by user.")

                chunk = response.read(chunk_size)
                if not chunk:
                    break
                fh.write(chunk)
                bytes_downloaded += len(chunk)
                speed_window_bytes += len(chunk)

                now = time.monotonic()
                elapsed_since_progress = now - last_progress_time

                if progress_callback and elapsed_since_progress >= _PROGRESS_INTERVAL:
                    elapsed_speed = now - speed_window_start
                    speed_bps = (
                        speed_window_bytes / elapsed_speed
                        if elapsed_speed > 0
                        else 0.0
                    )
                    progress_callback(bytes_downloaded, total_bytes, speed_bps)
                    last_progress_time = now
                    speed_window_start = now
                    speed_window_bytes = 0

    # Final progress callback.
    if progress_callback:
        progress_callback(bytes_downloaded, total_bytes, 0.0)

    logger.info("Download complete: %s (%d bytes)", dest, bytes_downloaded)
    return dest


def _extract_member_to(zf: zipfile.ZipFile, member: str, dest: Path) -> None:
    """Extract a single zip member to *dest*, discarding directory structure."""
    with zf.open(member) as src, open(dest, "wb") as dst:
        shutil.copyfileobj(src, dst)


# ---------------------------------------------------------------------------
# Quick self-test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys

    logging.basicConfig(level=logging.DEBUG)

    if len(sys.argv) < 3:
        print("Usage: python download.py <url> <dest_path>")
        sys.exit(1)

    def _progress(downloaded: int, total: int, speed: float) -> None:
        if total > 0:
            pct = downloaded / total * 100
            print(
                f"\r  {pct:5.1f}%  {downloaded}/{total}  {speed / 1024:.0f} KB/s",
                end="",
            )
        else:
            print(f"\r  {downloaded} bytes  {speed / 1024:.0f} KB/s", end="")

    path = download_file(sys.argv[1], sys.argv[2], progress_callback=_progress)
    print(f"\nSaved to: {path}")
