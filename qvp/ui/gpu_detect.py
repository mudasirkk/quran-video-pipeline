#!/usr/bin/env python3
"""GPU detection utility for Quran Video Pipeline.

Detects NVIDIA GPUs via ``nvidia-smi`` and provides PyTorch installation
arguments for either GPU (CUDA) or CPU-only mode.
"""

from __future__ import annotations

import logging
import re
import subprocess

logger = logging.getLogger("qvp.gpu_detect")

# Minimum VRAM (in MB) to recommend GPU mode.
_MIN_VRAM_MB = 4096

# PyTorch index URLs
_PYTORCH_INDEX_GPU = "https://download.pytorch.org/whl/cu124"
_PYTORCH_INDEX_CPU = "https://download.pytorch.org/whl/cpu"


def detect_nvidia_gpu() -> dict | None:
    """Detect an NVIDIA GPU via ``nvidia-smi``.

    Runs ``nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits``
    and parses the output.

    Returns
    -------
    dict | None
        A dictionary with ``"name"`` (str) and ``"memory_mb"`` (int) keys
        describing the first detected GPU, or ``None`` if no usable NVIDIA
        GPU is found.

    Examples
    --------
    >>> info = detect_nvidia_gpu()
    >>> info  # doctest: +SKIP
    {"name": "NVIDIA GeForce RTX 3060", "memory_mb": 12288}
    """
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=15,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except FileNotFoundError:
        logger.info("nvidia-smi not found -- assuming no NVIDIA GPU.")
        return None
    except subprocess.TimeoutExpired:
        logger.warning("nvidia-smi timed out.")
        return None
    except OSError as exc:
        logger.warning("Failed to run nvidia-smi: %s", exc)
        return None

    if result.returncode != 0:
        logger.info(
            "nvidia-smi returned non-zero exit code %d: %s",
            result.returncode,
            result.stderr.strip(),
        )
        return None

    # Parse the first line (first GPU).
    lines = [ln.strip() for ln in result.stdout.strip().splitlines() if ln.strip()]
    if not lines:
        logger.info("nvidia-smi returned no GPU entries.")
        return None

    first_line = lines[0]
    logger.debug("nvidia-smi first line: %r", first_line)

    # Expected format: "NVIDIA GeForce RTX 3060, 12288"
    # (nounits flag means no "MiB" suffix)
    parts = [p.strip() for p in first_line.split(",")]
    if len(parts) < 2:
        logger.warning("Unexpected nvidia-smi output format: %r", first_line)
        return None

    gpu_name = parts[0]
    memory_mb = _parse_memory(parts[1])

    if memory_mb <= 0:
        logger.warning("Could not parse VRAM from %r", parts[1])
        return None

    logger.info("GPU detected: %s with %d MB VRAM.", gpu_name, memory_mb)
    return {"name": gpu_name, "memory_mb": memory_mb}


def _parse_memory(raw: str) -> int:
    """Parse a memory string like ``'12288'`` or ``'12288 MiB'`` into megabytes.

    Returns 0 if parsing fails.
    """
    raw = raw.strip()
    match = re.match(r"(\d+)", raw)
    if match:
        return int(match.group(1))
    return 0


def get_torch_install_args(use_gpu: bool) -> list[str]:
    """Return ``pip install`` arguments for PyTorch.

    Parameters
    ----------
    use_gpu:
        If ``True``, return args for the CUDA 12.4 build of PyTorch.
        If ``False``, return args for the CPU-only build.

    Returns
    -------
    list[str]
        Arguments suitable for passing directly to ``pip install``, e.g.::

            ["torch", "torchaudio", "--index-url", "<url>"]

    Examples
    --------
    >>> get_torch_install_args(use_gpu=True)
    ['torch', 'torchaudio', '--index-url', 'https://download.pytorch.org/whl/cu124']

    >>> get_torch_install_args(use_gpu=False)
    ['torch', 'torchaudio', '--index-url', 'https://download.pytorch.org/whl/cpu']
    """
    index_url = _PYTORCH_INDEX_GPU if use_gpu else _PYTORCH_INDEX_CPU
    return ["torch", "torchaudio", "--index-url", index_url]


# ---------------------------------------------------------------------------
# Quick self-test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    logging.basicConfig(level=logging.DEBUG)

    info = detect_nvidia_gpu()
    if info is not None:
        print(f"GPU Name  : {info['name']}")
        print(f"VRAM MB   : {info['memory_mb']}")
        recommended = "GPU" if info["memory_mb"] >= _MIN_VRAM_MB else "CPU"
        print(f"Recommend : {recommended}")
    else:
        print("No NVIDIA GPU detected.")

    print()
    print(f"GPU args: {get_torch_install_args(use_gpu=True)}")
    print(f"CPU args: {get_torch_install_args(use_gpu=False)}")
