"""faster-whisper model loading.

Self-contained model-loading helpers used by the transcription subprocess
(:mod:`qvp.transcribe._transcribe_worker`).  Handles device auto-detection,
Windows CUDA DLL registration, and one-time CTranslate2 conversion +
caching of HuggingFace Whisper fine-tunes (e.g. the Tarteel models).

No audio or Quran-text dependencies — only the ML stack, imported lazily so
this module is cheap to import.
"""

from __future__ import annotations

import contextlib

_nvidia_dirs_registered = False


def _register_nvidia_dll_dirs() -> None:
    """Register NVIDIA pip-package DLL directories on Windows.

    Packages like ``nvidia-cublas-cu12`` install DLLs under
    ``site-packages/nvidia/<lib>/bin/``.  CTranslate2 loads cuBLAS via the
    system DLL search order, so we prepend these directories to PATH
    (``os.add_dll_directory`` alone isn't enough because CTranslate2's native
    code uses ``LoadLibrary``, which follows PATH but not the Python-specific
    DLL directory list).
    """
    global _nvidia_dirs_registered
    if _nvidia_dirs_registered:
        return
    _nvidia_dirs_registered = True

    import os
    import site

    added = []
    for sp in site.getsitepackages():
        nvidia_root = os.path.join(sp, "nvidia")
        if not os.path.isdir(nvidia_root):
            continue
        for lib_name in os.listdir(nvidia_root):
            bin_dir = os.path.join(nvidia_root, lib_name, "bin")
            if os.path.isdir(bin_dir):
                if bin_dir not in os.environ.get("PATH", ""):
                    os.environ["PATH"] = (
                        bin_dir + os.pathsep + os.environ.get("PATH", "")
                    )
                    added.append(bin_dir)
                with contextlib.suppress(OSError):
                    os.add_dll_directory(bin_dir)

    if added:
        print(f"  Registered {len(added)} NVIDIA DLL directories")


def _detect_cuda_device() -> str:
    """Return ``"cuda"`` if available (preferring CTranslate2's check), else ``"cpu"``."""
    try:
        import ctranslate2

        ctranslate2.get_supported_compute_types("cuda")
        return "cuda"
    except Exception:
        pass

    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
    except ImportError:
        pass

    return "cpu"


def _ct2_cache_root():
    """Directory where CTranslate2-converted whisper models are stored.

    Prefers ``$HF_HOME/ct2`` when set, else ``~/.cache/qvp/ct2``.  Creating
    the directory is the caller's job.
    """
    import os
    from pathlib import Path

    hf_home = os.environ.get("HF_HOME", "")
    if hf_home:
        return Path(hf_home) / "ct2"
    return Path.home() / ".cache" / "qvp" / "ct2"


def _ensure_ct2_model(repo_id: str, *, quantization: str = "int8"):
    """Convert a transformers-format Whisper model to CTranslate2 and cache it.

    Idempotent — returns immediately if the converted model already exists.
    Returns the cache path.
    """
    import shutil

    ct2_path = _ct2_cache_root() / repo_id.replace("/", "--")
    if (ct2_path / "model.bin").exists():
        return ct2_path

    print(f"  Converting {repo_id} to CTranslate2 format (first run)…")
    import ctranslate2
    from huggingface_hub import hf_hub_download

    ct2_path.mkdir(parents=True, exist_ok=True)
    converter = ctranslate2.converters.TransformersConverter(repo_id)
    converter.convert(str(ct2_path), quantization=quantization, force=True)

    for fname in [
        "tokenizer.json",
        "preprocessor_config.json",
        "vocabulary.json",
        "vocabulary.txt",
    ]:
        try:
            src = hf_hub_download(repo_id, fname)
            shutil.copy2(src, ct2_path / fname)
        except Exception:
            pass

    # Some fine-tunes only ship a slow tokenizer — regenerate the fast
    # tokenizer.json so faster-whisper doesn't silently fall back to
    # openai/whisper-tiny's vocab (different special-token IDs → a
    # translate-instead-of-transcribe bug).
    if not (ct2_path / "tokenizer.json").exists():
        try:
            from transformers import WhisperTokenizer

            hf_tok = WhisperTokenizer.from_pretrained(repo_id)
            hf_tok.backend_tokenizer.save(str(ct2_path / "tokenizer.json"))
            print("  Generated tokenizer.json from HF tokenizer.")
        except Exception as exc:
            print(f"  Warning: could not generate tokenizer.json: {exc}")

    print("  Conversion complete.")
    return ct2_path


def load_model(config: dict):
    """Load a faster-whisper ``WhisperModel`` from config settings.

    Reads ``config["whisper"]`` for ``model`` / ``device`` / ``compute_type``,
    auto-detects CUDA when ``device == "auto"``, and converts HF fine-tunes to
    CTranslate2 on first use.
    """
    import sys
    from pathlib import Path

    if sys.platform == "win32":
        _register_nvidia_dll_dirs()

    from faster_whisper import WhisperModel

    whisper_cfg = config.get("whisper", {})
    model_name = whisper_cfg.get("model", "tarteel-ai/whisper-base-ar-quran")
    device = whisper_cfg.get("device", "auto")
    compute_type = whisper_cfg.get("compute_type", "int8")

    if device == "auto":
        device = _detect_cuda_device()
    if device == "cpu" and compute_type == "float16":
        compute_type = "int8"  # CPU doesn't support float16

    # Local CT2 directory — trust the user and load directly.
    if Path(model_name).is_dir() and (Path(model_name) / "model.bin").exists():
        print(
            f"  Loading Whisper model (local CT2): {model_name} "
            f"(device={device}, compute={compute_type})"
        )
        return WhisperModel(model_name, device=device, compute_type=compute_type)

    # HF repo id — convert to CT2 (cached) and load.
    ct2_path = _ensure_ct2_model(model_name, quantization="int8")
    print(
        f"  Loading Whisper model: {ct2_path} (device={device}, compute={compute_type})"
    )
    return WhisperModel(str(ct2_path), device=device, compute_type=compute_type)
