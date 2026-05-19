"""
Stage 2a: Audio Transcription & Segment Classification

Loads each audio segment, runs faster-whisper with word-level timestamps,
and classifies segments as recitation / takbeer / tashahhud / dua / silence / ameen.

Output: list of classified segments with {id, start_ms, end_ms, type, text, keep, words}
"""

import json
import os
import re
import tempfile
from dataclasses import dataclass, field

from pydub import AudioSegment

from qvp.quran.text_utils import text_contains_phrase


# ─── Known phrases for classification ────────────────────────────────

TAKBEER_PHRASES = [
    "الله أكبر",
    "الله اكبر",
    "اللهأكبر",
    "لله أكبر",
    "الله أكبار",   # Whisper variant with extra alef
    "الله اكبار",   # Whisper variant without hamza
]

TASHAHHUD_PHRASES = [
    "التحيات لله",
    "السلام عليك أيها النبي",
    "السلام علينا",
    "أشهد أن لا إله إلا الله",
    "اشهد ان لا اله الا الله",
    "أشهد أن محمدا",
    "اشهد ان محمدا",
    "اللهم صل على محمد",
]

AMEEN_PHRASES = [
    "آمين",
    "امين",
    "أمين",
]

# Phrases for common prayer movements that should not be treated as recitation
PRAYER_MOVEMENT_PHRASES = [
    "سمع الله لمن حمده",       # Rising from ruku
    "سمع الله لمن حمد",        # Variant
    "ربنا ولك الحمد",          # Response after rising
    "ربنا لك الحمد",           # Variant
    "سبحان ربي العظيم",        # Said in ruku
    "سبحان ربي الأعلى",        # Said in sujood
    "رب اغفر لي",              # Between two sujood
]

# Maximum duration (ms) for a segment to be classified as takbeer
TAKBEER_MAX_DURATION_MS = 3000

# Minimum average word probability for a segment to be considered recitation.
# Real Quran recitation scores >= 0.95; garbled/hallucinated segments score < 0.885.
MIN_RECITATION_PROBABILITY = 0.90


# ─── Data models ─────────────────────────────────────────────────────


@dataclass
class WordTiming:
    """A single word with its timing from Whisper."""

    word: str
    start: float  # seconds (absolute, relative to full audio)
    end: float  # seconds (absolute, relative to full audio)
    probability: float

    def to_dict(self) -> dict:
        return {
            "word": self.word,
            "start": round(self.start, 3),
            "end": round(self.end, 3),
            "probability": round(self.probability, 3),
        }


@dataclass
class ClassifiedSegment:
    """A segment after transcription and classification."""

    id: int
    start_ms: int
    end_ms: int
    type: str  # "recitation", "takbeer", "tashahhud", "dua", "silence", "ameen", "uncertain", "prayer_movement"
    duration_ms: int
    text: str = ""
    keep: bool = False
    avg_probability: float = 0.0
    words: list[WordTiming] = field(default_factory=list)

    def to_dict(self) -> dict:
        d = {
            "id": self.id,
            "start_ms": self.start_ms,
            "end_ms": self.end_ms,
            "type": self.type,
            "duration_ms": self.duration_ms,
            "text": self.text,
            "keep": self.keep,
            "avg_probability": round(self.avg_probability, 3),
        }
        if self.words:
            d["words"] = [w.to_dict() for w in self.words]
        return d


# ─── Classification logic ────────────────────────────────────────────


def _text_contains_phrase(text: str, phrases: list[str]) -> bool:
    """Check if normalized text contains any of the normalized phrases."""
    return text_contains_phrase(text, phrases)


def classify_segment(
    segment_dict: dict,
    text: str,
    words: list[WordTiming],
) -> ClassifiedSegment:
    """
    Classify a transcribed audio segment based on its text content.

    Args:
        segment_dict: Original segment from Stage 1 (id, start_ms, end_ms, type, duration_ms).
        text: Transcribed text from Whisper.
        words: Word-level timestamps from Whisper.

    Returns:
        ClassifiedSegment with type and keep fields set.
    """
    seg_id = segment_dict["id"]
    start_ms = segment_dict["start_ms"]
    end_ms = segment_dict["end_ms"]
    duration_ms = segment_dict["duration_ms"]
    original_type = segment_dict["type"]

    # Silence segments pass through unchanged
    if original_type == "silence":
        return ClassifiedSegment(
            id=seg_id,
            start_ms=start_ms,
            end_ms=end_ms,
            type="silence",
            duration_ms=duration_ms,
            text="",
            keep=False,
        )

    # Empty transcription — treat as silence
    stripped = text.strip()
    if not stripped:
        return ClassifiedSegment(
            id=seg_id,
            start_ms=start_ms,
            end_ms=end_ms,
            type="silence",
            duration_ms=duration_ms,
            text="",
            keep=False,
        )

    # Check classification in priority order
    seg_type = "recitation"
    keep = True

    if _text_contains_phrase(stripped, TAKBEER_PHRASES) and duration_ms <= TAKBEER_MAX_DURATION_MS:
        seg_type = "takbeer"
        keep = False
    elif _text_contains_phrase(stripped, AMEEN_PHRASES) and duration_ms <= TAKBEER_MAX_DURATION_MS:
        seg_type = "ameen"
        keep = False
    elif _text_contains_phrase(stripped, TASHAHHUD_PHRASES):
        seg_type = "tashahhud"
        keep = False
    elif _text_contains_phrase(stripped, PRAYER_MOVEMENT_PHRASES):
        seg_type = "prayer_movement"
        keep = False
    else:
        # Check if text is predominantly Arabic (Arabic Unicode range U+0600-U+06FF)
        arabic_chars = len(re.findall(r'[\u0600-\u06FF]', stripped))
        total_alpha = len(re.findall(r'[a-zA-Z\u0600-\u06FF]', stripped))
        arabic_ratio = arabic_chars / max(total_alpha, 1)

        # Only classify as non-Arabic speech when there is substantial text
        # AND almost no Arabic characters.  Whisper can produce mixed-script
        # output for genuine Arabic recitation, so we err on the side of
        # keeping segments and letting Stage 3 ayah matching reject them.
        if arabic_ratio < 0.5 and total_alpha >= 10 and arabic_chars < 5:
            seg_type = "speech"
            keep = False
            print(
                f"    [speech] seg {seg_id}: arabic_ratio={arabic_ratio:.2f} "
                f"({arabic_chars}/{total_alpha} chars)"
            )
        else:
            # Default: recitation (Quran text matching happens in Stage 3)
            seg_type = "recitation"
            keep = True

    # Calculate average word probability
    avg_prob = 0.0
    if words:
        avg_prob = sum(w.probability for w in words) / len(words)

    # Probability-based filter: reject low-confidence "recitation" segments.
    # Real Quran recitation has avg_word_probability >= 0.95; garbled or
    # hallucinated transcriptions (English speech, dua, prayer movements
    # that Whisper forced into Arabic) score well below 0.90.
    if seg_type == "recitation" and keep and words and avg_prob < MIN_RECITATION_PROBABILITY:
        seg_type = "uncertain"
        keep = False
        text_preview = stripped[:60]
        print(
            f"    [uncertain] seg {seg_id}: avg_prob={avg_prob:.3f} "
            f"({len(words)} words) '{text_preview}...'"
        )

    return ClassifiedSegment(
        id=seg_id,
        start_ms=start_ms,
        end_ms=end_ms,
        type=seg_type,
        duration_ms=duration_ms,
        text=stripped,
        keep=keep,
        avg_probability=avg_prob,
        words=words,
    )


# ─── CUDA / DLL helpers ──────────────────────────────────────────────

_nvidia_dirs_registered = False


def _register_nvidia_dll_dirs():
    """Register NVIDIA pip-package DLL directories on Windows.

    Packages like ``nvidia-cublas-cu12`` install DLLs under
    ``site-packages/nvidia/<lib>/bin/``.  CTranslate2 loads cuBLAS via
    the system DLL search order, so we prepend these directories to PATH
    (``os.add_dll_directory`` alone isn't enough because CTranslate2's
    native code uses ``LoadLibrary`` which follows PATH but not the
    Python-specific DLL directory list).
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
                # Add to PATH so LoadLibrary can find the DLLs
                if bin_dir not in os.environ.get("PATH", ""):
                    os.environ["PATH"] = bin_dir + os.pathsep + os.environ.get("PATH", "")
                    added.append(bin_dir)
                # Also register via add_dll_directory for completeness
                try:
                    os.add_dll_directory(bin_dir)
                except OSError:
                    pass

    if added:
        print(f"  Registered {len(added)} NVIDIA DLL directories")


def _detect_cuda_device() -> str:
    """Detect whether CUDA is available, preferring CTranslate2's own check.

    Returns ``"cuda"`` or ``"cpu"``.
    """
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


# ─── Whisper transcription ───────────────────────────────────────────


def _load_model(config: dict):
    """Load the faster-whisper model from config settings."""
    import os
    import sys
    from pathlib import Path

    # On Windows, NVIDIA pip packages (nvidia-cublas-cu12, etc.) install DLLs
    # in site-packages/nvidia/*/bin/ which isn't on the default DLL search
    # path.  Register those directories so CTranslate2 can find cublas64_12.dll.
    if sys.platform == "win32":
        _register_nvidia_dll_dirs()

    from faster_whisper import WhisperModel

    whisper_cfg = config.get("whisper", {})
    model_name = whisper_cfg.get("model", "tarteel-ai/whisper-base-ar-quran")
    device = whisper_cfg.get("device", "auto")
    compute_type = whisper_cfg.get("compute_type", "int8")

    # Auto-detect device — try CTranslate2 first (works even when PyTorch
    # is CPU-only), fall back to PyTorch, then default to CPU.
    if device == "auto":
        device = _detect_cuda_device()

    # CPU doesn't support float16
    if device == "cpu" and compute_type == "float16":
        compute_type = "int8"

    # If the user passed a local CT2 directory, trust them and load directly.
    if Path(model_name).is_dir() and (Path(model_name) / "model.bin").exists():
        print(f"  Loading Whisper model (local CT2): {model_name} "
              f"(device={device}, compute={compute_type})")
        return WhisperModel(model_name, device=device, compute_type=compute_type)

    # Otherwise the model_name is an HF repo id. faster-whisper only loads
    # CTranslate2 layouts, and the Tarteel fine-tunes ship as transformers
    # weights — so we always convert to CT2 and cache the result.
    ct2_path = _ensure_ct2_model(model_name, quantization="int8")

    print(f"  Loading Whisper model: {ct2_path} "
          f"(device={device}, compute={compute_type})")
    return WhisperModel(str(ct2_path), device=device, compute_type=compute_type)


def _ct2_cache_root() -> "Path":
    """Directory where we store CTranslate2-converted whisper models.

    Prefers $HF_HOME/ct2 when set (keeps everything in one cache), falls back
    to ~/.cache/qvp/ct2 otherwise. Creating dirs is the caller's job.
    """
    import os
    from pathlib import Path
    hf_home = os.environ.get("HF_HOME", "")
    if hf_home:
        return Path(hf_home) / "ct2"
    return Path.home() / ".cache" / "qvp" / "ct2"


def _ensure_ct2_model(repo_id: str, *, quantization: str = "int8") -> "Path":
    """Download a transformers-format whisper model from HF, convert it to
    CTranslate2, cache the result, and return the cache path. Idempotent —
    returns immediately if the converted model is already on disk."""
    import shutil
    from pathlib import Path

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

    # Some whisper fine-tunes only ship a slow tokenizer — regenerate the
    # fast tokenizer.json from it so faster-whisper doesn't fall back to
    # openai/whisper-tiny's vocab (different special-token IDs → silent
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


def transcribe_audio_segment(
    model,
    full_audio: AudioSegment,
    segment_dict: dict,
    language: str = "ar",
) -> tuple[str, list[WordTiming]]:
    """
    Transcribe a single audio segment using faster-whisper.

    Extracts the audio slice, writes it to a temp WAV, runs Whisper,
    and returns the text and word-level timestamps.

    Word timestamps are converted to absolute times (relative to the
    full audio, not the segment slice).

    Args:
        model: Loaded WhisperModel instance.
        full_audio: The complete audio file as an AudioSegment.
        segment_dict: Segment with start_ms and end_ms.
        language: Language code for Whisper.

    Returns:
        (text, words) — full text and list of WordTiming objects.
    """
    start_ms = segment_dict["start_ms"]
    end_ms = segment_dict["end_ms"]

    # Extract audio slice
    audio_slice = full_audio[start_ms:end_ms]

    # Write to temp WAV for faster-whisper
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_path = tmp.name
    try:
        audio_slice.export(tmp_path, format="wav")

        # Transcribe with word timestamps
        whisper_segments, _info = model.transcribe(
            tmp_path,
            language=language,
            word_timestamps=True,
            task="transcribe",
        )

        # Collect text and words from the generator
        full_text_parts = []
        words = []

        for wseg in whisper_segments:
            full_text_parts.append(wseg.text.strip())
            if wseg.words:
                for w in wseg.words:
                    # Convert from segment-relative seconds to absolute seconds
                    abs_start = w.start + (start_ms / 1000.0)
                    abs_end = w.end + (start_ms / 1000.0)
                    words.append(
                        WordTiming(
                            word=w.word.strip(),
                            start=abs_start,
                            end=abs_end,
                            probability=w.probability,
                        )
                    )

        full_text = " ".join(full_text_parts)
        return full_text, words
    finally:
        os.unlink(tmp_path)


# ─── Pure classification (no Whisper) ─────────────────────────────────


def classify_segments(segments: list[dict], transcriptions: list[tuple[str, list[WordTiming]]]) -> list[ClassifiedSegment]:
    """
    Classify pre-transcribed segments. Pure function — no I/O.

    Args:
        segments: Stage 1 segment dicts.
        transcriptions: Parallel list of (text, words) for each audio segment.
            Silence segments should have ("", []).

    Returns:
        List of ClassifiedSegment objects with sequential IDs.
    """
    classified = []
    tx_idx = 0

    for seg in segments:
        if seg["type"] == "silence":
            text, words = "", []
        else:
            text, words = transcriptions[tx_idx]
            tx_idx += 1

        cs = classify_segment(seg, text, words)
        classified.append(cs)

    # Re-assign sequential IDs
    for i, cs in enumerate(classified):
        cs.id = i

    return classified


# ─── Entry point ──────────────────────────────────────────────────────


def transcribe_segments(
    config: dict,
    segments: list[dict],
    audio: AudioSegment | None = None,
) -> list[dict]:
    """
    Main entry point for Stage 2a. Called by pipeline.py.

    Loads Whisper model, transcribes each audio segment, classifies
    segments, saves classified_segments.json, and returns the list.

    Args:
        config: Full pipeline config dict.
        segments: Stage 1 output — list of segment dicts.
        audio: Pre-loaded AudioSegment. When provided the audio is
            used directly, avoiding a redundant disk read. If *None*,
            the audio is loaded from ``config["input_audio"]``.

    Returns:
        List of classified segment dicts.
    """
    audio_path = config["input_audio"]
    whisper_cfg = config.get("whisper", {})
    language = whisper_cfg.get("language", "ar")

    if audio is not None:
        print(f"  Using pre-loaded audio (skipping disk read)")
        full_audio = audio
    else:
        print(f"  Loading audio: {audio_path}")
        full_audio = AudioSegment.from_file(audio_path)

    # Load Whisper model
    model = _load_model(config)

    # Transcribe each audio segment
    audio_segments = [s for s in segments if s["type"] == "audio"]
    print(f"  Transcribing {len(audio_segments)} audio segments...")

    transcriptions = []
    for i, seg in enumerate(audio_segments):
        duration_s = seg["duration_ms"] / 1000
        print(f"    [{i + 1}/{len(audio_segments)}] Segment {seg['id']} ({duration_s:.1f}s)")
        text, words = transcribe_audio_segment(model, full_audio, seg, language)
        if text:
            print(f"      -> {text[:80]}{'...' if len(text) > 80 else ''}")
        transcriptions.append((text, words))

    # Release Whisper model and flush GPU memory.  We avoid `del model`
    # because CTranslate2's CUDA destructor can crash (0xC0000005) on Windows
    # when forced to run synchronously.  Dropping the reference first, then
    # flushing the CUDA cache separately, prevents both 0xC0000005 and the
    # 0xC0000409 (stack buffer overrun) that occurs when Stage 3 allocates
    # into stale GPU memory.
    model = None

    import gc
    gc.collect()
    device = config.get("whisper", {}).get("device", "auto")
    if device == "auto" or device == "cuda":
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    # Classify all segments
    classified = classify_segments(segments, transcriptions)
    classified_dicts = [cs.to_dict() for cs in classified]

    # Summary stats
    type_counts = {}
    for cs in classified:
        type_counts[cs.type] = type_counts.get(cs.type, 0) + 1

    summary_parts = [f"{count} {t}" for t, count in sorted(type_counts.items())]
    print(f"  Classified {len(classified)} segments: {', '.join(summary_parts)}")

    recitation_segs = [cs for cs in classified if cs.type == "recitation"]
    total_recitation_s = sum(cs.duration_ms for cs in recitation_segs) / 1000
    print(f"  Total recitation: {total_recitation_s:.1f}s across {len(recitation_segs)} segments")

    speech_segs = [cs for cs in classified if cs.type == "speech"]
    if speech_segs:
        print(f"  NOTE: {len(speech_segs)} segments classified as non-Arabic speech (filtered out):")
        for cs in speech_segs:
            snippet = cs.text[:60].replace("\n", " ")
            print(f"    seg {cs.id}: '{snippet}...'")

    uncertain_segs = [cs for cs in classified if cs.type == "uncertain"]
    if uncertain_segs:
        print(f"  NOTE: {len(uncertain_segs)} segments classified as uncertain (low probability, filtered out):")
        for cs in uncertain_segs:
            snippet = cs.text[:60].replace("\n", " ")
            print(f"    seg {cs.id}: avg_prob={cs.avg_probability:.3f} '{snippet}...'")

    # Save classified_segments.json
    output_dir = config.get("output", {}).get("directory", "output/")
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "classified_segments.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(classified_dicts, f, indent=2, ensure_ascii=False)
    print(f"  Saved: {output_path}")

    return classified_dicts
