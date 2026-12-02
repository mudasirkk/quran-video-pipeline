"""Core data model for the overlay pipeline.

Three small dataclasses carry data between stages:

* ``Word``          — one transcribed word with a timestamp (ASR output).
* ``AyahSpan``      — a contiguous run of one ayah, located in the audio.
* ``RecitationRun`` — adjacent ayah spans merged into one uncut segment;
                      the unit the montage actually cuts on.

Everything is JSON-serializable via ``to_dict`` so each stage can write a
checkpoint and be re-run independently.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass
class Word:
    """A single transcribed word with timing, as emitted by Whisper.

    ``start``/``end`` are seconds (Whisper's native unit).  ``norm`` is the
    diacritic-stripped form used for matching; it is filled lazily by the
    aligner so callers can pass raw Whisper output.
    """

    text: str
    start: float
    end: float
    probability: float = 1.0
    norm: str = ""

    @property
    def start_ms(self) -> int:
        return int(round(self.start * 1000))

    @property
    def end_ms(self) -> int:
        return int(round(self.end * 1000))

    @classmethod
    def from_stream(cls, d: dict) -> Word:
        """Build from a ``full_transcriber`` word dict.

        Accepts both the canonical ``{text,start,end,probability}`` shape and
        a couple of common aliases (``word``/``confidence``) so it tolerates
        either Whisper backend.
        """
        text = d.get("text", d.get("word", ""))
        return cls(
            text=text,
            start=float(d.get("start", 0.0)),
            end=float(d.get("end", d.get("start", 0.0))),
            probability=float(d.get("probability", d.get("confidence", 1.0))),
        )


def _word_list(raw) -> list[list[int]] | None:
    """``[[start_ms, end_ms], ...]`` from untrusted JSON, or None."""
    if not isinstance(raw, list) or len(raw) > 2000:
        return None
    out = []
    for w in raw:
        try:
            a, b = int(w[0]), int(w[1])
        except (TypeError, ValueError, IndexError):
            return None
        out.append([a, max(a, b)])
    return out


@dataclass
class AyahSpan:
    """One ayah located in the audio.

    Produced by the aligner.  ``confidence`` is the fraction of the ayah's
    canonical words that were matched (0..1); low-confidence spans are the
    ones the review screen flags.
    """

    surah: int
    ayah: int
    start_ms: int
    end_ms: int
    confidence: float = 0.0
    word_count: int = 0  # canonical words in this ayah
    matched_words: int = 0  # how many were matched in the audio
    text: str = ""  # canonical Arabic (for rendering)
    drop: bool = False  # excluded from the montage (set in review)
    # [start_ms, end_ms] per canonical word (heard, or placed between heard
    # neighbours); None when unknown. Drives the opt-in word highlight.
    words: list[list[int]] | None = None

    @property
    def duration_ms(self) -> int:
        return max(0, self.end_ms - self.start_ms)

    @property
    def ref(self) -> str:
        return f"{self.surah}:{self.ayah}"

    def to_dict(self) -> dict:
        d = asdict(self)
        d["ref"] = self.ref
        d["duration_ms"] = self.duration_ms
        return d

    @classmethod
    def from_dict(cls, d: dict) -> AyahSpan:
        """Rebuild from a (possibly client-supplied) dict, defensively typed.

        Ignores derived keys like ``ref``/``duration_ms`` that ``to_dict``
        adds. Used to reload ``spans.json`` for the render stage and review.
        """
        return cls(
            surah=int(d["surah"]),
            ayah=int(d["ayah"]),
            start_ms=int(d.get("start_ms", 0)),
            end_ms=int(d.get("end_ms", 0)),
            confidence=float(d.get("confidence", 0.0)),
            word_count=int(d.get("word_count", 0)),
            matched_words=int(d.get("matched_words", 0)),
            text=d.get("text", ""),
            drop=bool(d.get("drop", False)),
            words=_word_list(d.get("words")),
        )


@dataclass
class RecitationRun:
    """Adjacent ayah spans with no meaningful gap, merged into one segment.

    The montage cuts on runs (not individual ayahs) so continuous recitation
    is never chopped mid-flow.  ``rakat`` is a derived label for the review
    UI, not load-bearing.
    """

    start_ms: int
    end_ms: int
    spans: list[AyahSpan] = field(default_factory=list)
    rakat: int | None = None

    @property
    def duration_ms(self) -> int:
        return max(0, self.end_ms - self.start_ms)

    @property
    def ayah_range(self) -> str:
        if not self.spans:
            return ""
        first, last = self.spans[0], self.spans[-1]
        return first.ref if first.ref == last.ref else f"{first.ref}-{last.ref}"

    def to_dict(self) -> dict:
        return {
            "start_ms": self.start_ms,
            "end_ms": self.end_ms,
            "duration_ms": self.duration_ms,
            "rakat": self.rakat,
            "ayah_range": self.ayah_range,
            "spans": [s.to_dict() for s in self.spans],
        }


def _fmt_ts(ms: int) -> str:
    """Format milliseconds as HH:MM:SS.mmm for the cuts.json EDL."""
    if ms < 0:
        ms = 0
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1_000)
    return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"


def build_edl(source: str, runs: list[RecitationRun]) -> dict:
    """Build the ``cuts.json`` edit-decision list from recitation runs.

    Lets the user re-trim their own camera footage to match the overlay,
    since both are generated from the same run list.
    """
    total = sum(r.duration_ms for r in runs)
    return {
        "source": source,
        "total_recitation": _fmt_ts(total),
        "runs": [
            {
                "i": _fmt_ts(r.start_ms),
                "o": _fmt_ts(r.end_ms),
                "rakat": r.rakat,
                "ayahs": r.ayah_range,
            }
            for r in runs
        ],
    }
