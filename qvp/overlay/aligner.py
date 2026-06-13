"""Corpus-wide local alignment — the accuracy core.

Locates which ayahs were recited, and where, by aligning the Whisper word
stream against the flat Quran corpus (see :mod:`qvp.overlay.corpus`).

Pipeline:

1. **Segment** the transcript at large time gaps (ruku/sujood/movement
   create natural breaks), bounding the work per region.
2. **Seed** each segment by looking up its n-grams in the corpus index to
   find the candidate corpus region (diagonal voting).
3. **Align** the segment to that region with Smith–Waterman local
   alignment, so reciter slips and ASR errors are absorbed by gaps and the
   alignment naturally starts/stops where the recitation does.
4. **Label** each matched word with its ``(surah, ayah)`` and group
   consecutive words into :class:`AyahSpan` objects.

Segments that don't align to contiguous Quran above threshold are *not*
emitted — that is the skip-non-recitation behaviour, for free.
"""

from __future__ import annotations

from dataclasses import dataclass

from qvp.overlay.corpus import Corpus, load_corpus
from qvp.overlay.spans import AyahSpan, Word
from qvp.quran.text_utils import normalize_arabic

# ---- Tunables ----------------------------------------------------------

# Split the transcript into independent regions wherever consecutive words
# are separated by more than this many seconds.  Breath pauses are shorter;
# ruku/sujood/movement gaps are longer.
GAP_SPLIT_S = 8.0

# Smith–Waterman scoring.
MATCH = 2
MISMATCH = -1
GAP = -1

# n-grams occurring in more corpus positions than this are non-distinctive
# (e.g. very common word sequences) and skipped as seeds.
MAX_SEED_OCCURRENCES = 120

# Diagonal band (in tokens) for grouping anchors that belong to the same
# contiguous corpus region.
DIAGONAL_BAND = 4

# Don't bother aligning a (sub)segment shorter than this many tokens.
MIN_REGION_TOKENS = 3

# A located corpus region must match at least this many tokens, and at least
# this fraction of its own aligned span, to be accepted as recitation.
MIN_REGION_MATCH = 3
MIN_REGION_MATCH_RATIO = 0.5

# An ayah span needs at least this confidence (matched/canonical) to be kept.
MIN_AYAH_CONFIDENCE = 0.30


@dataclass
class _Tok:
    """A normalized transcript token with the timing of its source word."""

    norm: str
    start_ms: int
    end_ms: int


def align_stream(
    word_stream: list[dict] | list[Word],
    corpus: Corpus | None = None,
    *,
    gap_split_s: float = GAP_SPLIT_S,
) -> list[AyahSpan]:
    """Align a Whisper word stream to the Quran, returning ordered ayah spans.

    Args:
        word_stream: Whisper words — dicts from ``full_transcriber`` or
            :class:`Word` instances.
        corpus: a prebuilt :class:`Corpus`; loaded on demand if omitted.
        gap_split_s: time-gap threshold for segmenting the transcript.

    Returns:
        ``AyahSpan`` objects in recitation order.  Non-recitation regions
        produce no spans.
    """
    if corpus is None:
        corpus = load_corpus()

    toks = _tokenize(word_stream)
    if not toks:
        return []

    spans: list[AyahSpan] = []
    for segment in _split_on_gaps(toks, gap_split_s):
        spans.extend(_align_segment(segment, corpus))
    return spans


# ---- Tokenization & segmentation --------------------------------------


def _tokenize(word_stream) -> list[_Tok]:
    """Flatten Whisper words into normalized tokens carrying their timing.

    A single Whisper "word" may normalize into multiple tokens; each shares
    the parent word's timing (good enough for span boundaries).
    """
    toks: list[_Tok] = []
    for raw in word_stream:
        w = raw if isinstance(raw, Word) else Word.from_stream(raw)
        norm = normalize_arabic(w.text)
        if not norm:
            continue
        parts = norm.split()
        for p in parts:
            toks.append(_Tok(p, w.start_ms, w.end_ms))
    return toks


def _split_on_gaps(toks: list[_Tok], gap_split_s: float) -> list[list[_Tok]]:
    """Split tokens into segments wherever a silent gap exceeds the threshold."""
    if not toks:
        return []
    gap_ms = gap_split_s * 1000
    segments: list[list[_Tok]] = []
    current = [toks[0]]
    for prev, cur in zip(toks, toks[1:], strict=False):
        if cur.start_ms - prev.end_ms > gap_ms:
            segments.append(current)
            current = [cur]
        else:
            current.append(cur)
    segments.append(current)
    return segments


# ---- Per-segment alignment --------------------------------------------


def _align_segment(seg: list[_Tok], corpus: Corpus) -> list[AyahSpan]:
    """Locate every contiguous corpus region inside one transcript segment.

    A single time-segment routinely spans *multiple* corpus regions — every
    rakat is Al-Fatiha followed by another surah, recited with only a breath
    between them.  So we don't assume one region: we find the best local
    alignment, emit its spans, then recurse on the unmatched head and tail
    until nothing aligns.  Non-recitation simply yields no region and drops
    out.
    """
    spans: list[AyahSpan] = []
    # Work stack of (lo, hi) half-open ranges into ``seg``.
    stack: list[tuple[int, int]] = [(0, len(seg))]
    guard = 0
    while stack:
        guard += 1
        if guard > 4 * len(seg) + 16:  # defensive: cannot loop, but cap anyway
            break
        lo, hi = stack.pop()
        sub = seg[lo:hi]
        if len(sub) < MIN_REGION_TOKENS:
            continue

        window = _seed_window(sub, corpus)
        if window is None:
            continue  # dhikr / noise / silence in this slice
        pairs = _smith_waterman(sub, corpus.tokens, *window)

        t_indices = [ti for ti, cj, _ in pairs if ti is not None and cj is not None]
        matched = len(t_indices)
        if matched < MIN_REGION_MATCH:
            continue
        a_lo, a_hi = min(t_indices), max(t_indices)
        if matched < MIN_REGION_MATCH_RATIO * (a_hi - a_lo + 1):
            continue

        spans.extend(_pairs_to_spans(pairs, sub, corpus))
        # Recurse on the unmatched head and tail (in seg coordinates).
        stack.append((lo, lo + a_lo))
        stack.append((lo + a_hi + 1, hi))

    return _clamp_overlaps(spans)


def _clamp_overlaps(spans: list[AyahSpan]) -> list[AyahSpan]:
    """Enforce monotonic, non-overlapping span timing.

    Sorts by start time, clamps each span's start to its predecessor's end,
    and drops spans whose duration collapses to zero or below (e.g. a span
    fully nested inside the previous one).
    """
    spans.sort(key=lambda s: s.start_ms)
    kept: list[AyahSpan] = []
    for cur in spans:
        if kept and cur.start_ms < kept[-1].end_ms:
            cur.start_ms = min(kept[-1].end_ms, cur.end_ms)
        if cur.start_ms >= cur.end_ms:
            continue
        kept.append(cur)
    return kept


def _seed_window(seg: list[_Tok], corpus: Corpus) -> tuple[int, int] | None:
    """Find the candidate corpus region for a segment via n-gram seeding.

    Returns a ``(lo, hi)`` corpus index window (padded), or ``None`` when the
    segment shares no distinctive n-gram with the corpus.
    """
    n = corpus.ngram_n
    if len(seg) < n:
        # The seed index only holds keys of exactly ``ngram_n`` tokens, so a
        # shorter segment can never seed.
        return None

    # Collect anchors: (transcript_index, corpus_position).
    anchors: list[tuple[int, int]] = []
    norms = [t.norm for t in seg]
    for ti in range(len(norms) - n + 1):
        key = tuple(norms[ti : ti + n])
        positions = corpus.seed_positions(key)
        if not positions or len(positions) > MAX_SEED_OCCURRENCES:
            continue
        for cj in positions:
            anchors.append((ti, cj))

    if not anchors:
        return None

    # Diagonal voting: the true region forms a near-constant diagonal
    # d = cj - ti.  Pick the band of diagonals holding the most anchors.
    best = _dominant_diagonal_anchors(anchors)
    if not best:
        return None

    c_positions = [cj for _, cj in best]
    pad = len(seg)  # cover unanchored head/tail
    lo = max(0, min(c_positions) - pad)
    hi = min(len(corpus.tokens), max(c_positions) + pad + 1)
    return lo, hi


def _dominant_diagonal_anchors(anchors: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Return the anchors lying on the densest diagonal band.

    Groups anchors by ``(cj - ti) // DIAGONAL_BAND`` and returns the members
    of the most populated bucket plus its two immediate neighbours (an
    effective band of up to ``3 * DIAGONAL_BAND`` diagonals), so minor indels
    that nudge the diagonal stay together.
    """
    if not anchors:
        return []
    buckets: dict[int, list[tuple[int, int]]] = {}
    for ti, cj in anchors:
        b = (cj - ti) // DIAGONAL_BAND
        buckets.setdefault(b, []).append((ti, cj))

    best_b = max(buckets, key=lambda b: len(buckets[b]))
    chosen = (
        buckets.get(best_b - 1, [])
        + buckets.get(best_b, [])
        + buckets.get(best_b + 1, [])
    )
    return chosen


def _smith_waterman(seg: list[_Tok], corpus_tokens, c_lo: int, c_hi: int):
    """Local alignment of a transcript segment to a corpus window.

    Returns a list of aligned ``(t_index, corpus_index, is_match)`` triples
    (either index may be ``None`` for a gap), covering only the locally
    optimal region.  ``is_match`` is True only for diagonal steps where the
    transcript and corpus tokens are identical after normalization —
    mismatched substitutions and gaps carry False.
    """
    a = [t.norm for t in seg]  # transcript
    b_tokens = corpus_tokens[c_lo:c_hi]
    b = [t.norm for t in b_tokens]  # corpus window
    m, n = len(a), len(b)
    if m == 0 or n == 0:
        return []

    # Score matrix with traceback.  0 = stop, 1 = diag, 2 = up(gap in b),
    # 3 = left(gap in a).
    H = [[0] * (n + 1) for _ in range(m + 1)]
    T = [[0] * (n + 1) for _ in range(m + 1)]
    best_val = 0
    best_i = best_j = 0

    for i in range(1, m + 1):
        ai = a[i - 1]
        Hi, Hprev = H[i], H[i - 1]
        Ti = T[i]
        for j in range(1, n + 1):
            sub = MATCH if ai == b[j - 1] else MISMATCH
            diag = Hprev[j - 1] + sub
            up = Hprev[j] + GAP
            left = Hi[j - 1] + GAP
            best = 0
            tb = 0
            if diag > best:
                best, tb = diag, 1
            if up > best:
                best, tb = up, 2
            if left > best:
                best, tb = left, 3
            Hi[j] = best
            Ti[j] = tb
            if best > best_val:
                best_val, best_i, best_j = best, i, j

    # Traceback from the best cell to the first zero.
    pairs: list[tuple[int | None, int | None, bool]] = []
    i, j = best_i, best_j
    while i > 0 and j > 0 and H[i][j] > 0:
        tb = T[i][j]
        if tb == 1:
            pairs.append((i - 1, c_lo + j - 1, a[i - 1] == b[j - 1]))
            i, j = i - 1, j - 1
        elif tb == 2:
            pairs.append((i - 1, None, False))
            i -= 1
        elif tb == 3:
            pairs.append((None, c_lo + j - 1, False))
            j -= 1
        else:
            break
    pairs.reverse()
    return pairs


def _pairs_to_spans(pairs, seg: list[_Tok], corpus: Corpus) -> list[AyahSpan]:
    """Group aligned pairs into per-ayah spans with timing and confidence."""
    # Accumulate, per (surah, ayah): matched corpus word indices + token times.
    groups: list[dict] = []
    cur_key: tuple[int, int] | None = None

    for t_idx, c_idx, is_match in pairs:
        if c_idx is None:
            continue  # gap in corpus (transcript insertion) — no label
        tok = corpus.tokens[c_idx]
        key = (tok.surah, tok.ayah)
        if key != cur_key:
            groups.append(
                {
                    "surah": tok.surah,
                    "ayah": tok.ayah,
                    "matched": set(),
                    "starts": [],
                    "ends": [],
                }
            )
            cur_key = key
        g = groups[-1]
        # A corpus word counts as matched only when the reciter actually
        # said it: the pair must carry a transcript token AND the tokens
        # must be identical after normalization.  Gaps (words the reciter
        # skipped) and substitutions still anchor timing/labels but must
        # not inflate confidence.
        if t_idx is not None and is_match:
            g["matched"].add(tok.word_index)
        if t_idx is not None:
            g["starts"].append(seg[t_idx].start_ms)
            g["ends"].append(seg[t_idx].end_ms)

    spans: list[AyahSpan] = []
    for g in groups:
        if not g["starts"]:
            continue  # corpus matched but no transcript timing — skip
        surah, ayah = g["surah"], g["ayah"]
        text = corpus.verse_text.get((surah, ayah), "")
        wc = len(normalize_arabic(text).split()) or 1
        matched = len(g["matched"])
        conf = min(1.0, matched / wc)
        if conf < MIN_AYAH_CONFIDENCE:
            continue
        spans.append(
            AyahSpan(
                surah=surah,
                ayah=ayah,
                start_ms=min(g["starts"]),
                end_ms=max(g["ends"]),
                confidence=round(conf, 3),
                word_count=wc,
                matched_words=matched,
                text=text,
            )
        )

    # Enforce monotonic, non-overlapping timing (defensive against jitter).
    return _clamp_overlaps(spans)
