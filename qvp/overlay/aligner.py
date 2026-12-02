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

from dataclasses import dataclass, replace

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
    _recover_disjoined_letters(spans, toks, corpus)
    _fill_missed_ayahs(spans, toks, corpus)
    return spans


# ---- Ayahs Whisper did not hear ----------------------------------------

# At most this many ayahs (and words) are filled between two found ayahs.
FILL_MAX_AYAHS = 3
FILL_MAX_WORDS = 40
# ...and only into a gap shorter than this (a longer one is not one breath
# of continuous recitation).
FILL_MAX_GAP_MS = 30_000
# Each filled word needs at least this much time.
FILL_MIN_MS_PER_WORD = 300
# A word longer than this has swallowed missed recitation; it keeps this much.
LONG_WORD_MS = 3000
LONG_WORD_KEEP_MS = 1500


def _words(text: str) -> list[str]:
    return normalize_arabic(text).split()


def _fill_missed_ayahs(spans: list[AyahSpan], toks: list[_Tok], corpus: Corpus) -> None:
    """Add ayahs skipped *inside* a recited passage (in place).

    A reciter recites a contiguous slice, so when 55:62 and 55:64 are found
    back to back, 55:63 was recited too -- Whisper just didn't transcribe it
    (silence in the word stream, or one word stretched over it).  The missing
    ayahs get the time between their neighbours, split by word count, at
    confidence 0 so the review screen flags them.

    First, a refrain heard right after an ayah whose ending is missing is
    given back to that ayah: in 54:37-39 ("... فذوقوا عذابي ونذر" / 38 /
    "فذوقوا عذابي ونذر") the heard refrain is 54:37's ending and the
    silence after it holds 38-39, not the other way round.
    """
    spans.sort(key=lambda s: s.start_ms)
    _return_refrains(spans, corpus)
    added: list[AyahSpan] = []
    for a, b in zip(spans, spans[1:], strict=False):
        if a.drop or b.drop or a.surah != b.surah:
            continue
        missing = [(a.surah, k) for k in range(a.ayah + 1, b.ayah)]
        if not missing or len(missing) > FILL_MAX_AYAHS:
            continue
        if any(m not in corpus.verse_text for m in missing):
            continue
        texts = [corpus.verse_text[m] for m in missing]
        counts = [max(1, len(_words(t))) for t in texts]
        if sum(counts) > FILL_MAX_WORDS or b.start_ms - a.end_ms > FILL_MAX_GAP_MS:
            continue
        lo, hi = a.end_ms, b.start_ms
        need = sum(counts) * FILL_MIN_MS_PER_WORD
        if hi - lo < need:
            # Borrow from a stretched word at either edge.
            first = next((t for t in toks if t.start_ms >= b.start_ms), None)
            if first and first.end_ms - first.start_ms > LONG_WORD_MS:
                hi = max(hi, first.end_ms - LONG_WORD_KEEP_MS)
            last = next((t for t in reversed(toks) if t.end_ms <= a.end_ms), None)
            if hi - lo < need and last and last.end_ms - last.start_ms > LONG_WORD_MS:
                lo = min(lo, last.start_ms + LONG_WORD_KEEP_MS)
        if hi - lo < need:
            continue
        a.end_ms, b.start_ms = min(a.end_ms, lo), max(b.start_ms, hi)
        t, total = lo, sum(counts)
        for (surah, ayah), text, n in zip(missing, texts, counts, strict=True):
            end = t + round((hi - lo) * n / total)
            added.append(
                AyahSpan(surah=surah, ayah=ayah, start_ms=t, end_ms=end,
                         confidence=0.0, word_count=n, matched_words=0, text=text)
            )
            t = end
        added[-1].end_ms = hi
    if added:
        spans.extend(added)
        spans.sort(key=lambda s: s.start_ms)


def _return_refrains(spans: list[AyahSpan], corpus: Corpus) -> None:
    """Give a refrain back to the ayah it ends (see :func:`_fill_missed_ayahs`)."""
    i = 0
    while i + 2 < len(spans):
        a, b, c = spans[i], spans[i + 1], spans[i + 2]
        same = a.surah == b.surah == c.surah and not (a.drop or b.drop or c.drop)
        if same and a.ayah + 2 <= b.ayah < c.ayah:
            # An identical ayah earlier in the gap (Ar-Rahman's refrain): the
            # one heard right after ``a`` is that one when the silence --
            # the missed ayahs -- comes after it, not before.
            twin = next(
                (k for k in range(a.ayah + 1, b.ayah)
                 if _words(corpus.verse_text.get((a.surah, k), "")) == _words(b.text)),
                None,
            )
            if twin is not None and c.start_ms - b.end_ms > b.start_ms - a.end_ms + 1000:
                b.ayah = twin
                continue
            tail = _words(b.text)
            words = _words(a.text)
            unheard = a.word_count - a.matched_words
            if (
                tail
                and len(words) > len(tail)
                and words[-len(tail):] == tail
                and unheard >= len(tail)
                and c.start_ms - b.end_ms >= (c.ayah - a.ayah - 1) * 2 * FILL_MIN_MS_PER_WORD
            ):
                a.end_ms = b.end_ms
                a.matched_words = min(a.word_count, a.matched_words + b.matched_words)
                a.confidence = round(a.matched_words / a.word_count, 3)
                del spans[i + 1]
                continue
        i += 1


# ---- Disjoined-letter openings (الم, طسم, حم ...) ----------------------

# Letters of the huruf muqatta'at (normalized forms).
_DISJOINED_LETTERS = set("المصركهيعطسحقن")
# The opening letters are drawn out ("Alif-Laam-Meem"); allow this much
# silence between them and the next ayah.
DISJOINED_MAX_GAP_MS = 4000


def _is_disjoined_ayah(text: str) -> bool:
    words = normalize_arabic(text).split()
    return (
        len(words) == 1
        and 2 <= len(words[0]) <= 5
        and set(words[0]) <= _DISJOINED_LETTERS
    )


def _edit_distance(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def _recover_disjoined_letters(
    spans: list[AyahSpan], toks: list[_Tok], corpus: Corpus
) -> None:
    """Add a missed one-word opening ayah such as 2:1 "الم" (in place).

    These ayahs are a single run of drawn-out letter names, which Whisper
    often hears as a neighbouring combination ("المر" for "الم").  Exact
    alignment cannot place a one-word ayah on a wrong word, so it is lost
    even though the next ayah is found.  When ``s:a+1`` is found, ``s:a`` is
    a disjoined-letters ayah that is not already there, and the transcript
    token right before it is within one edit of it, that token is taken as
    ``s:a`` -- at reduced confidence so the review screen flags it.
    """
    added: list[AyahSpan] = []
    for i, sp in enumerate(spans):
        key = (sp.surah, sp.ayah - 1)
        text = corpus.verse_text.get(key, "")
        if sp.ayah < 2 or not _is_disjoined_ayah(text):
            continue
        prev = spans[i - 1] if i else None
        if prev is not None and (prev.surah, prev.ayah) == key:
            continue  # already found right before
        before = [t for t in toks if t.end_ms <= sp.start_ms]
        if not before:
            continue
        tok = before[-1]
        if sp.start_ms - tok.end_ms > DISJOINED_MAX_GAP_MS:
            continue
        if _edit_distance(tok.norm, normalize_arabic(text)) > 1:
            continue
        if any(o.start_ms < tok.end_ms and tok.start_ms < o.end_ms for o in spans):
            continue  # the token already belongs to another ayah
        added.append(
            AyahSpan(
                surah=key[0],
                ayah=key[1],
                start_ms=tok.start_ms,
                end_ms=sp.start_ms,
                confidence=0.5,
                word_count=1,
                matched_words=0,
                text=text,
            )
        )
    if added:
        spans.extend(added)
        spans.sort(key=lambda x: x.start_ms)


# ---- Tokenization & segmentation --------------------------------------


def _no_overlap(spans: list[AyahSpan]) -> list[AyahSpan]:
    """Sort spans and remove overlaps without ever turning a span inside out.

    Normally the later span starts where the earlier one ends; when the earlier
    one runs past the later one's end (a broken word time), it is cut instead.
    """
    spans.sort(key=lambda s: s.start_ms)
    for prev, cur in zip(spans, spans[1:], strict=False):
        if cur.start_ms < prev.end_ms:
            if prev.end_ms < cur.end_ms:
                cur.start_ms = prev.end_ms
            else:
                prev.end_ms = max(prev.start_ms + 1, cur.start_ms)
    return spans


def _tame_long_ends(words: list[Word]) -> list[Word]:
    """End a word where the next starts if it runs past the next word's end.

    Some Whisper runtimes (transformers.js) occasionally give a word an end
    many seconds late; left alone it stretches its ayah over the next ones.
    """
    out = list(words)
    for i in range(len(out) - 1):
        w, nxt = out[i], out[i + 1]
        if w.end > nxt.end and nxt.start > w.start:
            out[i] = replace(w, end=nxt.start)
    return out


def _tokenize(word_stream) -> list[_Tok]:
    """Flatten Whisper words into normalized tokens carrying their timing.

    A single Whisper "word" may normalize into multiple tokens; each shares
    the parent word's timing (good enough for span boundaries).
    """
    toks: list[_Tok] = []
    words = [
        raw if isinstance(raw, Word) else Word.from_stream(raw) for raw in word_stream
    ]
    for w in _tame_long_ends(words):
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

        t_indices = [ti for ti, cj in pairs if ti is not None and cj is not None]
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

    return _no_overlap(spans)


def _seed_window(seg: list[_Tok], corpus: Corpus) -> tuple[int, int] | None:
    """Find the candidate corpus region for a segment via n-gram seeding.

    Returns a ``(lo, hi)`` corpus index window (padded), or ``None`` when the
    segment shares no distinctive n-gram with the corpus.
    """
    n = corpus.ngram_n
    if len(seg) < n:
        n = len(seg)
        if n == 0:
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

    Groups anchors by ``round((cj - ti) / DIAGONAL_BAND)`` and returns the
    members of the most populated bucket (plus its immediate neighbours), so
    minor indels that nudge the diagonal stay together.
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

    Returns a list of aligned ``(t_index, corpus_index)`` pairs (either may
    be ``None`` for a gap), covering only the locally optimal region.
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
    pairs: list[tuple[int | None, int | None]] = []
    i, j = best_i, best_j
    while i > 0 and j > 0 and H[i][j] > 0:
        tb = T[i][j]
        if tb == 1:
            pairs.append((i - 1, c_lo + j - 1))
            i, j = i - 1, j - 1
        elif tb == 2:
            pairs.append((i - 1, None))
            i -= 1
        elif tb == 3:
            pairs.append((None, c_lo + j - 1))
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

    for t_idx, c_idx in pairs:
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
        if t_idx is not None:
            # Only words that were heard count; corpus words the alignment
            # skipped over (not transcribed) lower the confidence.
            g["matched"].add(tok.word_index)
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
    return _no_overlap(spans)
