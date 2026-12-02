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
# A misheard word close to the corpus word (normalized Levenshtein
# similarity >= NEAR_MIN_SIMILARITY, both at least NEAR_MIN_LEN letters)
# scores this instead of a mismatch.
NEAR_MATCH = 1
NEAR_MIN_SIMILARITY = 0.6
NEAR_MIN_LEN = 3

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
    _open_rakats(spans, toks, corpus)
    return spans


# ---- Ayahs Whisper did not hear (or garbled) ---------------------------

# Gaps between two found ayahs of one surah are filled when they hold at
# most this many ayahs and last at most this long...
FILL_MAX_AYAHS = 60
FILL_MAX_GAP_MS = 300_000
# ...and are one stretch of recitation: no silence this long (ruku/sujood),
# no prayer dhikr, and a pace (time per missing word) at most this many times
# the reciter's own.
BREAK_SILENCE_MS = 20_000
BREAK_DHIKR = frozenset({"takbeer", "ruku", "rising", "sujood", "tashahhud", "salam"})
FILL_MAX_PACE = 2.5
DEFAULT_MS_PER_WORD = 700
# Each filled word needs at least this much time.
FILL_MIN_MS_PER_WORD = 300
# A word longer than this has swallowed missed recitation; it keeps this much.
LONG_WORD_MS = 3000
LONG_WORD_KEEP_MS = 1500


def _words(text: str) -> list[str]:
    return normalize_arabic(text).split()


def _reciter_pace(spans: list[AyahSpan]) -> float:
    """Median milliseconds per word over confidently found ayahs."""
    per = sorted(
        (s.end_ms - s.start_ms) / s.word_count
        for s in spans
        if s.confidence >= 0.8 and s.word_count >= 3
    )
    return per[len(per) // 2] if per else DEFAULT_MS_PER_WORD


def _fill_missed_ayahs(spans: list[AyahSpan], toks: list[_Tok], corpus: Corpus) -> None:
    """Add ayahs skipped *inside* a recited passage (in place).

    A reciter recites a contiguous slice, so when 55:62 and 55:64 are found
    back to back, 55:63 was recited too -- Whisper didn't transcribe it
    (silence in the word stream, or one word stretched over it), or on a hard
    recording garbled it beyond exact matching.  The heard words between the
    two found ayahs are aligned end to end against just the missing ayahs
    (near matches count); each missing ayah takes the time of its matched
    words, and ayahs with none are placed in proportion to their length.
    Confidence is the share of their words matched, so the review screen
    flags guesses.

    First, a refrain heard right after an ayah whose ending is missing is
    given back to that ayah: in 54:37-39 ("... فذوقوا عذابي ونذر" / 38 /
    "فذوقوا عذابي ونذر") the heard refrain is 54:37's ending and the
    silence after it holds 38-39, not the other way round.
    """
    spans.sort(key=lambda s: s.start_ms)
    _return_refrains(spans, toks, corpus)
    pace = _reciter_pace(spans)
    added: list[AyahSpan] = []
    for a, b in zip(spans, spans[1:], strict=False):
        if a.drop or b.drop:
            continue
        missing = _between(a, b, corpus)
        if not missing or len(missing) > FILL_MAX_AYAHS:
            continue
        texts = [corpus.verse_text[m] for m in missing]
        words = [_words(t) or ["_"] for t in texts]
        n_words = sum(len(w) for w in words)
        lo, hi = a.end_ms, b.start_ms
        if hi - lo > FILL_MAX_GAP_MS:
            continue
        if hi - lo > BREAK_SILENCE_MS and hi - lo > n_words * pace * FILL_MAX_PACE:
            continue  # too slow for these words: a prayer break, not recitation
            # (short gaps may be slow from a repeated ayah)
        gap = [t for t in toks if t.start_ms >= lo and t.end_ms <= hi]
        if not _one_stretch(lo, hi, gap):
            continue
        need = n_words * FILL_MIN_MS_PER_WORD
        if hi - lo < need:
            lo, hi = _borrow_from_long_words(lo, hi, need, toks)
            if hi - lo < need:
                continue
        a.end_ms, b.start_ms = min(a.end_ms, lo), max(b.start_ms, hi)
        added.extend(_place_missing(missing, texts, words, gap, lo, hi))
    added.extend(_finish_fatiha(spans, toks, corpus))
    if added:
        spans.extend(added)
        spans.sort(key=lambda s: s.start_ms)


def _finish_fatiha(
    spans: list[AyahSpan], toks: list[_Tok], corpus: Corpus
) -> list[AyahSpan]:
    """Complete an Al-Fatiha that stops early on a stretched word.

    Al-Fatiha is always recited in full.  When its last found ayah (say 1:6)
    is not followed by the rest and its last word was stretched over many
    seconds, Whisper skipped the remaining ayahs there.
    """
    out: list[AyahSpan] = []
    for i, a in enumerate(spans):
        if a.surah != 1 or a.ayah >= 7 or a.drop:
            continue
        nxt = spans[i + 1] if i + 1 < len(spans) else None
        if nxt is not None and nxt.surah == 1 and nxt.ayah > a.ayah:
            continue
        lo, hi = _heard_end(a, toks), a.end_ms
        missing = [(1, k) for k in range(a.ayah + 1, 8)]
        texts = [corpus.verse_text[m] for m in missing]
        words = [_words(t) or ["_"] for t in texts]
        if hi - lo < sum(len(w) for w in words) * FILL_MIN_MS_PER_WORD:
            continue
        a.end_ms = lo
        out.extend(_place_missing(missing, texts, words, [], lo, hi))
    return out


def _between(a: AyahSpan, b: AyahSpan, corpus: Corpus) -> list[tuple[int, int]]:
    """Ayahs recited between ``a`` and ``b`` if they are one passage.

    Within a surah, or running on into the next one (the end of 29, then
    30:1 "الم" and 30:2 before the found 30:3).  Al-Fatiha is never a passage
    to fill into: it starts a rakat.
    """
    vt = corpus.verse_text
    if a.surah == b.surah:
        return (
            [(a.surah, k) for k in range(a.ayah + 1, b.ayah)] if b.ayah > a.ayah else []
        )
    if 1 in (a.surah, b.surah) or b.surah != a.surah + 1:
        return []
    out = []
    k = a.ayah + 1
    while (a.surah, k) in vt:
        out.append((a.surah, k))
        k += 1
    return out + [(b.surah, k) for k in range(1, b.ayah)]


def _one_stretch(lo: int, hi: int, gap: list[_Tok]) -> bool:
    """True when ``lo``..``hi`` is continuous recitation, not a prayer break."""
    from qvp.overlay.dhikr import classify_dhikr

    edges = [lo] + [x for t in gap for x in (t.start_ms, t.end_ms)] + [hi]
    if any(
        q - p > BREAK_SILENCE_MS for p, q in zip(edges[::2], edges[1::2], strict=False)
    ):
        return False
    return not (gap and classify_dhikr(" ".join(t.norm for t in gap)) in BREAK_DHIKR)


def _borrow_from_long_words(
    lo: int, hi: int, need: int, toks: list[_Tok]
) -> tuple[int, int]:
    """Widen ``lo``..``hi`` into a stretched word at either edge."""
    first = next((t for t in toks if t.start_ms >= hi), None)
    if first and first.end_ms - first.start_ms > LONG_WORD_MS:
        hi = max(hi, first.end_ms - LONG_WORD_KEEP_MS)
    last = next((t for t in reversed(toks) if t.end_ms <= lo), None)
    if hi - lo < need and last and last.end_ms - last.start_ms > LONG_WORD_MS:
        lo = min(lo, last.start_ms + LONG_WORD_KEEP_MS)
    return lo, hi


def _timeline(points: list[tuple[int, int]], hi: int):
    """``at(pos)``: time of word position ``pos`` from monotonic anchor points."""

    def at(pos: int) -> int:
        for (p0, t0), (p1, t1) in zip(points, points[1:], strict=False):
            if p0 <= pos <= p1:
                return (
                    t0 if p1 == p0 else round(t0 + (t1 - t0) * (pos - p0) / (p1 - p0))
                )
        return hi

    return at


def word_times(
    start: int, end: int, n: int, known: dict[int, tuple[int, int]]
) -> list[list[int]]:
    """``[start, end]`` for each of ``n`` words: heard ones as heard, the rest
    spread between their heard neighbours (or the ayah's edges)."""
    points = [(0, start)]
    for k in sorted(known):
        s, e = known[k]
        if points[-1][0] <= k and points[-1][1] <= s and s <= e <= end:
            points += [(k, s), (k + 1, e)]
    points.append((n, end))
    at = _timeline(points, end)
    return [[at(k), max(at(k), at(k + 1))] for k in range(n)]


def _place_missing(
    missing, texts, words, gap: list[_Tok], lo: int, hi: int
) -> list[AyahSpan]:
    """Time the missing ayahs from the heard words between ``lo`` and ``hi``."""
    flat = [w for ws in words for w in ws]
    n = len(flat)
    # Anchor points: corpus word position -> time, from words that (nearly)
    # matched; positions in between are interpolated.
    points = [(0, lo)]
    hits: set[int] = set()
    for wi, ti in _global_align([t.norm for t in gap], flat):
        t = gap[ti]
        if points[-1][0] <= wi and points[-1][1] <= t.start_ms and t.end_ms <= hi:
            points.append((wi, t.start_ms))
            points.append((wi + 1, t.end_ms))
            hits.add(wi)
    points.append((n, hi))
    at = _timeline(points, hi)

    out, pos = [], 0
    for (surah, ayah), text, ws in zip(missing, texts, words, strict=True):
        start, end = at(pos), at(pos + len(ws))
        matched = sum(1 for k in range(pos, pos + len(ws)) if k in hits)
        out.append(
            AyahSpan(
                surah=surah,
                ayah=ayah,
                start_ms=start,
                end_ms=max(end, start + 1),
                confidence=round(matched / len(ws), 3),
                word_count=len(ws),
                matched_words=matched,
                text=text,
                words=[
                    [at(k), max(at(k), at(k + 1))] for k in range(pos, pos + len(ws))
                ],
            )
        )
        pos += len(ws)
    return out


def _global_align(heard: list[str], corpus_words: list[str]) -> list[tuple[int, int]]:
    """End-to-end alignment; returns (corpus_word, heard_word) pairs that match."""
    return _align_words(heard, corpus_words)[0]


def _align_words(
    heard: list[str], corpus_words: list[str], *, free_heard_ends: bool = False
) -> tuple[list[tuple[int, int]], int]:
    """Align all of ``corpus_words`` to ``heard``; ``(matching pairs, score)``.

    With ``free_heard_ends`` the heard words before and after the match cost
    nothing (the corpus words sit somewhere inside a longer stretch).
    """
    m, n = len(heard), len(corpus_words)
    if not m or not n:
        return [], n * GAP
    near = _near_matches(heard, corpus_words)

    def score(i: int, j: int) -> int:
        h, c = heard[i], corpus_words[j]
        return MATCH if h == c else NEAR_MATCH if c in near.get(h, ()) else MISMATCH

    H = [[0] * (n + 1) for _ in range(m + 1)]
    T = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        H[i][0], T[i][0] = (0 if free_heard_ends else i * GAP), 2
    for j in range(1, n + 1):
        H[0][j], T[0][j] = j * GAP, 3
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            d = H[i - 1][j - 1] + score(i - 1, j - 1)
            u = H[i - 1][j] + GAP
            left = H[i][j - 1] + GAP
            H[i][j], T[i][j] = max((d, 1), (u, 2), (left, 3))
    i = max(range(m + 1), key=lambda k: H[k][n]) if free_heard_ends else m
    best = H[i][n]
    pairs = []
    j = n
    while j > 0 and (i > 0 or not free_heard_ends):
        if i == 0:
            j -= 1
            continue
        tb = T[i][j]
        if tb == 1:
            if score(i - 1, j - 1) > 0:
                pairs.append((j - 1, i - 1))
            i, j = i - 1, j - 1
        elif tb == 2:
            i -= 1
        else:
            j -= 1
    pairs.reverse()
    return pairs, best


# ---- Rakat openings (garbled Al-Fatiha / first ayahs) -------------------

# A recovered Al-Fatiha needs this many of its words matched (exactly or
# nearly), and the opening ayahs this share of theirs.
OPEN_FATIHA_MIN_WORDS = 4
OPEN_PASSAGE_MIN_SHARE = 0.2
# Al-Fatiha after the Basmala: 1:2-1:7.
_FATIHA = [(1, k) for k in range(2, 8)]


def _open_rakats(spans: list[AyahSpan], toks: list[_Tok], corpus: Corpus) -> None:
    """Recover a rakat's garbled opening before its first found ayah (in place).

    Every rakat is Al-Fatiha, then the surah from where the reciter left off.
    On a hard recording both can be too garbled to align locally, so the
    first ayah found is some way in (27:6 at 1:10).  The heard words before
    it are aligned against Al-Fatiha, if no Fatiha was found, and the rest
    against the surah's preceding ayahs, trying each start and keeping the
    best-scoring one.  Recovered ayahs are flagged by their confidence.
    """
    pace = _reciter_pace(spans)
    added: list[AyahSpan] = []
    for i, b in enumerate(spans):
        if b.surah == 1 or b.drop or b.ayah == 1:
            continue
        prev = spans[i - 1] if i else None
        fatiha_before = prev is not None and prev.surah == 1
        if prev is not None and not fatiha_before and _continues(prev, b, toks):
            continue  # b carries on prev's passage, not a new rakat
        lo = prev.end_ms if prev is not None else 0
        lead = [t for t in toks if lo <= t.start_ms and t.end_ms <= b.start_ms]
        lead = _since_last_break(lead)
        if not lead:
            continue
        if not fatiha_before:
            fat, lead = _recover_fatiha(lead, corpus)
            if not fat:
                continue
            added.extend(fat)
            lo = fat[-1].end_ms
        added.extend(_recover_passage_start(b, lead, lo, pace, corpus))
    if added:
        spans.extend(added)
        spans.sort(key=lambda s: s.start_ms)


def _continues(prev: AyahSpan, b: AyahSpan, toks: list[_Tok]) -> bool:
    """True when nothing between ``prev`` and ``b`` looks like a prayer break."""
    if b.start_ms - prev.end_ms > BREAK_SILENCE_MS:
        return False
    gap = [t for t in toks if prev.end_ms <= t.start_ms and t.end_ms <= b.start_ms]
    return _one_stretch(prev.end_ms, b.start_ms, gap)


def _since_last_break(lead: list[_Tok]) -> list[_Tok]:
    """The heard words after the last long silence (the rakat's standing)."""
    for k in range(len(lead) - 1, 0, -1):
        if lead[k].start_ms - lead[k - 1].end_ms > BREAK_SILENCE_MS:
            return lead[k:]
    return lead


def _recover_fatiha(
    lead: list[_Tok], corpus: Corpus
) -> tuple[list[AyahSpan], list[_Tok]]:
    """Al-Fatiha inside ``lead``; returns its spans and the words after it."""
    texts = [corpus.verse_text[m] for m in _FATIHA]
    words = [_words(t) for t in texts]
    flat = [w for ws in words for w in ws]
    pairs, _ = _align_words([t.norm for t in lead], flat, free_heard_ends=True)
    # Enough words, in order, from its start through to its end.
    start_words = len(words[0]) + len(words[1])  # 1:2-1:3
    end_words = len(flat) - len(words[-1]) - len(words[-2])  # 1:6-1:7
    if (
        len(pairs) < OPEN_FATIHA_MIN_WORDS
        or pairs[0][0] >= start_words
        or pairs[-1][0] < end_words
    ):
        return [], lead
    first, last = pairs[0][1], pairs[-1][1]
    lo, hi = lead[first].start_ms, lead[last].end_ms
    fat = _place_missing(_FATIHA, texts, words, lead[first : last + 1], lo, hi)
    return fat, lead[last + 1 :]


def _recover_passage_start(
    b: AyahSpan, lead: list[_Tok], lo: int, pace: float, corpus: Corpus
) -> list[AyahSpan]:
    """The ayahs of ``b``'s surah recited between ``lo`` and ``b``."""
    hi = b.start_ms
    if not lead or hi - lo < 2 * FILL_MIN_MS_PER_WORD * 3:
        return []
    heard = [t.norm for t in lead]
    best = None
    for start in range(b.ayah - 1, max(0, b.ayah - 1 - FILL_MAX_AYAHS), -1):
        missing = [(b.surah, k) for k in range(start, b.ayah)]
        texts = [corpus.verse_text[m] for m in missing]
        words = [_words(t) or ["_"] for t in texts]
        n = sum(len(w) for w in words)
        if (hi - lo) > n * pace * FILL_MAX_PACE:
            continue  # too few words for this much time: start earlier
        if (hi - lo) < n * FILL_MIN_MS_PER_WORD:
            break  # too many words for the time: earlier starts only get worse
        pairs, score = _align_words(heard, [w for ws in words for w in ws])
        if best is None or score > best[0]:
            best = (score, missing, texts, words, len(pairs), n)
    if best is None:
        return []
    _, missing, texts, words, hits, n = best
    if hits < max(2, OPEN_PASSAGE_MIN_SHARE * n):
        return []
    return _place_missing(missing, texts, words, lead, lo, hi)


def _heard_end(span: AyahSpan, toks: list[_Tok]) -> int:
    """Where ``span`` really ends: a stretched last word holds silence."""
    last = next((t for t in reversed(toks) if t.end_ms <= span.end_ms), None)
    if (
        last
        and last.end_ms == span.end_ms
        and last.end_ms - last.start_ms > LONG_WORD_MS
    ):
        return max(span.start_ms, last.start_ms + LONG_WORD_KEEP_MS)
    return span.end_ms


def _return_refrains(spans: list[AyahSpan], toks: list[_Tok], corpus: Corpus) -> None:
    """Give a refrain back to the ayah it ends (see :func:`_fill_missed_ayahs`).

    "Silence after the refrain" includes a last word stretched over it (the
    browser's Whisper does that where the desktop one leaves a gap).
    """
    i = 0
    while i + 2 < len(spans):
        a, b, c = spans[i], spans[i + 1], spans[i + 2]
        same = a.surah == b.surah == c.surah and not (a.drop or b.drop or c.drop)
        if same and a.ayah + 2 <= b.ayah < c.ayah:
            after = c.start_ms - _heard_end(b, toks)
            # An identical ayah earlier in the gap (Ar-Rahman's refrain): the
            # one heard right after ``a`` is that one when the silence --
            # the missed ayahs -- comes after it, not before.
            twin = next(
                (
                    k
                    for k in range(a.ayah + 1, b.ayah)
                    if _words(corpus.verse_text.get((a.surah, k), "")) == _words(b.text)
                ),
                None,
            )
            if twin is not None and after > b.start_ms - a.end_ms + 1000:
                b.ayah = twin
                continue
            tail = _words(b.text)
            words = _words(a.text)
            unheard = a.word_count - a.matched_words
            if (
                tail
                and len(words) > len(tail)
                and words[-len(tail) :] == tail
                and unheard >= len(tail)
                and after >= (c.ayah - a.ayah - 1) * 2 * FILL_MIN_MS_PER_WORD
            ):
                a.end_ms = b.end_ms
                if a.words and b.words:
                    a.words = a.words[: len(a.words) - len(b.words)] + b.words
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
                words=[[tok.start_ms, sp.start_ms]],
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
        pairs = _trim_to_exact(
            _smith_waterman(sub, corpus.tokens, *window), sub, corpus
        )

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
    near = _near_matches(a, b)

    # Score matrix with traceback.  0 = stop, 1 = diag, 2 = up(gap in b),
    # 3 = left(gap in a).
    H = [[0] * (n + 1) for _ in range(m + 1)]
    T = [[0] * (n + 1) for _ in range(m + 1)]
    best_val = 0
    best_i = best_j = 0

    for i in range(1, m + 1):
        ai = a[i - 1]
        close = near.get(ai, ())
        Hi, Hprev = H[i], H[i - 1]
        Ti = T[i]
        for j in range(1, n + 1):
            bj = b[j - 1]
            sub = MATCH if ai == bj else NEAR_MATCH if bj in close else MISMATCH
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


def _trim_to_exact(pairs, seg: list[_Tok], corpus: Corpus):
    """Cut an alignment back to start and end on exactly matching words.

    Near matches let a region creep into its neighbour ("ولا الضالين" at
    the end of Al-Fatiha nearly matches "وثلة من الآخرين"); trimmed words go
    back to the head/tail recursion and find their real ayah.
    """

    def exact(p) -> bool:
        t, c = p
        return t is not None and c is not None and seg[t].norm == corpus.tokens[c].norm

    lo = next((k for k, p in enumerate(pairs) if exact(p)), len(pairs))
    hi = next((k for k in range(len(pairs) - 1, -1, -1) if exact(pairs[k])), -1)
    return pairs[lo : hi + 1]


def _near_matches(a: list[str], b: list[str]) -> dict[str, set[str]]:
    """For each transcript word, the corpus-window words it nearly matches.

    Whisper often gets a word slightly wrong on a hard recording ("يبيه" for
    "يديه", "مستقيم" for "المستقيم"); exact matching would count those as
    mismatches and lose the ayah.  Computed once per unique word pair.
    """
    try:
        from rapidfuzz.distance import Levenshtein
        from rapidfuzz.process import cdist
    except ImportError:  # optional: fall back to exact matching
        return {}
    ua = sorted({w for w in a if len(w) >= NEAR_MIN_LEN})
    ub = sorted({w for w in b if len(w) >= NEAR_MIN_LEN})
    if not ua or not ub:
        return {}
    sim = cdist(
        ua,
        ub,
        scorer=Levenshtein.normalized_similarity,
        score_cutoff=NEAR_MIN_SIMILARITY,
    )
    out: dict[str, set[str]] = {}
    for i, j in zip(*sim.nonzero(), strict=True):
        if ua[i] != ub[j]:
            out.setdefault(ua[i], set()).add(ub[j])
    return out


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
                    "exact": 0,
                    "starts": [],
                    "ends": [],
                    "wt": {},
                }
            )
            cur_key = key
        g = groups[-1]
        if t_idx is not None:
            # Only words that were heard count; corpus words the alignment
            # skipped over (not transcribed) lower the confidence.
            g["matched"].add(tok.word_index)
            g["exact"] += seg[t_idx].norm == tok.norm
            s0, e0 = seg[t_idx].start_ms, seg[t_idx].end_ms
            if tok.word_index in g["wt"]:
                p = g["wt"][tok.word_index]
                s0, e0 = min(p[0], s0), max(p[1], e0)
            g["wt"][tok.word_index] = (s0, e0)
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
        if conf < MIN_AYAH_CONFIDENCE or not g["exact"]:
            continue  # near matches alone don't place an ayah here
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
                words=word_times(min(g["starts"]), max(g["ends"]), wc, g["wt"]),
            )
        )

    # Enforce monotonic, non-overlapping timing (defensive against jitter).
    return _no_overlap(spans)
