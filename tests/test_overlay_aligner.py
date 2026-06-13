"""Tests for the corpus-alignment accuracy core.

Synthesizes a Whisper-style word stream from known Quran text (with
injected ASR noise and interspersed dhikr) and asserts the aligner
recovers the right ayahs and drops the non-recitation.
"""

import pytest

pytest.importorskip("pyquran")

from qvp.overlay.aligner import align_stream
from qvp.overlay.corpus import load_corpus
from qvp.overlay.dhikr import classify_dhikr, is_dhikr


def _stream_from_text(text, start_s=0.0, word_dur=0.4, gap=0.05):
    """Turn a space-separated string into a Whisper-style word stream."""
    words = []
    t = start_s
    for tok in text.split():
        words.append({"text": tok, "start": t, "end": t + word_dur, "probability": 0.9})
        t += word_dur + gap
    return words, t


def _verse(corpus, surah, ayah):
    return corpus.verse_text[(surah, ayah)]


def test_corpus_builds():
    corpus = load_corpus()
    # 6,236 verses, ~77k words.
    assert 70_000 < len(corpus) < 85_000
    assert corpus.verse_text[(1, 1)]  # Al-Fatiha 1:1 present
    assert corpus.tokens[0].surah == 1 and corpus.tokens[0].ayah == 1


def test_aligns_alfatiha():
    corpus = load_corpus()
    stream, _ = _build_multi(corpus, [(1, a) for a in range(1, 8)])
    spans = align_stream(stream, corpus)
    refs = [s.ref for s in spans]
    assert refs == [f"1:{a}" for a in range(1, 8)]
    assert all(s.confidence >= 0.6 for s in spans)


def test_aligns_baqarah_passage():
    corpus = load_corpus()
    stream, _ = _build_multi(corpus, [(2, a) for a in range(1, 6)])
    spans = align_stream(stream, corpus)
    assert [s.ref for s in spans] == [f"2:{a}" for a in range(1, 6)]


def test_drops_dhikr_segment():
    """A takbeer segment between recitations must not produce ayah spans."""
    corpus = load_corpus()
    stream = []
    t = 0.0
    # Rakat 1: Fatiha
    s1, t = _build_multi(corpus, [(1, a) for a in range(1, 8)], start=t)
    stream += s1
    # Big gap, then takbeer (dhikr) — should be dropped.
    t += 12.0
    s2, t = _stream_from_text("الله أكبر الله أكبر", start_s=t)
    stream += s2
    # Big gap, then Ikhlas (112:1-4).
    t += 12.0
    s3, t = _build_multi(corpus, [(112, a) for a in range(1, 5)], start=t)
    stream += s3

    spans = align_stream(stream, corpus)
    refs = [s.ref for s in spans]
    assert "1:1" in refs and "112:1" in refs
    # No ayah span should cover the takbeer time window.
    assert all(not s.text.strip().startswith("الله أكبر") for s in spans)
    # Takbeer recognized by lexicon.
    assert classify_dhikr("الله أكبر") == "takbeer"


def test_fatiha_then_surah_same_breath():
    """A real rakat: Al-Fatiha then another surah with only a breath between.

    Fatiha (surah 1) and Ikhlas (surah 112) are far apart in the corpus, so
    the aligner must locate *both* regions inside one time-segment.
    """
    corpus = load_corpus()
    refs = [(1, a) for a in range(1, 8)] + [(112, a) for a in range(1, 5)]
    stream, _ = _build_multi(corpus, refs)  # no large gaps anywhere
    spans = align_stream(stream, corpus)
    refs_found = [s.ref for s in spans]
    assert refs_found[:7] == [f"1:{a}" for a in range(1, 8)]
    assert [r for r in refs_found if r.startswith("112:")] == [
        f"112:{a}" for a in range(1, 5)
    ]


def test_tolerates_asr_noise():
    """Dropping/altering a few words should still recover the ayahs."""
    corpus = load_corpus()
    text_words = []
    for a in range(1, 6):
        text_words += _verse(corpus, 2, a).split()
    # Drop every 7th word to simulate ASR omissions (keep index 0 so the
    # single-word ayah 2:1 "الم" still has its only token).
    noisy = [w for i, w in enumerate(text_words) if i % 7 != 3]
    stream, _ = _stream_from_text(" ".join(noisy))
    spans = align_stream(stream, corpus)
    refs = set(s.ref for s in spans)
    # Core ayahs still found despite noise.
    assert {"2:1", "2:2", "2:3"} <= refs


def test_empty_and_pure_dhikr():
    corpus = load_corpus()
    assert align_stream([], corpus) == []
    pure, _ = _stream_from_text("سبحان ربي الأعلى سبحان ربي الأعلى")
    assert align_stream(pure, corpus) == []
    assert is_dhikr("سبحان ربي الأعلى")


def _build_multi(corpus, refs, start=0.0):
    """Concatenate several verses into one continuous (no big gaps) stream."""
    stream = []
    t = start
    for surah, ayah in refs:
        s, t = _stream_from_text(_verse(corpus, surah, ayah), start_s=t)
        stream += s
    return stream, t


def _assert_positive_durations(spans):
    """Invariant: no span may ever have start_ms >= end_ms."""
    for s in spans:
        assert s.start_ms < s.end_ms, f"{s.ref}: {s.start_ms} >= {s.end_ms}"


# ---- Confidence honesty -------------------------------------------------


def test_confidence_reflects_deleted_words():
    """Deleting 30% of an ayah's words must show up in its confidence.

    Before the fix, corpus words the reciter never said (traceback gaps)
    still counted as matched, so a 70%-recited ayah scored ~1.0.
    """
    corpus = load_corpus()
    spans_by_ref = {}
    # Fatiha 1:1-7, with every 3rd word of 1:7 (the longest ayah) removed.
    stream = []
    t = 0.0
    for ayah in range(1, 7):
        s, t = _stream_from_text(_verse(corpus, 1, ayah), start_s=t)
        stream += s
    full_words = _verse(corpus, 1, 7).split()
    kept = [w for i, w in enumerate(full_words) if i % 3 != 1]
    assert len(kept) < len(full_words)  # sanity: we really deleted some
    s, t = _stream_from_text(" ".join(kept), start_s=t)
    stream += s

    spans = align_stream(stream, corpus)
    _assert_positive_durations(spans)
    spans_by_ref = {s.ref: s for s in spans}

    # Fully recited ayahs still score ~1.0.
    assert spans_by_ref["1:1"].confidence >= 0.95
    assert spans_by_ref["1:2"].confidence >= 0.95
    # The 30%-deleted ayah must reflect the deletions, not report ~1.0.
    assert "1:7" in spans_by_ref
    assert spans_by_ref["1:7"].confidence < 0.8
    assert spans_by_ref["1:7"].matched_words < spans_by_ref["1:7"].word_count


def test_substituted_words_do_not_count_as_matches():
    """Wrong words aligned as substitutions must not inflate confidence.

    Before the fix, mismatched diagonal pairs counted as matched corpus
    words, so an ayah half-full of wrong words could still score ~1.0.
    """
    corpus = load_corpus()
    # Baqarah 2:2 with several words replaced by unrelated Arabic tokens.
    words = _verse(corpus, 2, 2).split()
    replacements = ["شجرة", "قمر", "جبل"]  # tree / moon / mountain
    n_sub = min(len(replacements), max(1, len(words) // 3))
    corrupted = list(words)
    for k in range(n_sub):
        corrupted[1 + 2 * k] = replacements[k]

    stream = []
    t = 0.0
    s, t = _stream_from_text(_verse(corpus, 2, 1), start_s=t)
    stream += s
    s, t = _stream_from_text(" ".join(corrupted), start_s=t)
    stream += s
    s, t = _stream_from_text(_verse(corpus, 2, 3), start_s=t)
    stream += s

    spans = align_stream(stream, corpus)
    _assert_positive_durations(spans)
    spans_by_ref = {s.ref: s for s in spans}
    assert "2:2" in spans_by_ref
    span = spans_by_ref["2:2"]
    # Each substituted word is one canonical word not matched.
    assert span.confidence <= (span.word_count - n_sub) / span.word_count + 1e-9
    assert span.confidence < 0.95
    # Untouched neighbours still score ~1.0.
    assert spans_by_ref["2:3"].confidence >= 0.95


# ---- Span timing invariants ---------------------------------------------


def test_no_negative_duration_spans_with_nested_timings():
    """A span time-nested inside another must be clamped/dropped, never
    emitted with start_ms >= end_ms."""
    corpus = load_corpus()
    # Ayat al-Kursi (2:255) recited over 0..~35s ...
    stream, _ = _stream_from_text(_verse(corpus, 2, 255), start_s=0.0)
    # ... then Ikhlas words whose (crafted) timings sit *inside* that window.
    ikhlas = " ".join(_verse(corpus, 112, a) for a in range(1, 5))
    nested, _ = _stream_from_text(ikhlas, start_s=1.0, word_dur=0.05, gap=0.01)
    spans = align_stream(stream + nested, corpus)

    _assert_positive_durations(spans)
    refs = [s.ref for s in spans]
    assert "2:255" in refs  # the host span survives


def test_no_negative_duration_spans_in_standard_scenarios():
    """The positive-duration invariant holds across ordinary streams too."""
    corpus = load_corpus()
    refs = [(1, a) for a in range(1, 8)] + [(112, a) for a in range(1, 5)]
    stream, _ = _build_multi(corpus, refs)
    _assert_positive_durations(align_stream(stream, corpus))
