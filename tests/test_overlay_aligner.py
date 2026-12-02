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
    # rebuild with continuous timing in one pass
    stream = []
    t = start
    for surah, ayah in refs:
        s, t = _stream_from_text(_verse(corpus, surah, ayah), start_s=t)
        stream += s
    return stream, t


def test_recovers_misheard_disjoined_letters():
    """Whisper hears "المر" for 2:1 "الم"; the opening ayah is still placed."""
    corpus = load_corpus()
    text = " ".join(_verse(corpus, 2, a) for a in (2, 3, 4))
    stream, _ = _stream_from_text("المر", start_s=0.0, word_dur=1.4)
    stream += _stream_from_text(text, start_s=1.5)[0]
    refs = [(s.surah, s.ayah) for s in align_stream(stream, corpus)]
    assert refs[:2] == [(2, 1), (2, 2)]


def test_no_disjoined_recovery_without_letters():
    """An ordinary word before 2:2 is not turned into 2:1."""
    corpus = load_corpus()
    text = " ".join(_verse(corpus, 2, a) for a in (2, 3, 4))
    stream, _ = _stream_from_text("قال", start_s=0.0)
    stream += _stream_from_text(text, start_s=0.5)[0]
    refs = [(s.surah, s.ayah) for s in align_stream(stream, corpus)]
    assert (2, 1) not in refs


def test_overlap_cleanup_never_inverts_a_span():
    from qvp.overlay.aligner import _no_overlap
    from qvp.overlay.spans import AyahSpan

    a = AyahSpan(1, 5, 393_150, 409_850)  # stretched by a broken word end
    b = AyahSpan(1, 6, 399_590, 404_250)
    c = AyahSpan(1, 7, 404_250, 418_390)
    out = _no_overlap([c, a, b])
    assert [s.ref for s in out] == ["1:5", "1:6", "1:7"]
    assert all(s.end_ms > s.start_ms for s in out)
    assert out[0].end_ms == 399_590
    # ordinary jitter: the later span starts where the earlier one ends
    x, y = AyahSpan(2, 1, 0, 1_200), AyahSpan(2, 2, 1_000, 3_000)
    _no_overlap([x, y])
    assert (x.end_ms, y.start_ms) == (1_200, 1_200)


def test_word_end_running_past_the_next_word_is_cut():
    from qvp.overlay.aligner import _tame_long_ends
    from qvp.overlay.spans import Word

    ws = [
        Word("a", 396.35, 409.85),
        Word("b", 399.59, 400.63),
        Word("c", 400.63, 404.25),
    ]
    out = _tame_long_ends(ws)
    assert out[0].end == 399.59 and ws[0].end == 409.85  # input untouched
    ok = [Word("a", 1.0, 2.0), Word("b", 1.9, 3.0)]  # small overlap is left alone
    assert _tame_long_ends(ok)[0].end == 2.0
