"""Rakat numbering and du'a-quotation flagging on real-world span shapes."""

from qvp.overlay.montage import (
    assign_rakats,
    flag_quotations,
    merge_spans_into_runs,
)
from qvp.overlay.spans import AyahSpan


def _span(surah, ayah, t):
    return AyahSpan(surah, ayah, t, t + 900, confidence=1.0, word_count=4)


def _seq(refs, t0=0, step=1000):
    return [_span(s, a, t0 + i * step) for i, (s, a) in enumerate(refs)]


FATIHA_NO_BASMALA = [(1, a) for a in range(2, 8)]


def _rakat_numbers(spans):
    runs = merge_spans_into_runs(spans, max_gap_ms=400)
    assign_rakats(runs)
    return [r.rakat for r in runs]


def test_rakat_starts_without_basmala():
    # Imam recites the Basmala silently: Fatiha is heard from 1:2.
    spans = _seq(FATIHA_NO_BASMALA + [(2, 1), (2, 2)], 0)
    spans += _seq(FATIHA_NO_BASMALA + [(2, 3), (2, 4)], 60_000)
    assert _rakat_numbers(spans)[-1] == 2


def test_fatiha_split_by_pauses_counts_once():
    spans = _seq([(1, 2), (1, 3)], 0) + _seq([(1, 4), (1, 5)], 10_000)
    spans += _seq([(1, 6), (1, 7), (112, 1)], 20_000)
    assert set(_rakat_numbers(spans)) == {1}


def test_fatiha_only_rakats_are_separate():
    # Last rakats of a fard prayer: Al-Fatiha alone, twice.
    spans = _seq(FATIHA_NO_BASMALA, 0) + _seq(FATIHA_NO_BASMALA, 60_000)
    assert _rakat_numbers(spans) == [1, 2]


def test_dua_quotations_flagged():
    # Rakat: Fatiha + Al-Fil, then qunut quoting 40:19 and 2:127-128.
    spans = _seq(FATIHA_NO_BASMALA + [(105, a) for a in range(1, 6)], 0)
    spans += _seq([(40, 19)], 100_000)
    spans += _seq([(2, 127), (2, 128)], 200_000)
    flagged = flag_quotations(spans)
    assert sorted(s.ref for s in flagged) == ["2:127", "2:128", "40:19"]
    assert not any(s.drop for s in spans if s.surah in (1, 105))


def test_one_word_collision_before_passage_flagged():
    # "ألم" of 105:1 also matches the one-word ayah 2:1 ("الم").
    spans = _seq(FATIHA_NO_BASMALA + [(2, 1)] + [(105, a) for a in range(1, 6)])
    assert [s.ref for s in flag_quotations(spans)] == ["2:1"]


def test_continuing_recitation_not_flagged():
    # Next rakat continues the same surah; a skipped ayah is still recitation.
    spans = _seq(FATIHA_NO_BASMALA + [(2, a) for a in range(1, 10)], 0)
    spans += _seq(FATIHA_NO_BASMALA + [(2, 10), (2, 12), (2, 13)], 100_000)
    spans += _seq([(3, 1), (3, 2), (3, 3)], 200_000)  # moved on, long enough
    assert flag_quotations(spans) == []


def test_late_closing_dua_flagged_even_when_long():
    # Witr: Fatiha + Al-Ikhlas, then minutes of du'a ending with 37:180-182.
    spans = _seq(FATIHA_NO_BASMALA + [(112, a) for a in range(1, 5)], 0)
    spans += _seq([(2, 201)], 200_000)
    spans += _seq([(37, 180), (37, 181), (37, 182)], 300_000)
    assert sorted(s.ref for s in flag_quotations(spans)) == [
        "2:201",
        "37:180",
        "37:181",
        "37:182",
    ]


def test_long_passage_going_back_soon_after_is_kept():
    # Ikhlas, then straight on to a few ayahs from earlier in the mushaf.
    spans = _seq(FATIHA_NO_BASMALA + [(112, a) for a in range(1, 5)], 0)
    spans += _seq([(37, 180), (37, 181), (37, 182)], 20_000)
    assert flag_quotations(spans) == []
