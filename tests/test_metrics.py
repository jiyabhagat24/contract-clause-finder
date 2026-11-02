import pytest

from clausefinder.metrics import char_precision_recall, first_overlap_rank, merge


def test_merge_intervals():
    assert merge([(5, 10), (0, 3), (2, 6)]) == [(0, 10)]
    assert merge([(0, 2), (3, 5)]) == [(0, 2), (3, 5)]


def test_precision_recall_hand_computed_with_overlapping_retrieval():
    # retrieved union = [0,15) -> 15 chars; gold [8,12) -> 4 chars; intersection = 4
    p, r = char_precision_recall([("d", 0, 10), ("d", 5, 15)], [("d", 8, 12)])
    assert p == pytest.approx(4 / 15) and r == pytest.approx(1.0)


def test_partial_cover_and_other_document():
    p, r = char_precision_recall([("d", 0, 10), ("other", 0, 100)], [("d", 5, 25)])
    assert p == pytest.approx(5 / 110) and r == pytest.approx(5 / 20)


def test_empty_retrieval_scores_zero_not_error():
    assert char_precision_recall([], [("d", 0, 10)]) == (0.0, 0.0)


def test_multiple_gold_spans_same_doc():
    p, r = char_precision_recall([("d", 0, 20)], [("d", 0, 5), ("d", 10, 15)])
    assert r == pytest.approx(1.0) and p == pytest.approx(10 / 20)


def test_first_overlap_rank():
    hits = [("d", 0, 5), ("d", 50, 60), ("e", 0, 100)]
    assert first_overlap_rank(hits, [("d", 55, 58)]) == 2
    assert first_overlap_rank(hits, [("d", 5, 9)]) is None  # touching, not overlapping
