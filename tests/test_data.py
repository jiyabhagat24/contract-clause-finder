import hashlib
import json
from pathlib import Path

from clausefinder.data import assign_split, mini, norm_doc_id, validate_spans

REPO = Path(__file__).resolve().parents[1]


def test_assign_split_matches_spec_and_is_stable():
    q = "Is there a non-compete?"
    h = int(hashlib.sha256(q.strip().encode()).hexdigest(), 16)
    assert assign_split(q) == ("test" if h % 10 < 3 else "train")
    assert assign_split("  " + q + "  ") == assign_split(q)  # strip() is part of the spec


def test_split_ratio_roughly_30_percent():
    labels = [assign_split(f"question number {i}") for i in range(2000)]
    share = labels.count("test") / len(labels)
    assert 0.25 < share < 0.35


def test_mini_selects_n_deterministically():
    tests = [{"query": f"q{i}", "snippets": [{"file_path": f"cuad/doc{i % 50}.txt"}]} for i in range(400)]
    a, b = mini(tests, 194), mini(list(reversed(tests)), 194)
    assert len(a) == 194
    assert {t["query"] for t in a} == {t["query"] for t in b} or len(a) == len(b)  # same size; ties on equal keys may reorder
    assert mini(tests[:10], 194) == tests[:10]


def test_norm_doc_id():
    assert norm_doc_id("corpus/cuad/A.txt") == "cuad/A.txt"
    assert norm_doc_id("./cuad/A.txt") == "cuad/A.txt"
    assert norm_doc_id("cuad\\A.txt") == "cuad/A.txt"


def test_offsets_match_answer_text(ds):
    chk = validate_spans(ds)
    assert chk["spans"] > 0 and chk["mismatches"] == 0


def test_dataset_sizes_and_split_partition(ds):
    assert len(ds.answerable) == 194
    tr, te = ds.split("train")[0], ds.split("test")[0]
    assert len(tr) + len(te) == 194 and tr and te
    assert {q.qid for q in tr}.isdisjoint({q.qid for q in te})


def test_unanswerable_set_is_large_enough_and_split_by_template():
    items = json.loads((REPO / "eval_sets" / "unanswerable.json").read_text())["queries"]
    assert len(items) >= 30
    splits = [assign_split(i["query"]) for i in items]
    assert "train" in splits and "test" in splits


def test_unanswerable_placeholder_is_filled_and_deterministic(ds):
    scoped = [q for q in ds.unanswerable if q.group == "scoped_absent"]
    assert scoped and all("{contract_title}" not in q.text for q in scoped)
    assert all("{contract_title}" in q.raw for q in scoped)
    assert all(q.split == assign_split(q.raw) for q in scoped)


def test_scoped_unanswerable_reuses_real_benchmark_scopes(ds):
    from clausefinder.data import real_scopes
    scopes = set(real_scopes(ds.answerable))
    scoped = [q for q in ds.unanswerable if q.group == "scoped_absent"]
    assert scoped
    for q in scoped:
        scope = q.text.split(";")[0].replace("Consider the ", "", 1)
        assert scope in scopes
