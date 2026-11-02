from clausefinder.abstain import fit_threshold, load_threshold, save_threshold
from clausefinder.diagnose import categorize
from clausefinder.llm import LLMClient


def test_threshold_respects_wrongful_cap_and_maximises_correct_refusals():
    ans = [5, 6, 7, 8, 9, 10, 11, 12, 13, 14]
    unans = [1, 2, 3, 4, 5.5, 6.5]
    r = fit_threshold(ans, unans, max_wrongful=0.10)
    assert r["wrongful"] <= 0.10
    assert r["correct"] == 5 / 6 or r["correct"] == 4 / 6  # 6.5 is above the 10% cap boundary
    assert r["threshold"] is not None
    r0 = fit_threshold(ans, unans, max_wrongful=0.0)
    assert r0["wrongful"] == 0.0 and r0["correct"] == 4 / 6


def test_threshold_handles_missing_unanswerable():
    assert fit_threshold([1, 2], [], 0.1)["threshold"] is None


def test_threshold_roundtrip(tmp_path):
    save_threshold(tmp_path, "abc", {"threshold": 1.5})
    assert load_threshold(tmp_path, "abc")["threshold"] == 1.5 and load_threshold(tmp_path, "zzz") is None


def _rec(doc, span, rec, prec):
    return {"per_k": {"5": {"doc_hit": doc, "span_hit": span, "recall": rec, "precision": prec}}}


def test_failure_categories():
    assert categorize(_rec(0, 0, 0, 0), "5") == "wrong_document"
    assert categorize(_rec(1, 0, 0, 0), "5") == "right_doc_wrong_section"
    assert categorize(_rec(1, 1, 0.2, 0.1), "5") == "partial_span"
    assert categorize(_rec(1, 1, 0.9, 0.05), "5") == "covered_low_precision"
    assert categorize(_rec(1, 1, 0.9, 0.5), "5") == "success"


def test_llm_cache_avoids_second_call(tmp_path):
    calls = []
    c = LLMClient("fake", "m", str(tmp_path / "c.jsonl"), fake=lambda p, s: calls.append(p) or "answer")
    assert c.complete("hello") == "answer" and c.complete("hello") == "answer"
    assert len(calls) == 1
    c2 = LLMClient("fake", "m", str(tmp_path / "c.jsonl"), fake=lambda p, s: 1 / 0)  # would crash if called: reads cache
    assert c2.complete("hello") == "answer"
