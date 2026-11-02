"""Failure diagnosis for answerable queries.

Categories (evaluated at the primary k):
  wrong_document          no retrieved passage comes from the right contract
  right_doc_wrong_section right contract retrieved, but no overlap with the answer span
  partial_span            overlaps the answer but covers < 50% of it
  covered_low_precision   covers >= 50% of the answer but < 20% of retrieved characters are answer
  success                 covers >= 50% of the answer with reasonable precision
Wrongful abstention is tracked separately because it is a different knob (the threshold).
"""
from __future__ import annotations

from collections import Counter

import numpy as np

CATEGORIES = ["success", "covered_low_precision", "partial_span", "right_doc_wrong_section", "wrong_document"]


def categorize(rec: dict, k: str) -> str:
    pk = rec["per_k"][k]
    if pk["doc_hit"] == 0:
        return "wrong_document"
    if pk["span_hit"] == 0:
        return "right_doc_wrong_section"
    if pk["recall"] < 0.5:
        return "partial_span"
    if pk["precision"] < 0.2:
        return "covered_low_precision"
    return "success"


def diagnose(records: list[dict], primary_k: int, median_chunk_len: float | None = None) -> dict:
    ans = [r for r in records if r["answerable"]]
    n = max(1, len(ans))
    cnt = Counter(r["category"] for r in ans)
    gold_len = [sum(g[2] - g[1] for g in r["gold"]) for r in ans]
    d = {
        "n": len(ans),
        "shares": {c: cnt.get(c, 0) / n for c in CATEGORIES},
        "counts": {c: cnt.get(c, 0) for c in CATEGORIES},
        "median_gold_len": float(np.median(gold_len)) if gold_len else None,
        "median_chunk_len": median_chunk_len,
        "wrongful_abstentions": sum(1 for r in ans if r["abstained"]),
        "primary_k": primary_k,
    }
    d["dominant_failure"] = max((c for c in CATEGORIES if c != "success"), key=lambda c: cnt.get(c, 0))
    return d


def failure_examples(records: list[dict], per_category: int = 4) -> dict[str, list[dict]]:
    """Worst examples per failure category (lowest confidence-weighted recall first), for the error analysis."""
    out: dict[str, list[dict]] = {}
    for c in CATEGORIES[1:]:
        rs = [r for r in records if r["answerable"] and r["category"] == c]
        rs.sort(key=lambda r: (r["per_k"][str(max(int(k) for k in r["per_k"]))]["recall"], -r["confidence"]))
        out[c] = rs[:per_category]
    return out
