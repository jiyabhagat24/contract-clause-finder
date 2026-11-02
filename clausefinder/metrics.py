"""Character-level precision / recall (LegalBench-RAG style).

For one query: take the characters covered by the top-k retrieved passages (union per document)
and the characters of the ground-truth spans.
    precision = |retrieved ∩ truth| / |retrieved|        recall = |retrieved ∩ truth| / |truth|
Per-query values are averaged over queries.
"""
from __future__ import annotations

from collections import defaultdict


def merge(iv):
    out = []
    for s, e in sorted(iv):
        if out and s <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], e))
        else:
            out.append((s, e))
    return out


def total(iv) -> int:
    return sum(e - s for s, e in iv)


def intersect_len(a, b) -> int:
    i = j = n = 0
    while i < len(a) and j < len(b):
        lo, hi = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
        if hi > lo:
            n += hi - lo
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return n


def char_precision_recall(retrieved, gold) -> tuple[float, float]:
    """retrieved, gold: iterables of (doc_id, start, end)."""
    r, g = defaultdict(list), defaultdict(list)
    for d, s, e in retrieved:
        r[d].append((s, e))
    for d, s, e in gold:
        g[d].append((s, e))
    r = {d: merge(v) for d, v in r.items()}
    g = {d: merge(v) for d, v in g.items()}
    r_tot = sum(total(v) for v in r.values())
    g_tot = sum(total(v) for v in g.values())
    inter = sum(intersect_len(r[d], g[d]) for d in r if d in g)
    return (inter / r_tot if r_tot else 0.0), (inter / g_tot if g_tot else 0.0)


def f1(p: float, r: float) -> float:
    return 2 * p * r / (p + r) if (p + r) else 0.0


def first_overlap_rank(hits, gold) -> int | None:
    """1-based rank of the first retrieved passage that overlaps any gold span."""
    for i, (d, s, e) in enumerate(hits, 1):
        for gd, gs, ge in gold:
            if d == gd and min(e, ge) > max(s, gs):
                return i
    return None
