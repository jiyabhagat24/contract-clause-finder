"""Sanity-grep the frozen unanswerable set against the indexed corpus.

For each unanswerable query, count occurrences of its `absent_terms` in the contracts the system
indexes. A query with hits MAY actually be answerable. Review those BEFORE you commit the set for
good (the brief wants it frozen before the improvement loop starts). The terms are used only here;
the retrieval system never sees them.

    python scripts/check_unanswerable.py [--root data]
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from clausefinder.config import DEFAULTS, deep_merge  # noqa: E402
from clausefinder.data import load_dataset  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--root", default="data")
a = ap.parse_args()
cfg = deep_merge(DEFAULTS, {"data": {"root": a.root}})
ds = load_dataset(cfg, validate=False)
items = json.loads(Path(cfg["data"]["unanswerable"]).read_text(encoding="utf-8"))["queries"]
low = {d: t.lower() for d, t in ds.docs.items()}
flagged = 0
for it in items:
    hits = {term: sum(t.count(term) for t in low.values()) for term in it["absent_terms"]}
    bad = {t: n for t, n in hits.items() if n}
    flagged += bool(bad)
    status = "REVIEW" if bad else "ok    "
    print(f"{status} {it['id']} [{it['group']}] {bad if bad else ''}")
print(f"\n{len(items)} queries, {flagged} flagged for review (a flagged query is not automatically wrong: "
      "check whether the matching text really answers the question; if it does, replace the query, commit, and only then run the loop).")
