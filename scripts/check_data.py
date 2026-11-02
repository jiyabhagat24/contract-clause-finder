"""Sanity-check the dataset BEFORE building on it: mini selection, split sizes, and that
document[start:end] equals each snippet's answer text.

    python scripts/check_data.py [--root data]
"""
import argparse
import collections
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from clausefinder.config import DEFAULTS, deep_merge  # noqa: E402
from clausefinder.data import load_dataset  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--root", default="data")
a = ap.parse_args()
cfg = deep_merge(DEFAULTS, {"data": {"root": a.root}})
ds = load_dataset(cfg)
chk = ds.meta["span_check"]
print(f"contracts indexed: {len(ds.docs)}")
print(f"mini benchmark queries: {len(ds.answerable)}  (train {len(ds.split('train')[0])}, test {len(ds.split('test')[0])})")
print(f"unanswerable queries:   {len(ds.unanswerable)}  (train {len(ds.split('train')[1])}, test {len(ds.split('test')[1])})")
print(f"span check: {chk['mismatches']} mismatches out of {chk['spans']} spans")
for e in chk["examples"]:
    print("  MISMATCH", e)
lens = [s.end - s.start for q in ds.answerable for s in q.spans]
print(f"answer span length (chars): min {min(lens)}, median {sorted(lens)[len(lens)//2]}, max {max(lens)}")
print("\nFirst 5 benchmark queries (check their wording against eval_sets/unanswerable.json):")
for q in ds.answerable[:5]:
    print("  -", q.text[:200])
print("\nMost common query openings:")
for k, v in collections.Counter(q.text.split(";")[0][:30] for q in ds.answerable).most_common(3):
    print(f"  {v:>3}  {k!r}")
sys.exit(1 if chk["mismatches"] else 0)
