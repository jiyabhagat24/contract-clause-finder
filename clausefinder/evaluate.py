"""Evaluation: char-level precision/recall@k, doc/span hit rates, MRR, and abstention in both directions.

Retrieval metrics are computed on answerable queries from the raw ranked list (what the retriever
would return); abstention is measured separately, and ``e2e_recall@k`` counts a wrongly refused
query as zero so the two effects can be seen together.

Threshold discipline: the abstention threshold is fitted on the train split only and stored under
artifacts/<config-hash>/. Evaluating ``test`` loads it and never fits anything.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from .abstain import fit_threshold, load_threshold, save_threshold
from .config import config_hash, load_config
from .data import Dataset, Query, load_dataset
from .diagnose import categorize
from .metrics import char_precision_recall, f1, first_overlap_rank
from .pipeline import Pipeline


def _mean(xs):
    xs = list(xs)
    return float(np.mean(xs)) if xs else None


def score_queries(pipe: Pipeline, queries: list[Query], kmax: int):
    return [(q, pipe.rank(q.text, kmax)) for q in queries]


def build_records(scored, ks, threshold, pipe: Pipeline) -> list[dict]:
    recs = []
    for q, out in scored:
        abstained, reason = pipe.decide(out, threshold)
        rec = {"qid": q.qid, "query": q.text, "answerable": q.answerable, "group": q.group, "split": q.split,
               "confidence": out.confidence, "features": out.features, "abstained": abstained, "reason": reason,
               "top_hits": [[h.doc_id, h.start, h.end, round(h.score, 4)] for h in out.hits[:3]]}
        if q.answerable:
            gold = [(s.doc_id, s.start, s.end) for s in q.spans]
            hits = [(h.doc_id, h.start, h.end) for h in out.hits]
            rec["gold"] = [list(g) for g in gold]
            rec["per_k"] = {}
            for k in ks:
                top = hits[:k]
                p, r = char_precision_recall(top, gold)
                gdocs = {g[0] for g in gold}
                rec["per_k"][str(k)] = {
                    "precision": p, "recall": r, "f1": f1(p, r),
                    "doc_hit": float(any(h[0] in gdocs for h in top)),
                    "span_hit": float(first_overlap_rank(top, gold) is not None),
                }
            rr = first_overlap_rank(hits, gold)
            rec["rr"] = 1.0 / rr if rr else 0.0
            rec["category"] = categorize(rec, str(pipe.cfg["eval"]["primary_k"]))
        recs.append(rec)
    return recs


def summarize(recs: list[dict], ks) -> dict:
    ans = [r for r in recs if r["answerable"]]
    un = [r for r in recs if not r["answerable"]]
    out = {"n_answerable": len(ans), "n_unanswerable": len(un)}
    for k in ks:
        for m in ("precision", "recall", "f1", "doc_hit", "span_hit"):
            out[f"{m}@{k}"] = _mean(r["per_k"][str(k)][m] for r in ans)
        out[f"e2e_recall@{k}"] = _mean(0.0 if r["abstained"] else r["per_k"][str(k)]["recall"] for r in ans)
    out["mrr"] = _mean(r["rr"] for r in ans)
    out["wrongful_abstention_rate"] = _mean(float(r["abstained"]) for r in ans)
    out["correct_abstention_rate"] = _mean(float(r["abstained"]) for r in un)
    groups = sorted({r["group"] for r in un})
    out["correct_abstention_by_group"] = {
        g: {"rate": _mean(float(r["abstained"]) for r in un if r["group"] == g), "n": sum(1 for r in un if r["group"] == g)}
        for g in groups}
    return out


def evaluate_split(pipe: Pipeline, ds: Dataset, split: str, art_root="artifacts", fit_on_train=True) -> dict:
    """Evaluate one split. ``train`` fits+stores the abstention threshold; ``test`` only loads it."""
    cfg = pipe.cfg
    ks = cfg["eval"]["ks"]
    ans, un = ds.split(split)
    scored = score_queries(pipe, ans + un, max(ks))
    h = config_hash(cfg)
    if split == "train":
        info = fit_threshold([o.confidence for q, o in scored if q.answerable],
                             [o.confidence for q, o in scored if not q.answerable], cfg["abstain"]["max_wrongful"])
        if fit_on_train:
            save_threshold(art_root, h, info)
    else:
        info = load_threshold(art_root, h)
        if info is None:
            raise RuntimeError(f"No threshold fitted on train for config {cfg['name']} ({h}). Evaluate train first.")
    pipe.threshold = info["threshold"]
    recs = build_records(scored, ks, info["threshold"], pipe)
    return {"config": cfg["name"], "config_hash": h, "split": split, "threshold": info, "summary": summarize(recs, ks),
            "records": recs}


def main(argv=None):
    ap = argparse.ArgumentParser(description="Evaluate a configuration on the train or test split")
    ap.add_argument("--config", required=True)
    ap.add_argument("--split", choices=["train", "test"], default="train")
    ap.add_argument("--out", default="results")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    ds = load_dataset(cfg)
    chk = ds.meta.get("span_check", {})
    print(f"[data] {len(ds.docs)} contracts, {len(ds.answerable)} benchmark queries, {len(ds.unanswerable)} unanswerable; "
          f"span check: {chk.get('mismatches')} mismatches / {chk.get('spans')} spans")
    from .llm import client_from_cfg
    pipe = Pipeline(cfg, ds.docs, client_from_cfg(cfg))
    t0 = time.time()
    res = evaluate_split(pipe, ds, args.split)
    s = res["summary"]
    Path(args.out).mkdir(exist_ok=True)
    (Path(args.out) / f"{cfg['name']}_{args.split}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    if args.split == "test":
        with open(Path(args.out) / "test_runs.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "config": cfg["name"], "hash": res["config_hash"],
                                "n_answerable": s["n_answerable"], "n_unanswerable": s["n_unanswerable"]}) + "\n")
    print(f"\n{cfg['name']} on {args.split} ({s['n_answerable']} answerable / {s['n_unanswerable']} unanswerable), {time.time()-t0:.1f}s")
    print(f"{'k':>3} {'precision':>10} {'recall':>8} {'F1':>7} {'doc_hit':>8} {'span_hit':>9}")
    for k in cfg["eval"]["ks"]:
        print(f"{k:>3} {s[f'precision@{k}']:>10.4f} {s[f'recall@{k}']:>8.4f} {s[f'f1@{k}']:>7.4f} {s[f'doc_hit@{k}']:>8.3f} {s[f'span_hit@{k}']:>9.3f}")
    print(f"MRR {s['mrr']:.4f} | threshold {res['threshold']['threshold']} | wrongful abstention {s['wrongful_abstention_rate']:.3f} "
          f"| correct abstention {s['correct_abstention_rate']}")


if __name__ == "__main__":
    main()
