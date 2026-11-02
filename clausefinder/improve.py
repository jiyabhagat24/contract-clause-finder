"""The self-improvement loop. One command:

    python -m clausefinder.improve --baseline configs/baseline.yaml

Each iteration: evaluate the current best configuration on TRAIN -> diagnose failures -> a proposer
suggests ONE change -> evaluate the candidate on train -> accept or reject by the rule in
configs/loop.yaml -> log it. Proposers: rule (failure category -> targeted change), coordinate
(untried single-parameter change from the search space), llm (optional; reads the failure summary).

The loop is structurally train-only: ``TrainEvaluator`` is built from ``Dataset.split("train")`` and
holds no reference to test queries. Ground-truth spans are used for scoring only.
"""
from __future__ import annotations

import argparse
import copy
import json
import random
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from .config import apply_patch, config_hash, get_path, load_config, save_config
from .data import Dataset, load_dataset
from .diagnose import diagnose, failure_examples
from .evaluate import evaluate_split
from .llm import LLMClient, client_from_cfg
from .pipeline import Pipeline
from .retrieval import has_dense


@dataclass
class Proposal:
    patch: dict
    rationale: str
    source: str


# ------------------------------------------------------------------------------------------
class TrainEvaluator:
    """Evaluates a configuration on the train split only."""

    def __init__(self, ds: Dataset, llm: LLMClient | None = None, art_root: str = "artifacts"):
        ans, un = ds.split("train")
        self.ds = Dataset(ds.docs, ans, un)  # no test queries are carried over
        self.llm, self.art_root = llm, art_root
        self.n_evals = 0

    def evaluate(self, cfg: dict) -> dict:
        pipe = Pipeline(cfg, self.ds.docs, self.llm)
        res = evaluate_split(pipe, self.ds, "train", self.art_root)
        res["median_chunk_len"] = float(np.median([len(c.text) for c in pipe.chunks]))
        self.n_evals += 1
        return res


# ------------------------------------------------------------------------------------------
def metric_vector(records: list[dict], metric: str) -> np.ndarray:
    name, k = metric.split("@")
    ans = sorted((r for r in records if r["answerable"]), key=lambda r: r["qid"])
    return np.array([r["per_k"][k][name] for r in ans], dtype=float)


def paired_bootstrap(diffs: np.ndarray, n: int, seed: int) -> float:
    if len(diffs) == 0:
        return 0.0
    rng = np.random.default_rng(seed)
    means = diffs[rng.integers(0, len(diffs), size=(n, len(diffs)))].mean(axis=1)
    return float((means > 0).mean())


def guardrail_ok(g: dict, cur: float | None, cand: float | None) -> tuple[bool, str]:
    if cur is None or cand is None:
        return True, ""
    kind, tol = g["kind"], g["tol"]
    if kind == "drop_rel":
        bad = cand < cur * (1 - tol)
        msg = f"{g['metric']} {cur:.4f}->{cand:.4f} (>{tol:.0%} relative drop)"
    elif kind == "drop_abs":
        bad = cand < cur - tol
        msg = f"{g['metric']} {cur:.3f}->{cand:.3f} (>{tol} absolute drop)"
    elif kind == "rise_abs":
        bad = cand > cur + tol
        msg = f"{g['metric']} {cur:.3f}->{cand:.3f} (>{tol} absolute rise)"
    else:
        raise ValueError(kind)
    return (not bad), (msg if bad else "")


def decide(cur: dict, cand: dict, loop: dict) -> dict:
    prim = loop["objective"]["primary"]
    a = loop["accept"]
    diffs = metric_vector(cand["records"], prim) - metric_vector(cur["records"], prim)
    delta = float(diffs.mean()) if len(diffs) else 0.0
    prob = paired_bootstrap(diffs, a["bootstrap"], loop.get("seed", 0))
    fails = []
    for g in loop["guardrails"]:
        ok, msg = guardrail_ok(g, cur["summary"].get(g["metric"]), cand["summary"].get(g["metric"]))
        if not ok:
            fails.append(msg)
    sec = a.get("secondary")
    if delta < a["min_delta"]:
        # Abstention settings do not change the retrieval ranking, so they could never win on the
        # primary metric. Secondary rule: primary not worse (within min_delta) and the secondary metric
        # improves by at least min_gain with every guardrail intact.
        if sec and delta >= -a["min_delta"] and not fails:
            sc, sd = cur["summary"].get(sec["metric"]), cand["summary"].get(sec["metric"])
            if sc is not None and sd is not None and sd - sc >= sec["min_gain"]:
                return {"accept": True, "reason": f"primary unchanged ({delta:+.4f}); secondary {sec['metric']} {sc:.3f}->{sd:.3f}, guardrails ok",
                        "delta": delta, "prob": prob, "guardrail_failures": []}
        return {"accept": False, "reason": f"gain {delta:+.4f} < min_delta {a['min_delta']}", "delta": delta, "prob": prob, "guardrail_failures": fails}
    if prob < a["min_prob"]:
        return {"accept": False, "reason": f"bootstrap P(gain>0)={prob:.2f} < {a['min_prob']} (gain {delta:+.4f} may be noise)", "delta": delta, "prob": prob, "guardrail_failures": fails}
    if fails:
        return {"accept": False, "reason": "guardrail violated: " + "; ".join(fails), "delta": delta, "prob": prob, "guardrail_failures": fails}
    return {"accept": True, "reason": f"gain {delta:+.4f}, P(gain>0)={prob:.2f}, guardrails ok", "delta": delta, "prob": prob, "guardrail_failures": []}


# ------------------------------------------------------------------------------------------
def load_space(path: str | Path) -> dict:
    space = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not has_dense():
        space["retriever.hybrid.components"] = [v for v in space.get("retriever.hybrid.components", []) if "dense" not in v]
    return space


def _valid(patch: dict, space: dict) -> bool:
    return all(k in space and v in space[k] for k, v in patch.items())


def _next_larger(space, key, cur):
    vals = sorted(v for v in space.get(key, []) if isinstance(v, (int, float)))
    bigger = [v for v in vals if v > cur]
    return bigger[0] if bigger else None


def _next_smaller(space, key, cur):
    vals = sorted(v for v in space.get(key, []) if isinstance(v, (int, float)))
    smaller = [v for v in vals if v < cur]
    return smaller[-1] if smaller else None


def rule_proposals(cfg: dict, diag: dict, space: dict) -> list[Proposal]:
    sh, ps = diag["shares"], []

    def add(patch, why):
        if _valid(patch, space):
            ps.append(Proposal(patch, why, "rule"))

    c = cfg
    pct = lambda x: f"{x:.0%}"
    if sh["wrong_document"] >= 0.10:
        if not c["routing"]["enabled"]:
            add({"routing.enabled": True}, f"{pct(sh['wrong_document'])} of train queries retrieve nothing from the right contract: route to the contract named in the query first")
        else:
            nxt = _next_larger(space, "routing.weight", c["routing"]["weight"])
            if nxt:
                add({"routing.weight": nxt}, f"wrong-document failures persist ({pct(sh['wrong_document'])}): weight contract routing more")
            if not c["routing"]["top_docs"]:
                add({"routing.top_docs": 3}, "restrict ranking to the 3 best-matching contracts")
        if not c["query"]["strip_scope"]:
            add({"query.strip_scope": True}, "scope text ('Consider the X Agreement...') may pollute passage matching: split it off and use it only for routing")
    vocab = sh["right_doc_wrong_section"] + sh["wrong_document"]
    if vocab >= 0.20:
        if not c["query"]["expand"]:
            add({"query.expand": True}, f"{pct(vocab)} of queries miss the answer section: add contract-domain synonyms to the question")
        if not c["text"]["stem"]:
            add({"text.stem": True}, "lexical mismatch (license/licensed/licensing): enable light stemming")
        if c["retriever"]["type"] != "hybrid":
            add({"retriever.type": "hybrid"}, "add a latent-semantic retriever fused with BM25 to bridge vocabulary gaps")
        if c["text"]["ngram"] == 1:
            add({"text.ngram": 2}, "legal phrases carry meaning ('governing law', 'terminate for convenience'): add bigrams")
        if not c["chunk"]["contextualize"]:
            add({"chunk.contextualize": True}, "give chunks their contract title and clause heading as extra index context")
    if sh["partial_span"] >= 0.10:
        gl, cl = diag.get("median_gold_len"), diag.get("median_chunk_len")
        if c["chunk"]["strategy"] != "clause":
            add({"chunk.strategy": "clause"}, f"{pct(sh['partial_span'])} of hits cover <50% of the answer: chunk on clause boundaries instead of fixed windows")
        key = "chunk.size" if c["chunk"]["strategy"] == "fixed" else "chunk.max_chars"
        if gl and cl and gl > cl:
            nxt = _next_larger(space, key, get_path(c, key))
            if nxt:
                add({key: nxt}, f"median answer span ({gl:.0f} chars) is longer than the median chunk ({cl:.0f}): larger chunks")
        if c["chunk"]["strategy"] == "fixed":
            nxt = _next_larger(space, "chunk.overlap", c["chunk"]["overlap"])
            if nxt is not None:
                add({"chunk.overlap": nxt}, "answers straddle window boundaries: add overlap")
        if not c["post"]["dedupe"]:
            add({"post.dedupe": True}, "drop near-duplicate overlapping hits so the top-k covers more distinct text")
    if sh["covered_low_precision"] >= 0.15:
        key = "chunk.size" if c["chunk"]["strategy"] == "fixed" else "chunk.max_chars"
        nxt = _next_smaller(space, key, get_path(c, key))
        if nxt:
            add({key: nxt}, f"{pct(sh['covered_low_precision'])} of hits cover the answer but are mostly other text: smaller chunks")
    low_correct = diag.get("correct_abstention_rate") is not None and diag["correct_abstention_rate"] < 0.6
    if (diag["n"] and diag["wrongful_abstentions"] / diag["n"] >= 0.08) or low_correct:
        why = ("too many answerable queries are refused" if not low_correct else
               f"only {pct(diag['correct_abstention_rate'])} of unanswerable train queries are refused")
        for f in ("norm_top", "z_top", "raw_top"):
            if f != c["abstain"]["feature"]:
                add({"abstain.feature": f}, why + ": try a confidence feature that is comparable across query lengths")
    if c["retriever"]["type"] in ("bm25", "hybrid"):
        for key in ("retriever.b", "retriever.k1"):
            for v in space.get(key, []):
                if v != c["retriever"][key.split(".")[1]]:
                    add({key: v}, f"tune BM25 {key.split('.')[1]}")
    return ps


def coordinate_proposals(cfg: dict, space: dict, rng: random.Random) -> list[Proposal]:
    out = []
    for key, vals in space.items():
        for v in vals:
            try:
                if get_path(cfg, key) == v:
                    continue
            except KeyError:
                continue
            out.append(Proposal({key: v}, f"explore {key}={v}", "coordinate"))
    rng.shuffle(out)
    return out


def llm_proposals(llm: LLMClient, cfg: dict, diag: dict, space: dict, history: list[dict]) -> list[Proposal]:
    tail = [{"patch": h["patch"], "decision": h["decision"], "reason": h["reason"]} for h in history[-8:]]
    prompt = (
        "You tune a contract-clause retrieval pipeline. Given the failure summary on TRAIN queries, propose ONE config change.\n"
        f"Failure summary: {json.dumps(diag)}\nCurrent config: {json.dumps({k: get_path(cfg, k) for k in space if _has(cfg, k)})}\n"
        f"Allowed parameters and values: {json.dumps(space)}\nRecent iterations: {json.dumps(tail)}\n"
        'Reply with JSON only: {"patch": {"<param>": <value>}, "rationale": "<one sentence>"}'
    )
    try:
        resp = llm.complete(prompt, system="You are an information-retrieval engineer.", max_tokens=300)
        d = json.loads(resp[resp.index("{"): resp.rindex("}") + 1])
        patch = d["patch"]
        if isinstance(patch, dict) and patch and _valid(patch, space):
            return [Proposal(patch, str(d.get("rationale", "")), "llm")]
    except Exception:
        pass
    return []


def _has(cfg, key):
    try:
        get_path(cfg, key)
        return True
    except KeyError:
        return False


# ------------------------------------------------------------------------------------------
def _headline(summary: dict, loop: dict) -> dict:
    keys = [loop["objective"]["primary"]] + [g["metric"] for g in loop["guardrails"]] + ["doc_hit@5", "span_hit@5", "mrr"]
    return {k: summary.get(k) for k in dict.fromkeys(keys)}


def run_loop(base_cfg: dict, ds: Dataset, loop: dict, space: dict, out_dir="experiments", llm: LLMClient | None = None,
             log=print) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    jl = out_dir / "log.jsonl"
    if jl.exists():
        jl.rename(out_dir / f"log.{time.strftime('%Y%m%d-%H%M%S')}.jsonl.bak")
    rng = random.Random(loop.get("seed", 0))
    ev = TrainEvaluator(ds, llm)
    primary_k = base_cfg["eval"]["primary_k"]

    cur_cfg = copy.deepcopy(base_cfg)
    cur = ev.evaluate(cur_cfg)
    history: list[dict] = []

    def write(entry):
        with open(jl, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")
        history.append(entry)

    write({"iter": 0, "name": cur_cfg["name"], "proposer": "-", "patch": {}, "rationale": "baseline", "decision": "baseline",
           "reason": "", "hash": config_hash(cur_cfg), "metrics": _headline(cur["summary"], loop), "delta": 0.0, "prob": None,
           "n_train_answerable": cur["summary"]["n_answerable"], "n_train_unanswerable": cur["summary"]["n_unanswerable"]})
    log(f"[iter 0] baseline  {loop['objective']['primary']}={cur['summary'][loop['objective']['primary']]:.4f}")
    tried = {config_hash(cur_cfg)}

    for it in range(1, loop["iterations"] + 1):
        diag = diagnose(cur["records"], primary_k, cur["median_chunk_len"])
        diag["correct_abstention_rate"] = cur["summary"]["correct_abstention_rate"]
        pools = {
            "rule": lambda: rule_proposals(cur_cfg, diag, space),
            "coordinate": lambda: coordinate_proposals(cur_cfg, space, rng),
            "llm": lambda: llm_proposals(llm, cur_cfg, diag, space, history) if llm and llm.enabled else [],
        }
        order = loop["proposers"][(it - 1) % len(loop["proposers"]):] + loop["proposers"][: (it - 1) % len(loop["proposers"])]
        prop = None
        for name in order:
            for cand in pools[name]():
                h = config_hash(apply_patch(cur_cfg, cand.patch))
                if h not in tried:
                    prop = cand
                    break
            if prop:
                break
        if prop is None:
            log(f"[iter {it}] no untried proposals left; stopping")
            break
        cand_cfg = apply_patch(cur_cfg, prop.patch)
        cand_cfg["name"] = f"iter{it:02d}"
        tried.add(config_hash(cand_cfg))
        cand = ev.evaluate(cand_cfg)
        d = decide(cur, cand, loop)
        write({"iter": it, "name": cand_cfg["name"], "proposer": prop.source, "patch": prop.patch, "rationale": prop.rationale,
               "decision": "accepted" if d["accept"] else "rejected", "reason": d["reason"], "hash": config_hash(cand_cfg),
               "metrics": _headline(cand["summary"], loop), "delta": d["delta"], "prob": d["prob"],
               "diagnosis_before": {"shares": diag["shares"], "wrongful_abstentions": diag["wrongful_abstentions"]},
               "n_train_answerable": cand["summary"]["n_answerable"], "n_train_unanswerable": cand["summary"]["n_unanswerable"]})
        log(f"[iter {it}] {prop.source:<10} {json.dumps(prop.patch):<45} {'ACCEPT' if d['accept'] else 'reject'}  {d['reason']}")
        if d["accept"]:
            cur_cfg, cur = cand_cfg, cand

    final_cfg = copy.deepcopy(cur_cfg)
    final_cfg["name"] = "final"
    final_cfg["notes"] = f"Selected by the improvement loop from {len(history) - 1} proposals on train only."
    final = ev.evaluate(final_cfg)
    write_markdown_log(history, loop, out_dir / "log.md")
    return {"final_cfg": final_cfg, "final": final, "baseline": history[0], "history": history, "evaluator": ev}


def write_markdown_log(history: list[dict], loop: dict, path: Path) -> None:
    prim = loop["objective"]["primary"]
    lines = [f"# Experiment log (train only)\n", f"Primary metric: `{prim}`. Guardrails: " +
             ", ".join(f"`{g['metric']}` ({g['kind']} {g['tol']})" for g in loop["guardrails"]) + ".\n",
             f"| # | proposer | change | why tried | {prim} | prec@5 | correct abst. | wrongful abst. | Δ | P(Δ>0) | decision |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    f = lambda x: "-" if x is None else f"{x:.3f}"
    for h in history:
        m = h["metrics"]
        lines.append(f"| {h['iter']} | {h['proposer']} | `{json.dumps(h['patch']) if h['patch'] else 'baseline'}` | {h['rationale']} | "
                     f"{f(m.get(prim))} | {f(m.get('precision@5'))} | {f(m.get('correct_abstention_rate'))} | {f(m.get('wrongful_abstention_rate'))} | "
                     f"{h['delta']:+.4f} | {f(h['prob'])} | **{h['decision']}**: {h['reason']} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_error_analysis(records: list[dict], docs: dict[str, str], path: Path, chunk_len: float | None, per_cat: int = 4) -> None:
    ex = failure_examples(records, per_cat)
    why = {
        "wrong_document": "all top-k passages come from another contract: the query does not identify the contract strongly enough, or a similar clause in another contract outscored it",
        "right_doc_wrong_section": "right contract, wrong passage: vocabulary mismatch between the question and the clause, or a competing clause that mentions the same terms",
        "partial_span": "the answer is only partly covered: chunk boundaries cut through the clause, or the answer is long compared with the chunk size",
        "covered_low_precision": "the answer is covered but most retrieved characters are other text: chunks are much longer than the answer",
    }
    out = ["# Error analysis (train queries)\n",
           "Auto-generated from the final configuration; read the diagnosis lines critically and refine them in REPORT.md.\n"]
    for cat, rs in ex.items():
        out.append(f"\n## {cat.replace('_', ' ')}  ({len(rs)} shown)\n\n_{why[cat]}_\n")
        for r in rs:
            g = r["gold"][0]
            gold_txt = docs[g[0]][g[1]:g[2]].replace("\n", " ")
            top = r["top_hits"][0] if r["top_hits"] else None
            top_txt = docs[top[0]][top[1]:top[2]].replace("\n", " ")[:220] if top else ""
            k = str(max(int(x) for x in r["per_k"]))
            out.append(f"- **{r['qid']}** `{r['query'][:160]}`\n  - gold ({g[2]-g[1]} chars, {g[0]} @{g[1]}): {gold_txt[:220]}…\n"
                       f"  - top hit: {top_txt}…  (doc {'matches' if top and top[0] == g[0] else 'differs'})\n"
                       f"  - recall@{k}={r['per_k'][k]['recall']:.2f} precision@{k}={r['per_k'][k]['precision']:.3f}, confidence={r['confidence']:.3f}, "
                       f"median chunk ≈ {chunk_len:.0f} chars\n")
    wa = [r for r in records if r["answerable"] and r["abstained"]]
    out.append(f"\n## wrongful abstentions ({len(wa)} in total, up to {per_cat} shown)\n\n_a relevant passage exists but the top confidence fell below the threshold_\n")
    for r in sorted(wa, key=lambda r: r["confidence"])[:per_cat]:
        out.append(f"- **{r['qid']}** `{r['query'][:160]}` confidence={r['confidence']:.3f}\n")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("".join(out), encoding="utf-8")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Run the self-improvement loop (train data only)")
    ap.add_argument("--baseline", default="configs/baseline.yaml")
    ap.add_argument("--loop", default="configs/loop.yaml")
    ap.add_argument("--space", default="configs/search_space.yaml")
    ap.add_argument("--out-config", default="configs/final.yaml")
    ap.add_argument("--experiments", default="experiments")
    ap.add_argument("--results", default="results")
    ap.add_argument("--iterations", type=int, default=None)
    args = ap.parse_args(argv)

    base = load_config(args.baseline)
    loop = yaml.safe_load(Path(args.loop).read_text(encoding="utf-8"))
    if args.iterations:
        loop["iterations"] = args.iterations
    space = load_space(args.space)
    ds = load_dataset(base)
    llm = client_from_cfg(base) if "llm" in loop["proposers"] or base["query"]["llm_rewrite"] else None
    res = run_loop(base, ds, loop, space, args.experiments, llm)

    Path(args.results).mkdir(exist_ok=True)
    cfg, final = res["final_cfg"], res["final"]
    save_config(cfg, args.out_config)
    base_train = TrainEvaluator(ds, llm).evaluate(base)
    for name, r in (("baseline", base_train), ("final", final)):
        (Path(args.results) / f"{name}_train.json").write_text(json.dumps(r, indent=1), encoding="utf-8")
    write_error_analysis(final["records"], ds.docs, Path("reports/error_analysis_train.md"), final["median_chunk_len"])
    acc = sum(1 for h in res["history"] if h["decision"] == "accepted")
    prim = loop["objective"]["primary"]
    print(f"\nDone. {len(res['history']) - 1} iterations, {acc} accepted. {prim}: "
          f"{base_train['summary'][prim]:.4f} -> {final['summary'][prim]:.4f} (train). Final config: {args.out_config}")
    print("Test split was never touched. Next: python -m clausefinder.evaluate --config configs/final.yaml --split test")


if __name__ == "__main__":
    main()
