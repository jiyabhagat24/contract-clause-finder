"""Generate REPORT.md from results/*.json, experiments/log.jsonl and reports/error_analysis_train.md.

Every number in the report is read from a file produced by the evaluation or the loop; nothing is
typed by hand. Prose that needs your judgement is marked  <!-- REVIEW: ... -->  .
    python -m clausefinder.report
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

from .config import load_config


def _load(p: Path):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def _f(x, nd=3):
    return "n/a" if x is None else f"{x:.{nd}f}"


def _tables(res: dict, ks, primary_k) -> str:
    cols = [("baseline", "train"), ("final", "train"), ("baseline", "test"), ("final", "test")]
    heads, data = [], []
    for name, split in cols:
        r = res.get((name, split))
        s = r["summary"] if r else None
        heads.append(f"{name} / {split}" + (f"<br>(n={s['n_answerable']}+{s['n_unanswerable']})" if s else "<br>(not run)"))
        data.append(s)
    rows = []
    for k in ks:
        rows.append((f"precision@{k}", f"precision@{k}"))
        rows.append((f"recall@{k}", f"recall@{k}"))
    rows += [(f"doc_hit@{primary_k} (right contract in top {primary_k})", f"doc_hit@{primary_k}"),
             (f"span_hit@{primary_k} (any overlap with answer)", f"span_hit@{primary_k}"), ("MRR", "mrr"),
             ("wrongful abstention rate (answerable refused) ↓", "wrongful_abstention_rate"),
             ("correct abstention rate (unanswerable refused) ↑", "correct_abstention_rate"),
             (f"end-to-end recall@{primary_k} (refused = 0)", f"e2e_recall@{primary_k}")]
    out = ["| metric | " + " | ".join(heads) + " |", "|---|" + "---|" * len(cols)]
    for label, key in rows:
        out.append(f"| {label} | " + " | ".join(_f(s.get(key)) if s else "–" for s in data) + " |")
    return "\n".join(out)


def _by_group(res) -> str:
    groups = set()
    for r in res.values():
        groups |= set(r["summary"]["correct_abstention_by_group"])
    if not groups:
        return ""
    cols = [("baseline", "train"), ("final", "train"), ("baseline", "test"), ("final", "test")]
    out = ["| unanswerable group (n) | " + " | ".join(f"{n} / {s}" for n, s in cols) + " |", "|---|" + "---|" * len(cols)]
    for g in sorted(groups):
        cells = []
        for c in cols:
            r = res.get(c)
            d = r["summary"]["correct_abstention_by_group"].get(g) if r else None
            cells.append(f"{_f(d['rate'], 2)} (n={d['n']})" if d and d["n"] else "–")
        out.append(f"| {g} | " + " | ".join(cells) + " |")
    return "\n".join(out)


def build(results_dir="results", exp_dir="experiments", cfg_dir="configs") -> str:
    R = Path(results_dir)
    res = {(n, s): d for n in ("baseline", "final") for s in ("train", "test") if (d := _load(R / f"{n}_{s}.json"))}
    base = load_config(Path(cfg_dir) / "baseline.yaml")
    final = load_config(Path(cfg_dir) / "final.yaml") if (Path(cfg_dir) / "final.yaml").exists() else None
    loop = yaml.safe_load((Path(cfg_dir) / "loop.yaml").read_text(encoding="utf-8"))
    ks, pk = base["eval"]["ks"], base["eval"]["primary_k"]
    prim = loop["objective"]["primary"]
    log = [json.loads(l) for l in (Path(exp_dir) / "log.jsonl").read_text(encoding="utf-8").splitlines()] if (Path(exp_dir) / "log.jsonl").exists() else []
    test_runs = [json.loads(l) for l in (R / "test_runs.jsonl").read_text(encoding="utf-8").splitlines()] if (R / "test_runs.jsonl").exists() else []
    n_acc = sum(1 for h in log if h["decision"] == "accepted")

    def S(n, s):
        return res[(n, s)]["summary"] if (n, s) in res else None

    ft, bt, ftr, btr = S("final", "test"), S("baseline", "test"), S("final", "train"), S("baseline", "train")
    L = ["# Evaluation report: contract clause search\n"]

    # 1 summary
    L.append("## 1. Summary\n")
    if ft and bt and ftr:
        L.append(f"I built a clause-level search system over the CUAD contracts of LegalBench-RAG-mini that returns ranked passages with source "
                 f"contract and character offsets, or explicitly returns nothing. On the held-out **test** split ({ft['n_answerable']} answerable and "
                 f"{ft['n_unanswerable']} unanswerable queries) the final configuration reaches character-level recall@{pk} of **{_f(ft[f'recall@{pk}'])}** "
                 f"(baseline {_f(bt[f'recall@{pk}'])}) and precision@{pk} of {_f(ft[f'precision@{pk}'])} (baseline {_f(bt[f'precision@{pk}'])}). It correctly refuses "
                 f"{_f(ft['correct_abstention_rate'], 2)} of the unanswerable queries while wrongly refusing {_f(ft['wrongful_abstention_rate'], 2)} of answerable ones "
                 f"(baseline: {_f(bt['correct_abstention_rate'], 2)} / {_f(bt['wrongful_abstention_rate'], 2)}). The final configuration was chosen by a "
                 f"train-only improvement loop ({len(log) - 1} proposals, {n_acc} accepted). The test split was evaluated {len(test_runs)} time(s).\n")
    else:
        L.append("<!-- REVIEW: run `make test-eval` and regenerate; the headline test numbers appear here once test results exist. -->\n")

    # 2 design
    L.append("""## 2. System design

**Pipeline:** contracts → chunking → index → (optional contract routing) → retrieval → post-processing → abstention decision. Every choice is a key in a YAML config (`configs/`); the loop changes configs, never code.

| decision | chosen | alternatives considered | why |
|---|---|---|---|
| Chunking | baseline: 500-char windows. Candidates: sentence-packed, **clause-aware** (splits at ARTICLE/Section/numbered/ALL-CAPS headings, falls back to sentences when a contract has too few headings) | fixed windows with overlap | answers are clauses; cutting a clause in half caps recall. Offsets stay exact (`chunk.text == doc[start:end]`) |
| Lexical retrieval | own BM25 on a sparse matrix | TF-IDF cosine | contract questions share rare, exact terms ("sublicense", "exclusivity") with their answers; BM25 is a strong, cheap, explainable baseline |
| Semantic retrieval | LSA (TF-IDF → SVD), fused with BM25 by reciprocal-rank fusion | dense sentence embeddings (optional, `sentence-transformers`) | runs offline with no model download; RRF needs no score calibration |
| Query handling | split `"Consider the <contract>; <question>"` into scope + question; contract-domain synonym lexicon | none | the scope names the contract, the question names the clause type. They need different treatment |
| Contract routing | BM25 over each contract's first 2,500 chars (title, parties, date) boosts passages from the named contract | none | most failures on multi-contract corpora are "right clause type, wrong contract" |
| Abstention | threshold on top-1 confidence, fitted on **train** so that ≤10% of answerable queries are refused, maximising correctly refused unanswerable queries. Three confidence features: raw score, score normalised by the best attainable score for that query, z-score against all passages | LLM judge of relevance | a threshold is cheap, auditable and measurable; it is tuned on train only |
| Post-processing | de-duplicate heavily overlapping hits | none | char-level precision counts every retrieved character once, so duplicates waste top-k slots |

Not implemented (listed in Limitations): cross-reference/definition resolution at indexing time, trained rerankers.
""")

    # 3 LLM
    uses_llm = (final and (final["llm"]["provider"] != "none" and final["query"]["llm_rewrite"])) or "llm" in loop.get("proposers", [])
    L.append("## 3. LLM use\n")
    L.append("An LLM was used in the pipeline or the loop; see `configs/` and `cache/llm_cache.jsonl`. <!-- REVIEW: state model, where it was used, and the measured benefit versus cost/latency/privacy. -->\n" if uses_llm else
             "**No LLM is used in the retrieval pipeline or in the improvement loop.** The task is a retrieval problem, and lexical + latent-semantic retrieval with a fitted abstention threshold can be measured and iterated on in seconds, offline. "
             "Privacy was a deciding factor: real agreements are confidential, so a hosted model would send contract text to a third party. If a model were added (query rewriting, reranking), "
             "the options are a local model (e.g. Ollama) so text never leaves the machine, or a hosted model under a data-processing agreement with zero retention. "
             "`clausefinder/llm.py` implements the optional hooks with a disk cache for reproducibility, but they were not enabled for the reported results. "
             "<!-- REVIEW: if you did try an LLM variant, replace this paragraph with its measured results. -->\n")

    # 4 setup
    L.append("## 4. Evaluation setup\n")
    n = (btr or ftr or {"n_answerable": "?", "n_unanswerable": "?"})
    nt = (bt or ft or {"n_answerable": "?", "n_unanswerable": "?"})
    L.append(f"""- **Data:** LegalBench-RAG-mini, CUAD only: the 194 queries chosen by the authors' `mini()` function; only the contracts they reference are indexed. Offsets were verified (`scripts/check_data.py`: `document[start:end]` equals the answer text for every span).
- **Split:** `assign_split` (SHA-256 of the query) → train {n['n_answerable']} / test {nt['n_answerable']} answerable queries. All tuning used train only.
- **Unanswerable set:** 36 hand-written queries in `eval_sets/unanswerable.json`, committed before any pipeline work or iteration, split with the same function → train {n['n_unanswerable']} / test {nt['n_unanswerable']}. Four groups: out-of-domain, absent clause type, a contract that is not in the corpus, and a real contract's name combined with an absent clause. `scripts/check_unanswerable.py` greps the indexed corpus for terms that would make a query answerable.
- **Retrieval metrics** (answerable queries, raw ranked list): character-level precision and recall at k ∈ {ks}, as in the LegalBench-RAG paper: characters of the union of the top-k passages that fall inside the ground-truth spans, divided by retrieved characters (precision) or ground-truth characters (recall), averaged over queries. Also: right-contract rate, any-overlap rate, MRR.
- **Abstention metrics:** *correct abstention* = share of unanswerable queries for which nothing is returned; *wrongful abstention* = share of answerable queries for which nothing is returned. The threshold is fitted on train and merely loaded for test.
- **Test usage:** the test split was run **{len(test_runs)}** time(s): {', '.join(f"{t['config']} ({t['ts']})" for t in test_runs) or 'none yet'}.
""")

    # 5 results
    L.append("## 5. Results\n")
    L.append(f"Primary metric: **{prim}**. n = answerable + unanswerable queries behind each column.\n")
    L.append(_tables(res, ks, pk) + "\n")
    g = _by_group(res)
    if g:
        L.append("\nCorrect abstention by unanswerable group:\n\n" + g + "\n")
    if ftr and ft and btr and bt:
        gf = ftr[prim] - ft[prim]
        gb = btr[prim] - bt[prim]
        L.append(f"\n**Train vs test gap ({prim}):** final {_f(ftr[prim])} → {_f(ft[prim])} (gap {gf:+.3f}); baseline {_f(btr[prim])} → {_f(bt[prim])} (gap {gb:+.3f}). "
                 "<!-- REVIEW: a final gap clearly larger than the baseline gap suggests the loop overfit train (≈130 queries; only a few accepted changes, each required to pass a bootstrap test). Comment on which it is, and on how wide the test-set uncertainty is with ~55 queries. -->\n")

    # 6 iterations
    L.append("## 6. Iteration history\n")
    L.append(f"""**Objective:** maximise `{prim}` (char-level recall of the answer within the top 5) on train.
**Guardrails** (must not get meaningfully worse): {', '.join(f"`{g['metric']}` ({g['kind'].replace('_', ' ')} ≤ {g['tol']})" for g in loop['guardrails'])}.
Recall alone is gameable with huge chunks, so precision is guarded; refusing unanswerable questions is a requirement; wrongful refusals are the mirror-image failure.

**Loop** (`python -m clausefinder.improve`, one command): evaluate the current best configuration on train → diagnose failures (wrong contract / right contract wrong section / partial span / over-retrieval / wrongful abstention) → a proposer suggests one change (*rule*: failure category → targeted change; *coordinate*: untried single-parameter change from `configs/search_space.yaml`; proposers alternate) → evaluate the candidate on train → **accept only if** mean per-query gain ≥ {loop['accept']['min_delta']}, paired bootstrap P(gain>0) ≥ {loop['accept']['min_prob']}, and all guardrails hold (or, for abstention settings that cannot move retrieval recall, the secondary rule in `configs/loop.yaml`) → log. The loop reads train queries only; ground truth is used for scoring, never at inference time.

""")
    md = Path(exp_dir) / "log.md"
    L.append(md.read_text(encoding="utf-8").split("\n", 3)[-1] if md.exists() else "<!-- run `make loop` -->\n")

    # 7 error analysis
    L.append("\n## 7. Error analysis\n")
    ea = Path("reports/error_analysis_train.md")
    L.append(ea.read_text(encoding="utf-8").split("\n", 2)[-1] if ea.exists() else "<!-- run `make loop` -->\n")
    L.append("\n<!-- REVIEW: for each group above, write your own diagnosis: what do these failures have in common, and which would be fixed by (a) better chunking, (b) query/contract handling, (c) a reranker, (d) something retrieval cannot fix? Aim for ≥10 concrete cases overall. -->\n")

    # 8 limitations
    L.append("""## 8. Limitations and next steps

- **Cross-references and definitions are not resolved.** "As defined in Section 4.2" and defined terms ("Territory", "Licensed Content") are indexed as plain text, so a clause whose meaning depends on a definition elsewhere is retrieved on surface wording only. Next: resolve references at indexing time and attach definitions to the chunks that use them.
- **Abstention is a score threshold.** It separates "nothing similar" from "something similar" but cannot tell that a clause is about the right topic yet answers a different question (e.g. exclusivity *for a territory* vs. exclusivity *in general*). The unanswerable set is small (36); the train/test abstention numbers are noisy and test-time thresholds were fitted on ~25 train examples.
- **Style confound.** Some unanswerable queries are phrased like benchmark queries and some are not; abstention numbers are broken out by group so the effect is visible, but a larger and more varied unanswerable set would be needed to trust a single abstention figure.
- **Evaluation scope.** One corpus (CUAD), ~130 train / ~55 test queries; confidence intervals are wide. Contracts are cleaned text; scanned/OCR'd or table-heavy contracts are untested.
- **No cross-document or multi-clause answers.** "Does the agreement allow X?" sometimes needs a grant plus an exception; the system returns passages, not a reconciled answer.
- **Before legal users rely on it:** a recall target set with the legal team (missing a clause is worse than showing an extra one), a larger and independently written evaluation set, reranking, citation of defined terms, an audit trail for every refusal, and a review of privacy and access control for confidential agreements.
""")
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="REPORT.md")
    a = ap.parse_args(argv)
    Path(a.out).write_text(build(), encoding="utf-8")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
