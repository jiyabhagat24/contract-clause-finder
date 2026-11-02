# Contract clause finder

Given a natural-language question about contracts ("Does this agreement allow sublicensing to a third-party platform?"), the system returns a **ranked list of passages** most likely to answer it, each with its **source contract and character offsets**, or **returns nothing and says so** when no passage is relevant enough. It runs over the CUAD contracts of LegalBench-RAG-mini, has a web app and a CLI, and includes an evaluation harness and a one-command self-improvement loop that tunes the pipeline on the train split only.

Results and analysis are in `REPORT.md`, not here.

## Setup

- Python 3.10+ (developed on 3.13). No GPU needed.
- ```bash
  python -m venv .venv && source .venv/bin/activate
  pip install -r requirements.txt
  make data        # downloads benchmarks/cuad.json + corpus/cuad/ into ./data (needs huggingface_hub)
  make check       # verifies document[start:end] == answer text for every span, and prints split sizes
  ```
  Offline? Put `benchmarks/cuad.json` and the `corpus/cuad/` folder under `./data/` yourself (same layout as the Hugging Face mirror).
- **LLM (optional, off by default).** Nothing in the default pipeline or loop calls an LLM. To enable one, set `llm.provider` in a config to `ollama` (local; `llm.model: qwen2.5:7b`, server on `localhost:11434`) or `anthropic` (`export ANTHROPIC_API_KEY=...`; never commit keys), set `query.llm_rewrite: true` and/or add `llm` to `proposers` in `configs/loop.yaml`. All LLM responses are cached in `cache/llm_cache.jsonl` (git-ignored) so a run can be replayed without calling the model.
- **Dense retrieval / cross-encoder reranking (optional):** `pip install sentence-transformers`, then the loop may try `retriever.hybrid.components: [bm25, dense]`; embeddings are cached in `cache/`.

## How to run

| what | command |
|---|---|
| Web app | `python app/web_app.py` then open http://127.0.0.1:8000 (standard library only, no extra install; `--port`, `--config` optional) |
| CLI search | `python -m clausefinder search "Who owns the IP in derivative works?" --config configs/final.yaml -k 5` (add `--json` for machine-readable output) |
| Baseline on train | `make baseline` |
| Improvement loop (train only) | `make loop` (= `python -m clausefinder.improve --baseline configs/baseline.yaml`) |
| Evaluate on test (baseline + final, once each) | `make test-eval` |
| Regenerate the report | `make report` |
| Tests | `make tests` (= `pytest -q`) |
| Sanity-grep the unanswerable set against the corpus | `make unans` |
| Offline end-to-end check on **synthetic** data (numbers meaningless) | `make smoke` |

The web app and CLI index the contracts behind the 194 mini queries and use the abstention threshold stored in `artifacts/<config-hash>/`; if none exists for a configuration it is fitted on train automatically.

## Architecture

```
configs/*.yaml ──► Pipeline (clausefinder/pipeline.py)
                    │
 contracts ─► chunking.py ─► chunks (exact char offsets)
                    │            fixed | sentences | clause-aware
                    ▼
              retrieval.py   BM25 · TF-IDF · LSA · (dense) · hybrid (RRF / weighted)
                    ▲
 question ─► textproc.py (scope/question split, stemming) + lexicon.py (domain synonyms) [+ llm.py]
                    │
                    ├─ DocRouter: BM25 over each contract's file name + header → boosts the named contract
                    ├─ post-processing: de-duplicate overlapping hits, optional cross-encoder rerank
                    └─ abstain.py: confidence of the top hit vs. a threshold fitted on train
                    ▼
        ranked hits (doc, start, end, score)  |  "no answer" + reason

evaluate.py  → char-level precision/recall@k, doc/span hit, MRR, abstention both directions
diagnose.py  → failure category per query (wrong contract / right contract wrong section / partial span / over-retrieval)
improve.py   → loop: evaluate → diagnose → propose (rule | coordinate | llm) → evaluate → accept/reject → log
report.py    → builds REPORT.md from results/*.json and experiments/log.jsonl
service.py   → shared by cli.py and app/web_app.py (a small HTTP server; the page is app/web/index.html)
```

- **Configuration** lives in `configs/`: `baseline.yaml` (hand-written), `final.yaml` (written by the loop), `loop.yaml` (objective, guardrails, acceptance rule), `search_space.yaml` (what the loop may change). `clausefinder/config.py` lists every knob with its default.
- **Outputs:** `experiments/log.jsonl` + `log.md` (every iteration, accepted or rejected), `results/*.json` (metrics + per-query records), `results/test_runs.jsonl` (one line per test-set evaluation), `reports/error_analysis_train.md`, `artifacts/` (fitted abstention thresholds).
- **Unanswerable queries:** `eval_sets/unanswerable.json`.

## Reproducing results

From a fresh clone (timings are rough; the loop and the test evaluation each take seconds to a few minutes):

1. `pip install -r requirements.txt && make data && make check`: a few minutes (download dominated).
2. `make unans`: seconds. Review any flagged query, **edit and commit `eval_sets/unanswerable.json` before the next step** (the set must be frozen before the loop starts).
3. `make baseline`: seconds to a minute. Baseline train metrics.
4. `make loop`: minutes (12 iterations, each rebuilds chunks and indexes; LSA/dense iterations are the slow ones). Writes `configs/final.yaml`, `experiments/`, `results/{baseline,final}_train.json`, `reports/error_analysis_train.md`. The loop is seeded (`seed` in `configs/loop.yaml`) and deterministic given the same data.
5. `make test-eval`: seconds. Evaluates baseline and final on test, **once each**, and records the runs in `results/test_runs.jsonl`.
6. `make report`: writes `REPORT.md` from the files above. Sections marked `<!-- REVIEW -->` need your own reading of the numbers.

## Assumptions

1. **Benchmark file format.** `benchmarks/cuad.json` is `{"tests": [{"query", "snippets": [{"file_path", "span": [start, end], "answer"}]}]}`. The loader also accepts `start`/`end` keys. Document ids are the `file_path` relative to `corpus/` (e.g. `cuad/Foo.txt`); a leading `corpus/` or `./` is stripped.
2. **Offsets** assume files read in Python's default text mode with UTF-8 (as the brief says). `make check` verifies this for every span and fails loudly if any mismatch.
3. **Mini subset.** Selected with the authors' `mini()` and split with `assign_split()`, both copied verbatim. All contracts referenced by the 194 queries (train and test) are indexed together; the split is over queries, not documents.
4. **Metrics.** Character-level precision/recall per query, retrieved characters counted once (union within a document), averaged over answerable queries. Retrieval metrics use the raw ranked list; abstention is reported separately, and `e2e_recall@k` counts refused queries as zero.
5. **Primary k = 5.** Chosen as a plausible "a lawyer will look at the top few results" setting; the loop's primary metric is recall@5.
6. **Abstention** = top-1 confidence below a threshold fitted on train: at most 10% of answerable train queries refused, subject to that, maximise correctly refused unanswerable train queries. Test uses the stored train threshold and never fits anything.
7. **Query format.** Benchmark queries have the form "Consider the <contract description>; <question>". The pipeline splits them into a scope and a question (`split_query` in `clausefinder/textproc.py`). If a query doesn't match this form, the whole text is treated as the question.
8. **Unanswerable set.** 36 queries in four groups (out-of-domain, absent clause type, contract not in corpus, real contract name + absent clause). Some entries contain `{contract_title}`, filled deterministically at load time with a real contract description taken from a benchmark query's scope (so they are shaped like real queries, not like file names); the split uses the unfilled text. The `absent_terms` field is used only by `make unans`, never by retrieval. It was written before inspecting the corpus, which is why `make unans` exists.
9. **Contract routing** may use each contract's file name as well as its first 2,500 characters. The file name is part of the corpus and available at query time; no ground truth is involved.
10. **Query-expansion lexicon** (`lexicon.py`) is hand-written from general knowledge of contract clause types. It contains no benchmark answers; the loop decides on train whether it helps.
11. **Synthetic data** (`clausefinder/synth.py`) exists only to test the code offline. No reported number comes from it.
12. **Test-set discipline.** `TrainEvaluator` in `improve.py` is built from the train split only. `evaluate --split test` requires a threshold already fitted on train, and appends every run to `results/test_runs.jsonl`.

## AI tool usage

I used Claude (Anthropic) as a coding assistant. It drafted the pipeline, evaluation harness, improvement loop, web app, CLI, tests, documentation and the first version of the unanswerable queries, and it ran the test-split evaluation (once per configuration) in its own workspace on the same data. I downloaded the data, ran and checked the code on my own machine (data check; baseline and final train evaluations reproduced the logged numbers), reviewed the results, and wrote the analysis in the report. No LLM is called by the system itself in the reported configuration.
