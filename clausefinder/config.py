"""Configuration handling.

Every pipeline choice lives in a YAML file (see configs/). A config is a plain nested dict;
``DEFAULTS`` documents every knob. ``config_hash`` hashes only the knobs that actually change
behaviour (``canonical``), so two configs that differ only in an unused parameter (e.g. chunk
``size`` while the strategy is ``clause``) are treated as the same pipeline.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import yaml

DEFAULTS: dict = {
    "name": "unnamed",
    "notes": "",
    "data": {
        "root": "data",  # folder that contains benchmarks/ and corpus/
        "benchmark": "benchmarks/cuad.json",
        "corpus": "corpus",
        "unanswerable": "eval_sets/unanswerable.json",
        "mini_n": 194,
    },
    "chunk": {
        "strategy": "fixed",  # fixed | sentences | clause
        "size": 500,  # fixed: window size in characters
        "overlap": 0,  # fixed: characters shared between neighbouring windows
        "max_chars": 600,  # sentences/clause: soft maximum chunk length
        "min_chars": 100,  # sentences/clause: smaller pieces are merged into a neighbour
        "overlap_sentences": 0,  # sentences/clause: sentences repeated between neighbours
        "contextualize": False,  # prepend "title | heading" to the text that is *indexed*
    },
    "text": {"stem": False, "stopwords": True, "ngram": 1},
    "query": {
        "strip_scope": False,  # split "Consider the X Agreement; <question>" into scope + question
        "expand": False,  # append contract-domain synonyms (lexicon.py) to the question
        "llm_rewrite": False,  # optional: LLM writes a hypothetical clause (cached)
    },
    "retriever": {
        "type": "bm25",  # bm25 | tfidf | lsa | dense | hybrid
        "k1": 1.5,
        "b": 0.75,
        "lsa_dim": 200,
        "dense_model": "BAAI/bge-small-en-v1.5",
        "dense_query_prefix": "Represent this sentence for searching relevant passages: ",
        "hybrid": {
            "components": ["bm25", "lsa"],
            "method": "rrf",  # rrf | weighted
            "weights": [1.0, 1.0],
            "rrf_k": 60,
        },
    },
    "routing": {  # contract-level routing from the first chars of each contract
        "enabled": False,
        "header_chars": 2500,
        "weight": 0.3,
        "top_docs": None,  # restrict to the best N contracts (None = no restriction)
        # if the contract named in the query scores below this, say "contract not found". Scale: BM25 score
        # of the best contract as a fraction of the best attainable; an exact title match is ~0.5, a missing
        # contract is typically < 0.15 (see tests). Not tuned by the loop: set it by looking at train queries.
        "abstain_below": None,
    },
    "post": {"dedupe": False, "max_overlap": 0.5},
    "rerank": {"enabled": False, "model": "cross-encoder/ms-marco-MiniLM-L-6-v2", "top_n": 20},
    "rank": {"k": 5},
    "abstain": {
        "feature": "raw_top",  # raw_top | norm_top | z_top
        "max_wrongful": 0.10,  # threshold fitted on train: max share of answerable queries we may refuse
        "source": 0,  # which hybrid component supplies the confidence feature
    },
    "eval": {"ks": [1, 2, 3, 5, 10], "primary_k": 5},
    "llm": {"provider": "none", "model": "", "cache": "cache/llm_cache.jsonl"},
}


def deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(path: str | Path) -> dict:
    path = Path(path)
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    cfg = deep_merge(DEFAULTS, raw)
    if cfg["name"] == "unnamed":
        cfg["name"] = path.stem
    return cfg


def save_config(cfg: dict, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")


def get_path(cfg: dict, dotted: str):
    cur = cfg
    for part in dotted.split("."):
        cur = cur[part]
    return cur


def set_path(cfg: dict, dotted: str, value) -> None:
    parts = dotted.split(".")
    cur = cfg
    for part in parts[:-1]:
        cur = cur[part]
    cur[parts[-1]] = copy.deepcopy(value)


def apply_patch(cfg: dict, patch: dict) -> dict:
    """Return a copy of cfg with {"chunk.size": 800, ...} applied."""
    out = copy.deepcopy(cfg)
    for k, v in patch.items():
        set_path(out, k, v)
    return out


def _uses_bm25(r: dict) -> bool:
    return r["type"] == "bm25" or (r["type"] == "hybrid" and "bm25" in r["hybrid"]["components"])


def _uses(r: dict, name: str) -> bool:
    return r["type"] == name or (r["type"] == "hybrid" and name in r["hybrid"]["components"])


def canonical(cfg: dict) -> dict:
    """Drop parameters that cannot influence behaviour under the current choices."""
    c = copy.deepcopy(cfg)
    for k in ("name", "notes"):
        c.pop(k, None)
    c["llm"].pop("cache", None)
    ch = c["chunk"]
    if ch["strategy"] == "fixed":
        for k in ("max_chars", "min_chars", "overlap_sentences"):
            ch.pop(k, None)
    else:
        for k in ("size", "overlap"):
            ch.pop(k, None)
    r = c["retriever"]
    if not _uses_bm25(r):
        r.pop("k1", None), r.pop("b", None)
    if not _uses(r, "lsa"):
        r.pop("lsa_dim", None)
    if not _uses(r, "dense"):
        r.pop("dense_model", None), r.pop("dense_query_prefix", None)
    if r["type"] != "hybrid":
        r.pop("hybrid", None)
    else:
        if r["hybrid"]["method"] == "rrf":
            pass
        r["hybrid"]["weights"] = list(r["hybrid"]["weights"])[: len(r["hybrid"]["components"])]
    if r["type"] != "hybrid":
        c["abstain"].pop("source", None)
    ro = c["routing"]
    if not ro["enabled"]:
        c["routing"] = {"enabled": False}
    if not c["post"]["dedupe"]:
        c["post"] = {"dedupe": False}
    if not c["rerank"]["enabled"]:
        c["rerank"] = {"enabled": False}
    if not c["query"]["llm_rewrite"]:
        c["llm"] = {"provider": "none"}
    return c


def config_hash(cfg: dict) -> str:
    blob = json.dumps(canonical(cfg), sort_keys=True, default=str)
    return hashlib.sha1(blob.encode("utf-8")).hexdigest()[:10]
