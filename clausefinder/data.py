"""Dataset loading: LegalBench-RAG-mini (CUAD) + the frozen unanswerable set.

``mini`` and ``assign_split`` are the exact functions given in the brief.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
from dataclasses import dataclass, field
from pathlib import Path

from .textproc import split_query


# --- functions given in the brief (kept verbatim) -----------------------------------------
def mini(tests, n=194):
    if len(tests) <= n:
        return tests

    def key(t):
        random.seed(t["snippets"][0]["file_path"])
        return random.random()

    return sorted(tests, key=key)[:n]


def assign_split(query: str) -> str:
    h = int(hashlib.sha256(query.strip().encode("utf-8")).hexdigest(), 16)
    return "test" if h % 10 < 3 else "train"


# ------------------------------------------------------------------------------------------
@dataclass
class Span:
    doc_id: str
    start: int
    end: int
    text: str = ""


@dataclass
class Query:
    qid: str
    text: str
    spans: list[Span]
    answerable: bool
    split: str
    group: str = "benchmark"
    raw: str = ""  # un-templated text (unanswerable set), used for the split


@dataclass
class Dataset:
    docs: dict[str, str]
    answerable: list[Query]
    unanswerable: list[Query]
    meta: dict = field(default_factory=dict)

    def split(self, name: str) -> tuple[list[Query], list[Query]]:
        return (
            [q for q in self.answerable if q.split == name],
            [q for q in self.unanswerable if q.split == name],
        )


def norm_doc_id(file_path: str) -> str:
    p = file_path.replace("\\", "/")
    while p.startswith("./"):
        p = p[2:]
    if p.startswith("corpus/"):
        p = p[len("corpus/"):]
    return p


def resolve_doc_path(corpus_root: Path, doc_id: str) -> Path:
    for cand in (corpus_root / doc_id, corpus_root.parent / doc_id, corpus_root / Path(doc_id).name):
        if cand.exists():
            return cand
    hits = list(corpus_root.rglob(Path(doc_id).name))
    if hits:
        return hits[0]
    raise FileNotFoundError(f"Cannot find contract {doc_id!r} under {corpus_root}")


def read_doc(path: Path) -> str:
    # Default text mode + UTF-8, as the benchmark's character offsets assume.
    with open(path, encoding="utf-8") as f:
        return f.read()


def _span_from(sn: dict) -> Span:
    if "span" in sn:
        s, e = sn["span"]
    else:
        s, e = sn["start"], sn["end"]
    return Span(norm_doc_id(sn["file_path"]), int(s), int(e), sn.get("answer", ""))


def title_from_doc_id(doc_id: str) -> str:
    return Path(doc_id).stem.replace("_", " ")


def real_scopes(answerable: list[Query]) -> list[str]:
    """Contract descriptions taken from real benchmark queries ("Amendment No. 3 to X Agreement between A and B"),
    without the leading "Consider the". Used only to make unanswerable queries look like real ones."""
    seen = set()
    for q in answerable:
        scope, _ = split_query(q.text)
        scope = re.sub(r"^\s*consider(\s+the)?\s+", "", scope, flags=re.I).strip()
        if scope:
            seen.add(scope)
    return sorted(seen)


def load_unanswerable(path: str | Path, doc_ids: list[str], scopes: list[str] | None = None) -> list[Query]:
    items = json.loads(Path(path).read_text(encoding="utf-8"))["queries"]
    pool = scopes or [title_from_doc_id(d) for d in sorted(doc_ids)]
    out = []
    for it in items:
        raw = it["query"]
        text = raw
        if "{contract_title}" in raw:
            h = int(hashlib.sha256(raw.encode("utf-8")).hexdigest(), 16)
            text = raw.replace("{contract_title}", pool[h % len(pool)])
        out.append(Query(it["id"], text, [], False, assign_split(raw), it.get("group", "unanswerable"), raw))
    return out


def load_dataset(cfg: dict, validate: bool = True) -> Dataset:
    d = cfg["data"]
    root = Path(d["root"])
    tests = json.loads((root / d["benchmark"]).read_text(encoding="utf-8"))["tests"]
    tests = mini(tests, d.get("mini_n", 194))
    corpus_root = root / d["corpus"]
    answerable: list[Query] = []
    for i, t in enumerate(tests):
        spans = [_span_from(s) for s in t["snippets"]]
        answerable.append(Query(f"b{i:04d}", t["query"], spans, True, assign_split(t["query"])))
    doc_ids = sorted({s.doc_id for q in answerable for s in q.spans})
    docs = {did: read_doc(resolve_doc_path(corpus_root, did)) for did in doc_ids}
    unans = load_unanswerable(d["unanswerable"], doc_ids, real_scopes(answerable))
    ds = Dataset(docs, answerable, unans)
    if validate:
        ds.meta["span_check"] = validate_spans(ds)
    return ds


def validate_spans(ds: Dataset) -> dict:
    """Check document[start:end] == answer text for every ground-truth span."""
    n = bad = 0
    examples = []
    for q in ds.answerable:
        for s in q.spans:
            n += 1
            got = ds.docs[s.doc_id][s.start:s.end]
            if s.text and got != s.text:
                bad += 1
                if len(examples) < 3:
                    examples.append({"qid": q.qid, "doc": s.doc_id, "expected": s.text[:80], "got": got[:80]})
    return {"spans": n, "mismatches": bad, "examples": examples}
