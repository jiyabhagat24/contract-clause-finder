"""The search pipeline: chunk -> index -> (route to contract) -> retrieve -> post-process -> abstain."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .chunking import build_chunks
from .lexicon import expand_terms
from .retrieval import BM25, component_scale, make_retriever, score_all
from .textproc import analyzer_from_cfg, split_query


@dataclass
class Hit:
    doc_id: str
    start: int
    end: int
    text: str
    score: float
    rank: int = 0


@dataclass
class RankOutput:
    hits: list[Hit]
    features: dict
    confidence: float
    scope: str = ""
    question: str = ""
    doc_conf: float | None = None


@dataclass
class SearchResult:
    abstained: bool
    reason: str  # "" | "no_relevant_passage" | "contract_not_found"
    confidence: float
    threshold: float | None
    hits: list[Hit] = field(default_factory=list)
    scope: str = ""
    question: str = ""


class DocRouter:
    """BM25 over each contract's file name plus its first ``header_chars`` characters
    (title, parties, date). The file name is part of the corpus and usually carries the contract title."""

    def __init__(self, docs: dict[str, str], analyzer, header_chars: int):
        self.ids = sorted(docs)
        self.bm25 = BM25(analyzer, 1.2, 0.75).fit(
            [Path(d).stem.replace("_", " ") + "\n" + docs[d][:header_chars] for d in self.ids])

    def score(self, text: str) -> np.ndarray:
        return self.bm25.score(text)

    def scale(self, text: str) -> float:
        return self.bm25.scale(text)


class Pipeline:
    def __init__(self, cfg: dict, docs: dict[str, str], llm=None):
        self.cfg, self.docs, self.llm = cfg, docs, llm
        self.analyzer = analyzer_from_cfg(cfg)
        self.chunks = build_chunks(docs, cfg)
        ctx = cfg["chunk"]["contextualize"]
        texts = [(c.ctx + " " + c.text) if ctx else c.text for c in self.chunks]
        self.retr = make_retriever(cfg, self.analyzer).fit(texts)
        self.threshold: float | None = None
        doc_index = {d: i for i, d in enumerate(sorted(docs))}
        self.chunk_doc = np.array([doc_index[c.doc_id] for c in self.chunks])
        self.router = None
        if cfg["routing"]["enabled"]:
            self.router = DocRouter(docs, self.analyzer, cfg["routing"]["header_chars"])
        self._reranker = None

    # -- query preparation ---------------------------------------------------------------
    def _retrieval_text(self, query: str):
        q = self.cfg["query"]
        scope, question = split_query(query)
        text = question if q["strip_scope"] else query
        if q["expand"]:
            text = text + " " + expand_terms(question)
        if q["llm_rewrite"] and self.llm is not None and self.llm.enabled:
            hyp = self.llm.complete(
                "Write one sentence of contract language that would answer this question. "
                "Output only the sentence.\n\nQuestion: " + question,
                system="You are a contracts lawyer.",
            )
            text = text + " " + hyp
        return scope, question, text

    # -- core ranking ----------------------------------------------------------------------
    def rank(self, query: str, k: int | None = None) -> RankOutput:
        cfg = self.cfg
        k = k or cfg["rank"]["k"]
        scope, question, text = self._retrieval_text(query)
        fused, comps = score_all(self.retr, text)
        src = min(int(cfg["abstain"].get("source", 0) or 0), len(comps) - 1)
        prim = comps[src]
        raw_top = float(prim.max()) if len(prim) else 0.0
        scale = component_scale(self.retr, text, src)
        feats = {
            "raw_top": raw_top,
            "norm_top": raw_top / scale if scale > 0 else 0.0,
            "z_top": (raw_top - float(prim.mean())) / (float(prim.std()) + 1e-9),
        }
        final = np.asarray(fused, dtype=np.float64)
        final = final / (final.max() if final.max() > 0 else 1.0)
        doc_conf = None
        if self.router is not None:
            rt = cfg["routing"]
            rq = re.sub(r"^\s*consider(\s+the)?\s+", "", scope or query, flags=re.I)
            d_raw = self.router.score(rq)
            d_scale = self.router.scale(rq)
            doc_conf = float(d_raw.max() / d_scale) if d_scale > 0 else 0.0
            d_norm = d_raw / (d_raw.max() if d_raw.max() > 0 else 1.0)
            final = final + rt["weight"] * d_norm[self.chunk_doc]
            if rt["top_docs"]:
                keep = np.argsort(-d_raw, kind="stable")[: int(rt["top_docs"])]
                final[~np.isin(self.chunk_doc, keep)] = -1e9
        order = np.argsort(-final, kind="stable")
        pool = cfg["rerank"]["top_n"] if cfg["rerank"]["enabled"] else k
        idxs = self._select(order, max(pool, k))
        if cfg["rerank"]["enabled"]:
            idxs = self._rerank(question or query, idxs)
        idxs = idxs[:k]
        hits = [Hit(self.chunks[i].doc_id, self.chunks[i].start, self.chunks[i].end, self.chunks[i].text,
                    float(fused[i]), r) for r, i in enumerate(idxs, 1)]
        return RankOutput(hits, feats, feats[cfg["abstain"]["feature"]], scope, question, doc_conf)

    def _select(self, order, k):
        post = self.cfg["post"]
        out = []
        taken: dict[str, list[tuple[int, int]]] = {}
        for i in order:
            c = self.chunks[i]
            if post["dedupe"]:
                ov = sum(max(0, min(e, c.end) - max(s, c.start)) for s, e in taken.get(c.doc_id, []))
                if ov / max(1, c.end - c.start) > post["max_overlap"]:
                    continue
                taken.setdefault(c.doc_id, []).append((c.start, c.end))
            out.append(int(i))
            if len(out) >= k:
                break
        return out

    def _rerank(self, question, idxs):  # pragma: no cover (needs sentence-transformers)
        if self._reranker is None:
            from sentence_transformers import CrossEncoder
            self._reranker = CrossEncoder(self.cfg["rerank"]["model"])
        scores = self._reranker.predict([(question, self.chunks[i].text) for i in idxs])
        return [idxs[j] for j in np.argsort(-np.asarray(scores), kind="stable")]

    # -- user-facing search with abstention -----------------------------------------------
    def decide(self, out: RankOutput, threshold="self") -> tuple[bool, str]:
        """Abstain if the named contract is not found, or the best passage is not confident enough.
        ``threshold="self"`` uses ``self.threshold``; evaluation passes an explicit value."""
        thr = self.threshold if threshold == "self" else threshold
        ro = self.cfg["routing"]
        if (self.router is not None and ro.get("abstain_below") is not None and out.scope
                and out.doc_conf is not None and out.doc_conf < ro["abstain_below"]):
            return True, "contract_not_found"
        if thr is not None and out.confidence < thr:
            return True, "no_relevant_passage"
        return False, ""

    def search(self, query: str, k: int | None = None) -> SearchResult:
        out = self.rank(query, k)
        abstained, reason = self.decide(out)
        return SearchResult(abstained, reason, out.confidence, self.threshold,
                            [] if abstained else out.hits, out.scope, out.question)
