"""Shared by the CLI and the web app: load a configured pipeline and format results."""
from __future__ import annotations

import html

from .abstain import load_threshold
from .config import config_hash, load_config
from .data import load_dataset
from .evaluate import evaluate_split
from .llm import client_from_cfg
from .pipeline import Pipeline, SearchResult


def load_pipeline(config_path: str, art_root: str = "artifacts"):
    """Build the index for the contracts behind the 194 mini queries and attach the abstention
    threshold fitted on train. If none exists yet for this configuration it is fitted now (train only)."""
    cfg = load_config(config_path)
    ds = load_dataset(cfg, validate=False)
    llm = client_from_cfg(cfg) if cfg["query"]["llm_rewrite"] else None
    pipe = Pipeline(cfg, ds.docs, llm)
    info = load_threshold(art_root, config_hash(cfg))
    if info is None:
        info = evaluate_split(pipe, ds, "train", art_root)["threshold"]
    pipe.threshold = info["threshold"]
    return pipe, ds, info


def result_to_dict(res: SearchResult) -> dict:
    return {
        "abstained": res.abstained, "reason": res.reason, "confidence": res.confidence, "threshold": res.threshold,
        "scope": res.scope, "question": res.question,
        "results": [{"rank": h.rank, "doc": h.doc_id, "start": h.start, "end": h.end, "score": h.score, "text": h.text}
                    for h in res.hits],
    }


REASONS = {
    "no_relevant_passage": "No passage in the indexed contracts is relevant enough to answer this question.",
    "contract_not_found": "The contract named in the question was not found among the indexed contracts.",
}


def format_text(res: SearchResult, width: int = 600) -> str:
    if res.abstained:
        return (f"NO ANSWER: {REASONS.get(res.reason, res.reason)}\n"
                f"  (confidence {res.confidence:.3f} below threshold {res.threshold})")
    lines = []
    for h in res.hits:
        body = " ".join(h.text.split())
        lines.append(f"#{h.rank}  {h.doc_id}  chars {h.start}-{h.end}  score {h.score:.3f}\n    {body[:width]}{'…' if len(body) > width else ''}")
    return "\n\n".join(lines) if lines else "No results."


def highlight_html(doc: str, start: int, end: int, context: int = 400) -> str:
    """Passage inside its surrounding text, highlighted. HTML-escaped."""
    a, b = max(0, start - context), min(len(doc), end + context)
    return (html.escape(doc[a:start]) + "<mark>" + html.escape(doc[start:end]) + "</mark>" + html.escape(doc[end:b])).replace("\n", "<br>")
