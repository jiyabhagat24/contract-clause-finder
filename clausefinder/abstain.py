"""Abstention: decide when no passage is relevant enough.

The system abstains when the top-1 confidence is below a threshold. The threshold is fitted on
*train* queries only: among thresholds that wrongly refuse at most ``max_wrongful`` of answerable
queries, take the one that correctly refuses the most unanswerable queries.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def fit_threshold(answerable_conf, unanswerable_conf, max_wrongful: float = 0.10) -> dict:
    a = np.asarray(list(answerable_conf), dtype=float)
    u = np.asarray(list(unanswerable_conf), dtype=float)
    if len(a) == 0 or len(u) == 0:
        return {"threshold": None, "wrongful": 0.0, "correct": 0.0, "n_ans": int(len(a)), "n_unans": int(len(u))}
    vals = np.unique(np.concatenate([a, u]))
    mids = (vals[:-1] + vals[1:]) / 2.0
    cands = np.concatenate([[vals[0] - 1e-9], mids, [vals[-1] + 1e-9]])
    best = None
    for t in cands:  # abstain when conf < t
        wrongful = float((a < t).mean())
        correct = float((u < t).mean())
        if wrongful <= max_wrongful:
            key = (correct, -wrongful)
            if best is None or key > best[0]:
                best = (key, float(t), wrongful, correct)
    _, t, w, c = best
    return {"threshold": t, "wrongful": w, "correct": c, "n_ans": int(len(a)), "n_unans": int(len(u))}


def threshold_path(root: str | Path, cfg_hash: str) -> Path:
    return Path(root) / cfg_hash / "threshold.json"


def save_threshold(root, cfg_hash, info: dict) -> None:
    p = threshold_path(root, cfg_hash)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(info, indent=2), encoding="utf-8")


def load_threshold(root, cfg_hash):
    p = threshold_path(root, cfg_hash)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None
