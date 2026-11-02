import copy
import json

import numpy as np
import pytest
import yaml

from clausefinder.config import apply_patch
from clausefinder.improve import (TrainEvaluator, decide, paired_bootstrap, rule_proposals, run_loop)

LOOP = {
    "objective": {"primary": "recall@5"},
    "guardrails": [{"metric": "precision@5", "kind": "drop_rel", "tol": 0.15},
                   {"metric": "correct_abstention_rate", "kind": "drop_abs", "tol": 0.05},
                   {"metric": "wrongful_abstention_rate", "kind": "rise_abs", "tol": 0.03}],
    "accept": {"min_delta": 0.005, "min_prob": 0.8, "bootstrap": 500, "secondary": {"metric": "correct_abstention_rate", "min_gain": 0.05}},
    "iterations": 4, "proposers": ["rule", "coordinate"], "seed": 0,
}


def _res(recalls, prec=0.1, correct=0.5, wrongful=0.05):
    recs = [{"qid": f"q{i}", "answerable": True, "per_k": {"5": {"recall": r, "precision": prec}}} for i, r in enumerate(recalls)]
    return {"records": recs, "summary": {"precision@5": prec, "correct_abstention_rate": correct, "wrongful_abstention_rate": wrongful}}


def test_bootstrap_probability():
    assert paired_bootstrap(np.full(50, 0.1), 500, 0) == 1.0
    assert paired_bootstrap(np.zeros(50), 500, 0) == 0.0
    noisy = np.array([0.5, -0.5] * 25)
    assert 0.2 < paired_bootstrap(noisy, 2000, 0) < 0.8


def test_accept_clear_gain():
    d = decide(_res([0.2] * 40), _res([0.4] * 40), LOOP)
    assert d["accept"] and d["delta"] == pytest.approx(0.2)


def test_reject_tiny_gain_and_noise():
    assert not decide(_res([0.2] * 40), _res([0.202] * 40), LOOP)["accept"]
    cur = [0.2] * 40
    cand = [0.9, 0.0] * 20  # mean gain ~+0.25 but wildly noisy per query vs constant base
    d = decide(_res(cur), _res(cand), LOOP)
    assert d["delta"] > 0.005 and (not d["accept"] or d["prob"] >= 0.8)


@pytest.mark.parametrize("kwargs,frag", [
    ({"prec": 0.05}, "precision@5"),
    ({"correct": 0.4}, "correct_abstention_rate"),
    ({"wrongful": 0.2}, "wrongful_abstention_rate"),
])
def test_guardrails_veto_a_gain(kwargs, frag):
    d = decide(_res([0.2] * 40), _res([0.4] * 40, **kwargs), LOOP)
    assert not d["accept"] and frag in d["reason"]


def test_secondary_route_accepts_abstention_gain_when_primary_flat():
    d = decide(_res([0.3] * 40, correct=0.4), _res([0.3] * 40, correct=0.6), LOOP)
    assert d["accept"] and "secondary" in d["reason"]
    assert not decide(_res([0.3] * 40, correct=0.4), _res([0.2] * 40, correct=0.9), LOOP)["accept"]  # primary dropped


def test_rule_proposals_follow_the_diagnosis(base_cfg):
    space = yaml.safe_load(open("configs/search_space.yaml"))
    shares = {"success": 0.2, "covered_low_precision": 0, "partial_span": 0, "right_doc_wrong_section": 0, "wrong_document": 0.7}
    diag = {"shares": shares, "n": 100, "median_gold_len": 300, "median_chunk_len": 500, "wrongful_abstentions": 0}
    ps = rule_proposals(copy.deepcopy(base_cfg), diag, space)
    assert ps[0].patch == {"routing.enabled": True} and ps[0].source == "rule"
    assert all(set(p.patch) <= set(space) for p in ps)


def test_evaluator_is_train_only(ds):
    ev = TrainEvaluator(ds)
    assert {q.split for q in ev.ds.answerable + ev.ds.unanswerable} == {"train"}


def test_loop_logs_every_iteration_and_only_sees_train(tmp_path, base_cfg, ds):
    space = yaml.safe_load(open("configs/search_space.yaml"))
    cfg = copy.deepcopy(base_cfg)
    cfg["name"] = "baseline"
    import clausefinder.evaluate as E
    orig = E.evaluate_split
    seen = set()

    def spy(pipe, d, split, art_root="artifacts", fit_on_train=True):
        r = orig(pipe, d, split, str(tmp_path / "art"), fit_on_train)
        seen.update((x["split"]) for x in r["records"])
        return r

    import clausefinder.improve as I
    I.evaluate_split = spy
    try:
        res = run_loop(cfg, ds, LOOP, space, tmp_path / "exp", None, log=lambda *_: None)
    finally:
        I.evaluate_split = orig
    assert seen == {"train"}
    lines = [json.loads(l) for l in (tmp_path / "exp" / "log.jsonl").read_text().splitlines()]
    assert lines[0]["decision"] == "baseline" and len(lines) == 1 + LOOP["iterations"]
    for h in lines[1:]:
        assert {"proposer", "patch", "rationale", "decision", "reason", "metrics", "delta", "prob"} <= set(h)
        assert h["decision"] in ("accepted", "rejected")
    assert (tmp_path / "exp" / "log.md").exists()
    assert res["final_cfg"]["name"] == "final"
