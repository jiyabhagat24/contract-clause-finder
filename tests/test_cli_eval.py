import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from clausefinder.evaluate import evaluate_split
from clausefinder.pipeline import Pipeline

REPO = Path(__file__).resolve().parents[1]


def test_test_split_requires_a_threshold_fitted_on_train(tmp_path, base_cfg, ds):
    pipe = Pipeline(base_cfg, ds.docs)
    with pytest.raises(RuntimeError, match="Evaluate train first"):
        evaluate_split(pipe, ds, "test", art_root=str(tmp_path))
    evaluate_split(pipe, ds, "train", art_root=str(tmp_path))
    res = evaluate_split(pipe, ds, "test", art_root=str(tmp_path))
    assert {r["split"] for r in res["records"]} == {"test"}


def test_summary_has_both_abstention_directions(tmp_path, base_cfg, ds):
    res = evaluate_split(Pipeline(base_cfg, ds.docs), ds, "train", art_root=str(tmp_path))
    s = res["summary"]
    assert 0 <= s["wrongful_abstention_rate"] <= 1 and 0 <= s["correct_abstention_rate"] <= 1
    assert s["n_answerable"] > 50 and s["n_unanswerable"] > 10
    assert all(f"recall@{k}" in s for k in base_cfg["eval"]["ks"])
    assert s["recall@10"] >= s["recall@1"]  # more results can only cover more characters


def test_cli_search_end_to_end(tmp_path, synth_root):
    cfg = yaml.safe_load((REPO / "configs" / "baseline.yaml").read_text())
    cfg["data"]["root"] = str(synth_root)
    cfg["data"]["unanswerable"] = str(REPO / "eval_sets" / "unanswerable.json")
    p = tmp_path / "cfg.yaml"
    p.write_text(yaml.safe_dump(cfg))
    env = {**os.environ, "PYTHONPATH": str(REPO)}
    run = lambda q: subprocess.run([sys.executable, "-m", "clausefinder", "search", q, "--config", str(p), "--json"],
                                   capture_output=True, text=True, cwd=tmp_path, env=env)
    r = run("Does the agreement grant exclusive rights to one party?")
    assert r.returncode == 0, r.stderr
    d = json.loads(r.stdout)
    assert not d["abstained"] and d["results"][0]["end"] > d["results"][0]["start"] and "doc" in d["results"][0]
    r2 = run("What is the weather forecast for Mumbai tomorrow?")
    assert r2.returncode == 0 and json.loads(r2.stdout)["abstained"]
