"""Offline end-to-end check on SYNTHETIC data (make smoke). Exercises: loop -> train eval -> test eval
-> CLI search -> report. Everything runs in a temp directory so the repo's results/ and experiments/
are untouched. The numbers it prints are meaningless: never report them."""
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
SYN = REPO / "data_synth"
assert SYN.exists(), "run: python -m clausefinder.synth --out data_synth"

tmp = Path(tempfile.mkdtemp(prefix="clausefinder_smoke_"))
shutil.copytree(REPO / "configs", tmp / "configs")
shutil.copytree(REPO / "eval_sets", tmp / "eval_sets")
b = yaml.safe_load((tmp / "configs" / "baseline.yaml").read_text())
b["data"]["root"] = str(SYN)
(tmp / "configs" / "baseline.yaml").write_text(yaml.safe_dump(b))
env = {**os.environ, "PYTHONPATH": str(REPO)}


def run(*args):
    print("\n$ python -m", *args)
    r = subprocess.run([sys.executable, "-m", *args], cwd=tmp, env=env, capture_output=True, text=True)
    print(r.stdout[-1800:])
    if r.returncode:
        print(r.stderr[-2500:])
        sys.exit(f"FAILED: {' '.join(args)}")
    return r.stdout


run("clausefinder.improve", "--baseline", "configs/baseline.yaml", "--iterations", "8")
run("clausefinder.evaluate", "--config", "configs/baseline.yaml", "--split", "test")
run("clausefinder.evaluate", "--config", "configs/final.yaml", "--split", "test")
out = run("clausefinder", "search", "Does the contract grant exclusive rights to one party?", "--config", "configs/final.yaml", "-k", "2", "--width", "160")
assert "chars" in out
out = run("clausefinder", "search", "How do I make a vegetarian lasagna?", "--config", "configs/final.yaml")
assert "NO ANSWER" in out, out
run("clausefinder.report")
text = (tmp / "REPORT.md").read_text()
assert "## 5. Results" in text and "baseline / test" in text
print(f"\nSMOKE OK. Artifacts in {tmp}")
