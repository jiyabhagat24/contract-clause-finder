import copy
from pathlib import Path

import pytest

from clausefinder.config import DEFAULTS, deep_merge
from clausefinder.data import load_dataset
from clausefinder.synth import generate

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def synth_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("synth")
    generate(root, n_docs=60, seed=7)
    return root


@pytest.fixture(scope="session")
def base_cfg(synth_root):
    return deep_merge(DEFAULTS, {"name": "t", "data": {"root": str(synth_root), "unanswerable": str(REPO / "eval_sets" / "unanswerable.json")}})


@pytest.fixture(scope="session")
def ds(base_cfg):
    return load_dataset(copy.deepcopy(base_cfg))
