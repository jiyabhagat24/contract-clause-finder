"""Download only what is needed from the LegalBench-RAG mirror (benchmarks/cuad.json + corpus/cuad/).

    python scripts/download_data.py            # -> ./data/
Needs `pip install huggingface_hub`. (Offline? Download those two paths manually from
huggingface.co/datasets/awinml/legalbench-rag into ./data/ keeping the folder layout.)
"""
import argparse
from pathlib import Path

from huggingface_hub import snapshot_download

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="data")
a = ap.parse_args()
p = snapshot_download(repo_id="awinml/legalbench-rag", repo_type="dataset", local_dir=a.out,
                      allow_patterns=["benchmarks/cuad.json", "corpus/cuad/*"])
print("downloaded to", Path(p).resolve())
