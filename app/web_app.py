"""Web app (standard library only, no extra dependencies):

    python app/web_app.py [--config configs/final.yaml] [--port 8000]

then open http://localhost:8000. The page asks a question about the indexed contracts and shows
ranked clauses with source contract and character offsets, or says plainly that nothing answers it.
In Evaluation mode it can also overlay the expert answer for TRAIN benchmark queries. Test
queries are never offered here.
"""
import argparse
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from clausefinder.data import real_scopes  # noqa: E402
from clausefinder.metrics import char_precision_recall  # noqa: E402
from clausefinder.service import REASONS, highlight_html, load_pipeline  # noqa: E402

WEB = Path(__file__).resolve().parent / "web"
CONFIGS = [p for p in sorted((ROOT / "configs").glob("*.yaml")) if p.stem not in ("loop", "search_space")]

_cache: dict = {}
_lock = threading.Lock()


def get(cfg_name: str):
    """Load (and cache) the pipeline for configs/<cfg_name>.yaml."""
    with _lock:
        if cfg_name not in _cache:
            path = ROOT / "configs" / f"{cfg_name}.yaml"
            _cache[cfg_name] = load_pipeline(str(path), art_root=str(ROOT / "artifacts"))
        return _cache[cfg_name]


def examples_for(ds) -> list[dict]:
    """A few TRAIN queries (never test) for demos."""
    train_ans, train_un = ds.split("train")
    out = [{"text": q.text, "answerable": True} for q in train_ans[:25]]
    out += [{"text": q.text, "answerable": False} for q in train_un[:8]]
    return out


def meta(cfg_name: str) -> dict:
    pipe, ds, info = get(cfg_name)
    return {"configs": [p.stem for p in CONFIGS], "config": cfg_name, "contracts": len(ds.docs),
            "passages": len(pipe.chunks), "threshold": info["threshold"], "feature": pipe.cfg["abstain"]["feature"],
            "examples": examples_for(ds), "scopes": real_scopes(ds.answerable)}


def search(body: dict) -> dict:
    cfg_name = body.get("config", "final")
    query = (body.get("query") or "").strip()
    k = max(1, min(int(body.get("k", 5)), 10))
    ctx = max(0, min(int(body.get("context", 400)), 1500))
    if not query:
        return {"error": "Type a question first."}
    pipe, ds, _ = get(cfg_name)
    res = pipe.search(query, k)
    gold = None
    if body.get("eval_mode"):  # only TRAIN queries can be matched
        train_ans, train_un = ds.split("train")
        gold = next((q for q in train_ans + train_un if q.text == query), None)
    out = {"scope": res.scope, "abstained": res.abstained, "confidence": res.confidence, "threshold": res.threshold,
           "reason": REASONS.get(res.reason, res.reason) if res.reason else "", "hits": [], "eval": None}
    if gold is not None:
        out["eval"] = {"answerable": gold.answerable}
        if gold.answerable and not res.abstained:
            g = [(s.doc_id, s.start, s.end) for s in gold.spans]
            p, r = char_precision_recall([(h.doc_id, h.start, h.end) for h in res.hits], g)
            out["eval"].update(precision=p, recall=r)
    for h in res.hits if not res.abstained else []:
        item = {"rank": h.rank, "doc": h.doc_id, "start": h.start, "end": h.end, "score": h.score,
                "html": highlight_html(ds.docs[h.doc_id], h.start, h.end, ctx)}
        if gold is not None and gold.answerable:
            item["overlaps_gold"] = any(s.doc_id == h.doc_id and min(h.end, s.end) > max(h.start, s.start) for s in gold.spans)
        out["hits"].append(item)
    return out


class Handler(BaseHTTPRequestHandler):
    def _send(self, code: int, body: bytes, ctype: str):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code: int, obj):
        self._send(code, json.dumps(obj).encode("utf-8"), "application/json; charset=utf-8")

    def do_GET(self):
        path, _, qs = self.path.partition("?")
        if path in ("/", "/index.html"):
            self._send(200, (WEB / "index.html").read_bytes(), "text/html; charset=utf-8")
        elif path == "/api/meta":
            name = dict(p.split("=", 1) for p in qs.split("&") if "=" in p).get("config", self.server.default_config)
            if name not in [p.stem for p in CONFIGS]:
                return self._json(400, {"error": "unknown config"})
            self._json(200, meta(name))
        else:
            self._send(404, b"not found", "text/plain")

    def do_POST(self):
        if self.path != "/api/search":
            return self._send(404, b"not found", "text/plain")
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            if body.get("config", "final") not in [p.stem for p in CONFIGS]:
                return self._json(400, {"error": "unknown config"})
            self._json(200, search(body))
        except Exception as e:  # keep the server alive; show the error in the page
            self._json(500, {"error": f"{type(e).__name__}: {e}"})

    def log_message(self, fmt, *args):  # quiet
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/final.yaml")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="127.0.0.1")
    a = ap.parse_args()
    default = Path(a.config).stem
    print(f"Indexing contracts with '{default}' configuration (first start takes a moment)…")
    get(default)
    srv = ThreadingHTTPServer((a.host, a.port), Handler)
    srv.default_config = default
    print(f"Ready: http://{a.host}:{a.port}   (Ctrl+C to stop)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
