"""Retrievers. All share: fit(texts), score(query) -> per-chunk scores, scale(query) -> the
largest score a perfect match could get (used to normalise confidence across queries)."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.preprocessing import normalize


class BM25:
    """Okapi BM25 implemented on a sparse matrix (no external BM25 package)."""

    name = "bm25"

    def __init__(self, analyzer, k1: float = 1.5, b: float = 0.75):
        self.analyzer, self.k1, self.b = analyzer, k1, b

    def fit(self, texts: list[str]):
        self.cv = CountVectorizer(analyzer=self.analyzer, dtype=np.float32)
        X = self.cv.fit_transform(texts).tocsr()
        n_docs = X.shape[0]
        dl = np.asarray(X.sum(axis=1)).ravel()
        avgdl = max(float(dl.mean()), 1e-9)
        df = np.asarray((X > 0).sum(axis=0)).ravel()
        self.idf = np.log(1.0 + (n_docs - df + 0.5) / (df + 0.5)).astype(np.float32)
        coo = X.tocoo()
        denom = coo.data + self.k1 * (1.0 - self.b + self.b * dl[coo.row] / avgdl)
        w = self.idf[coo.col] * coo.data * (self.k1 + 1.0) / denom
        self.W = sparse.csr_matrix((w, (coo.row, coo.col)), shape=X.shape).tocsc()
        self.vocab = self.cv.vocabulary_
        self.n = n_docs
        return self

    def _ids(self, query: str) -> list[int]:
        return sorted({self.vocab[t] for t in self.analyzer(query) if t in self.vocab})

    def score(self, query: str) -> np.ndarray:
        ids = self._ids(query)
        if not ids:
            return np.zeros(self.n, dtype=np.float32)
        return np.asarray(self.W[:, ids].sum(axis=1)).ravel()

    def scale(self, query: str) -> float:
        """Best attainable score for this query: every query term matching with maximal weight.
        Terms the corpus has never seen count at the rarest possible idf, so a query full of unknown
        names (e.g. a contract that is not indexed) gets a large denominator and a low confidence."""
        toks = set(self.analyzer(query))
        known = sorted({self.vocab[t] for t in toks if t in self.vocab})
        n_oov = sum(1 for t in toks if t not in self.vocab)
        idf_oov = float(np.log(1.0 + (self.n + 0.5) / 0.5))
        return float((self.idf[known].sum() + n_oov * idf_oov) * (self.k1 + 1.0))


class TfIdf:
    name = "tfidf"

    def __init__(self, analyzer):
        self.analyzer = analyzer

    def fit(self, texts):
        self.vec = TfidfVectorizer(analyzer=self.analyzer, sublinear_tf=True, dtype=np.float32)
        self.X = self.vec.fit_transform(texts).tocsr()
        self.n = self.X.shape[0]
        return self

    def score(self, query):
        q = self.vec.transform([query])
        if q.nnz == 0:
            return np.zeros(self.n, dtype=np.float32)
        return np.asarray((self.X @ q.T).todense()).ravel()

    def scale(self, query):
        return 1.0


class LSA:
    """TF-IDF -> truncated SVD -> cosine. A cheap 'semantic' retriever that needs no model download."""

    name = "lsa"

    def __init__(self, analyzer, dim: int = 200):
        self.analyzer, self.dim = analyzer, dim

    def fit(self, texts):
        self.vec = TfidfVectorizer(analyzer=self.analyzer, sublinear_tf=True, dtype=np.float32)
        X = self.vec.fit_transform(texts)
        dim = max(2, min(self.dim, X.shape[1] - 1, X.shape[0] - 1))
        self.svd = TruncatedSVD(n_components=dim, random_state=0)
        self.Z = normalize(self.svd.fit_transform(X))
        self.n = X.shape[0]
        return self

    def score(self, query):
        q = self.vec.transform([query])
        if q.nnz == 0:
            return np.zeros(self.n, dtype=np.float32)
        z = normalize(self.svd.transform(q))
        return (self.Z @ z.T).ravel()

    def scale(self, query):
        return 1.0


class Dense:
    """Sentence-embedding retriever (optional; needs `pip install sentence-transformers`).
    Chunk embeddings are cached on disk so evaluation and the improvement loop are repeatable."""

    name = "dense"

    def __init__(self, model_name: str, query_prefix: str = "", cache_dir: str = "cache"):
        self.model_name, self.query_prefix, self.cache_dir = model_name, query_prefix, Path(cache_dir)

    def _model(self):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as e:  # pragma: no cover
            raise RuntimeError("dense retrieval needs sentence-transformers (pip install sentence-transformers)") from e
        if not hasattr(self, "_m"):
            self._m = SentenceTransformer(self.model_name)
        return self._m

    def fit(self, texts):
        key = hashlib.sha1((self.model_name + "\x00" + "\x00".join(texts)).encode("utf-8")).hexdigest()[:16]
        f = self.cache_dir / f"emb_{key}.npy"
        if f.exists():
            self.E = np.load(f)
        else:
            self.E = self._model().encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=True)
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            np.save(f, self.E)
        self.n = len(texts)
        return self

    def score(self, query):
        q = self._model().encode([self.query_prefix + query], normalize_embeddings=True)[0]
        return self.E @ q

    def scale(self, query):
        return 1.0


def has_dense() -> bool:
    try:
        import sentence_transformers  # noqa: F401
        return True
    except Exception:
        return False


class Hybrid:
    """Fuse several retrievers by reciprocal-rank fusion (rrf) or min-max weighted sum."""

    name = "hybrid"

    def __init__(self, parts: list, method: str = "rrf", weights=None, rrf_k: int = 60):
        self.parts, self.method, self.rrf_k = parts, method, rrf_k
        self.weights = list(weights) if weights else [1.0] * len(parts)
        self.weights = (self.weights + [1.0] * len(parts))[: len(parts)]

    def fit(self, texts):
        for p in self.parts:
            p.fit(texts)
        self.n = len(texts)
        return self

    def score_all(self, query):
        comps = [p.score(query) for p in self.parts]
        if self.method == "rrf":
            fused = np.zeros(self.n, dtype=np.float64)
            for w, s in zip(self.weights, comps):
                order = np.argsort(-s, kind="stable")
                ranks = np.empty(self.n, dtype=np.float64)
                ranks[order] = np.arange(1, self.n + 1)
                fused += w / (self.rrf_k + ranks)
            return fused, comps
        fused = np.zeros(self.n, dtype=np.float64)
        for w, s in zip(self.weights, comps):
            lo, hi = float(s.min()), float(s.max())
            fused += w * ((s - lo) / (hi - lo) if hi > lo else np.zeros_like(s))
        return fused, comps

    def score(self, query):
        return self.score_all(query)[0]

    def scale(self, query):
        return float(sum(self.weights))

    def component_scale(self, query, idx):
        return self.parts[idx].scale(query)


def score_all(retriever, query):
    """(fused scores, [component scores]) for any retriever."""
    if isinstance(retriever, Hybrid):
        return retriever.score_all(query)
    s = retriever.score(query)
    return s, [s]


def component_scale(retriever, query, idx):
    if isinstance(retriever, Hybrid):
        return retriever.component_scale(query, idx)
    return retriever.scale(query)


def make_base(name: str, cfg: dict, analyzer):
    r = cfg["retriever"]
    if name == "bm25":
        return BM25(analyzer, r["k1"], r["b"])
    if name == "tfidf":
        return TfIdf(analyzer)
    if name == "lsa":
        return LSA(analyzer, r["lsa_dim"])
    if name == "dense":
        return Dense(r["dense_model"], r["dense_query_prefix"])
    raise ValueError(f"unknown retriever {name!r}")


def make_retriever(cfg: dict, analyzer):
    r = cfg["retriever"]
    if r["type"] != "hybrid":
        return make_base(r["type"], cfg, analyzer)
    h = r["hybrid"]
    return Hybrid([make_base(n, cfg, analyzer) for n in h["components"]], h["method"], h["weights"], h["rrf_k"])
