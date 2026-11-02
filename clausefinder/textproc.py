"""Tokenisation, a deliberately crude stemmer, and query splitting."""
from __future__ import annotations

import re

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

_TOK = re.compile(r"[a-z0-9]+(?:[-'][a-z0-9]+)*")

# Words that are stop words in general English but carry meaning in contracts.
_LEGAL_KEEP = {"not", "no", "nor", "without", "except", "unless", "any", "all", "may", "shall", "must", "cannot"}
STOP = frozenset(ENGLISH_STOP_WORDS) - _LEGAL_KEEP

_SUFFIXES = ("ization", "ations", "ation", "ments", "ment", "ness", "ings", "ing", "ely", "ly", "ed", "es", "s")


def stem(w: str) -> str:
    """Tiny suffix stripper (no external stemmer is installed). Good enough to conflate
    license/licenses/licensed/licensing; not linguistically correct."""
    if len(w) <= 3:
        return w
    if w.endswith("ies") and len(w) > 4:
        return w[:-3] + "y"
    for suf in _SUFFIXES:
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            w = w[: -len(suf)]
            break
    if w.endswith("e") and len(w) > 4:
        w = w[:-1]
    return w


class Analyzer:
    def __init__(self, stem_words: bool = False, stopwords: bool = True, ngram: int = 1):
        self.stem_words, self.stopwords, self.ngram = stem_words, stopwords, ngram

    def __call__(self, text: str) -> list[str]:
        toks = _TOK.findall(text.lower())
        if self.stopwords:
            toks = [t for t in toks if t not in STOP]
        if self.stem_words:
            toks = [stem(t) for t in toks]
        if self.ngram >= 2:
            toks = toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:])]
        return toks


def analyzer_from_cfg(cfg: dict) -> Analyzer:
    t = cfg["text"]
    return Analyzer(t["stem"], t["stopwords"], t["ngram"])


_SCOPE_1 = re.compile(r"^\s*(consider\b[^;]*);\s*(.+)$", re.I | re.S)
_SCOPE_2 = re.compile(r"^\s*([^;]*\b(?:agreement|contract)\b[^;]*);\s*(.+)$", re.I | re.S)


def split_query(q: str) -> tuple[str, str]:
    """"Consider the X Agreement between A and B; does it ...?" -> (scope, question).
    Queries without a scope return ("", query)."""
    for rx in (_SCOPE_1, _SCOPE_2):
        m = rx.match(q)
        if m:
            return m.group(1).strip(), m.group(2).strip()
    return "", q.strip()
