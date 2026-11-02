"""Chunking strategies. Every chunk satisfies ``chunk.text == document[chunk.start:chunk.end]``,
so retrieved passages can be scored against ground-truth character offsets directly.

fixed      : fixed-size character windows (the baseline).
sentences  : sentence/paragraph atoms greedily packed up to ``max_chars``.
clause     : split at clause headings (ARTICLE / Section / numbered / ALL-CAPS lines), pack small
             clauses together, split large clauses by sentences. Falls back to ``sentences`` when a
             contract has too few recognisable headings (messy PDF-to-text output is common).
"""
from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Chunk:
    doc_id: str
    start: int
    end: int
    text: str
    ctx: str = ""  # "title | heading": only used if chunk.contextualize is on


_SENT_SPLIT = re.compile(r"(?<=[.;?!])\s+(?=[A-Z0-9(\"'“])|\n\s*\n")

_HEAD_PATTERNS = [
    r"(?:ARTICLE|Article|SECTION|Section)\s+[IVXLCDM\d]+[.:]?",
    r"\d{1,2}(?:\.\d{1,2}){0,3}\.?[ \t]+[A-Z][A-Za-z]",
    r"(?:EXHIBIT|Exhibit|SCHEDULE|Schedule|APPENDIX|Appendix)\s+[A-Z\d]+",
    r"[A-Z][A-Z \t,;&'’\-]{6,80}[ \t]*$",
]
_CLAUSE_START = re.compile(r"^([ \t]*)(?:" + "|".join(_HEAD_PATTERNS) + ")", re.M)


def _strip(text: str, s: int, e: int) -> tuple[int, int]:
    while s < e and text[s].isspace():
        s += 1
    while e > s and text[e - 1].isspace():
        e -= 1
    return s, e


def atoms(text: str, lo: int = 0, hi: int | None = None) -> list[tuple[int, int]]:
    hi = len(text) if hi is None else hi
    out, pos = [], lo
    for m in _SENT_SPLIT.finditer(text, lo, hi):
        if m.start() > pos:
            out.append(_strip(text, pos, m.start()))
        pos = m.end()
    if pos < hi:
        out.append(_strip(text, pos, hi))
    return [(s, e) for s, e in out if e > s]


def _hard_split(spans: list[tuple[int, int]], max_chars: int) -> list[tuple[int, int]]:
    out = []
    for s, e in spans:
        while e - s > max_chars:
            out.append((s, s + max_chars))
            s += max_chars
        out.append((s, e))
    return out


def pack(spans: list[tuple[int, int]], max_chars: int, min_chars: int, overlap_atoms: int = 0) -> list[tuple[int, int]]:
    spans = _hard_split(spans, max_chars)
    chunks: list[tuple[int, int]] = []
    i = 0
    while i < len(spans):
        s, j = spans[i][0], i
        while j < len(spans) and (j == i or spans[j][1] - s <= max_chars):
            j += 1
        chunks.append((s, spans[j - 1][1]))
        if j >= len(spans):
            break
        i = max(j - overlap_atoms, i + 1)
    if len(chunks) >= 2 and chunks[-1][1] - chunks[-1][0] < min_chars:
        s, _ = chunks[-2]
        chunks[-2:] = [(s, chunks[-1][1])]
    return chunks


def chunk_fixed(text: str, size: int, overlap: int) -> list[tuple[int, int]]:
    step = max(1, size - overlap)
    out = []
    for s in range(0, len(text), step):
        e = min(s + size, len(text))
        if text[s:e].strip():
            out.append((s, e))
        if e >= len(text):
            break
    return out


def _title(text: str) -> str:
    for line in text.split("\n"):
        if line.strip():
            return line.strip()[:120]
    return ""


def _heading(text: str, s: int, e: int) -> str:
    seg = text[s:e]
    first = seg.split("\n", 1)[0].strip()
    return first[:100]


def chunk_clauses(text: str, max_chars: int, min_chars: int, overlap_atoms: int):
    """Returns list of (start, end, heading)."""
    starts = [m.start() + len(m.group(1)) for m in _CLAUSE_START.finditer(text)]
    if len(starts) < 3:
        return [(s, e, "") for s, e in pack(atoms(text), max_chars, min_chars, overlap_atoms)]
    bounds = ([0] if starts[0] > 0 else []) + starts + [len(text)]
    segs = [(bounds[i], bounds[i + 1]) for i in range(len(bounds) - 1)]
    merged: list[tuple[int, int]] = []
    cur = None
    for s, e in segs:
        if cur is None:
            cur = (s, e)
        elif cur[1] - cur[0] < min_chars and e - cur[0] <= max_chars:
            cur = (cur[0], e)
        else:
            merged.append(cur)
            cur = (s, e)
    if cur is not None:
        merged.append(cur)
    out = []
    for s, e in merged:
        s, e = _strip(text, s, e)
        if e <= s:
            continue
        head = _heading(text, s, e)
        if e - s <= max_chars:
            out.append((s, e, head))
        else:
            for ps, pe in pack(atoms(text, s, e), max_chars, min_chars, overlap_atoms):
                out.append((ps, pe, head))
    return out


def build_chunks(docs: dict[str, str], cfg: dict) -> list[Chunk]:
    c = cfg["chunk"]
    out: list[Chunk] = []
    for doc_id in sorted(docs):
        text = docs[doc_id]
        title = _title(text)
        if c["strategy"] == "fixed":
            pieces = [(s, e, "") for s, e in chunk_fixed(text, c["size"], c["overlap"])]
        elif c["strategy"] == "sentences":
            pieces = [(s, e, "") for s, e in pack(atoms(text), c["max_chars"], c["min_chars"], c["overlap_sentences"])]
        elif c["strategy"] == "clause":
            pieces = chunk_clauses(text, c["max_chars"], c["min_chars"], c["overlap_sentences"])
        else:
            raise ValueError(f"unknown chunk strategy {c['strategy']!r}")
        for s, e, head in pieces:
            ctx = f"{title} | {head}" if head else title
            out.append(Chunk(doc_id, s, e, text[s:e], ctx))
    return out
