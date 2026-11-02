import copy

import pytest

from clausefinder.chunking import atoms, build_chunks, chunk_fixed, pack


def _cfg(base_cfg, **chunk):
    c = copy.deepcopy(base_cfg)
    c["chunk"].update(chunk)
    return c


@pytest.mark.parametrize("chunk", [
    {"strategy": "fixed", "size": 300, "overlap": 0},
    {"strategy": "fixed", "size": 300, "overlap": 100},
    {"strategy": "sentences", "max_chars": 400, "min_chars": 80},
    {"strategy": "sentences", "max_chars": 400, "min_chars": 80, "overlap_sentences": 1},
    {"strategy": "clause", "max_chars": 500, "min_chars": 100},
    {"strategy": "clause", "max_chars": 300, "min_chars": 60, "overlap_sentences": 1},
])
def test_every_chunk_is_an_exact_slice_of_its_document(ds, base_cfg, chunk):
    chunks = build_chunks(ds.docs, _cfg(base_cfg, **chunk))
    assert chunks
    for c in chunks:
        assert ds.docs[c.doc_id][c.start:c.end] == c.text
        assert c.end > c.start


@pytest.mark.parametrize("strategy", ["fixed", "sentences", "clause"])
def test_chunks_cover_all_non_whitespace_text(ds, base_cfg, strategy):
    chunks = build_chunks(ds.docs, _cfg(base_cfg, strategy=strategy, size=400, overlap=0, max_chars=400, min_chars=60))
    for doc_id, text in list(ds.docs.items())[:5]:
        covered = bytearray(len(text))
        for c in chunks:
            if c.doc_id == doc_id:
                covered[c.start:c.end] = b"\x01" * (c.end - c.start)
        missing = [i for i, ch in enumerate(text) if not ch.isspace() and not covered[i]]
        assert not missing, f"{strategy}: {len(missing)} uncovered characters in {doc_id}"


def test_fixed_windows_respect_size_and_overlap():
    spans = chunk_fixed("x" * 1000, 300, 100)
    assert spans[0] == (0, 300) and spans[1][0] == 200
    assert all(e - s <= 300 for s, e in spans)


def test_pack_never_exceeds_max_unless_single_atom_and_merges_tiny_tail():
    text = "Alpha one. Beta two. Gamma three. Delta four. E."
    out = pack(atoms(text), 25, 10)
    assert all(e - s <= 25 + 10 for s, e in out)  # tiny tail may be merged into previous chunk
    assert out[-1][1] == len(text)


def test_clause_chunker_splits_on_headings(ds, base_cfg):
    doc_id, text = next(iter(ds.docs.items()))
    chunks = [c for c in build_chunks({doc_id: text}, _cfg(base_cfg, strategy="clause", max_chars=1500, min_chars=20)) if c.doc_id == doc_id]
    assert len(chunks) >= 3
    assert any(c.ctx and "|" in c.ctx for c in chunks)


def test_clause_chunker_falls_back_when_no_headings(base_cfg):
    docs = {"cuad/x.txt": "This is just prose without headings. " * 80}
    chunks = build_chunks(docs, _cfg(base_cfg, strategy="clause", max_chars=300, min_chars=50))
    assert len(chunks) > 3 and all(len(c.text) <= 360 for c in chunks)
