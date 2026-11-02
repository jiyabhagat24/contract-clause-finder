import copy

from clausefinder.config import apply_patch, canonical, config_hash
from clausefinder.pipeline import Pipeline


def _pipe(base_cfg, ds, **patch):
    return Pipeline(apply_patch(copy.deepcopy(base_cfg), patch), ds.docs)


def test_hits_are_exact_slices_with_ranks(base_cfg, ds):
    p = _pipe(base_cfg, ds)
    out = p.rank(ds.answerable[0].text, 5)
    assert 1 <= len(out.hits) <= 5
    for i, h in enumerate(out.hits, 1):
        assert h.rank == i and ds.docs[h.doc_id][h.start:h.end] == h.text


def test_routing_puts_the_named_contract_first(base_cfg, ds):
    scoped = [q for q in ds.answerable if q.text.startswith("Consider")][:25]
    plain = _pipe(base_cfg, ds, **{"query.strip_scope": True})
    routed = _pipe(base_cfg, ds, **{"query.strip_scope": True, "routing.enabled": True, "routing.weight": 1.0})
    hit = lambda p: sum(p.rank(q.text, 1).hits[0].doc_id == q.spans[0].doc_id for q in scoped)
    assert hit(routed) > hit(plain)


def test_dedupe_removes_overlapping_hits(base_cfg, ds):
    q = ds.answerable[3].text
    p = _pipe(base_cfg, ds, **{"chunk.overlap": 250, "post.dedupe": True, "post.max_overlap": 0.3})
    hits = p.rank(q, 5).hits
    for i, a in enumerate(hits):
        for b in hits[:i]:
            if a.doc_id == b.doc_id:
                ov = max(0, min(a.end, b.end) - max(a.start, b.start))
                assert ov / (a.end - a.start) <= 0.3 + 1e-9


def test_abstention_threshold_controls_output(base_cfg, ds):
    p = _pipe(base_cfg, ds)
    q = ds.answerable[0].text
    p.threshold = None
    assert not p.search(q).abstained
    p.threshold = 1e9
    r = p.search(q)
    assert r.abstained and r.reason == "no_relevant_passage" and r.hits == []


def test_contract_not_found_abstention(base_cfg, ds):
    p = _pipe(base_cfg, ds, **{"routing.enabled": True, "routing.abstain_below": 0.3, "query.strip_scope": True})
    r = p.search("Consider the Master Production Agreement between Zorblax Interstellar Media Ltd and Quillfeather Broadcasting Pvt Ltd; when does the exclusivity period end?")
    assert r.abstained and r.reason == "contract_not_found"
    known = next(q for q in ds.answerable if q.text.startswith("Consider"))
    assert not p.search(known.text).abstained


def test_features_exposed_for_all_confidence_choices(base_cfg, ds):
    out = _pipe(base_cfg, ds).rank("Is there a non-compete?")
    assert set(out.features) == {"raw_top", "norm_top", "z_top"}


def test_config_hash_ignores_unused_parameters_and_name(base_cfg):
    a = copy.deepcopy(base_cfg)
    b = apply_patch(a, {"chunk.max_chars": 999, "chunk.min_chars": 7, "name": "other"})  # unused for strategy=fixed
    assert config_hash(a) == config_hash(b)
    c = apply_patch(a, {"chunk.size": 800})
    assert config_hash(a) != config_hash(c)
    assert "max_chars" not in canonical(a)["chunk"]
