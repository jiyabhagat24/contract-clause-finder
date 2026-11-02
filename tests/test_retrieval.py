import numpy as np

from clausefinder.lexicon import expand_terms
from clausefinder.retrieval import BM25, LSA, Hybrid, TfIdf
from clausefinder.textproc import Analyzer, split_query, stem

DOCS = [
    "The licensee may sublicense the licensed content to third party platforms with consent.",
    "This agreement is governed by the laws of the State of Delaware.",
    "Payment shall be made within thirty days of receipt of invoice.",
    "Either party may terminate this agreement for convenience on ninety days written notice.",
    "Each party shall keep the other party's confidential information secret.",
]


def test_bm25_ranks_the_matching_passage_first_and_score_below_scale():
    b = BM25(Analyzer(), 1.5, 0.75).fit(DOCS)
    q = "can the licensee sublicense content to a third party platform"
    s = b.score(q)
    assert int(np.argmax(s)) == 0
    assert s.max() <= b.scale(q) + 1e-6


def test_bm25_unknown_terms_score_zero_but_lower_confidence_via_scale():
    b = BM25(Analyzer()).fit(DOCS)
    assert b.score("zzzz qqqq").sum() == 0 and b.scale("zzzz qqqq") > 0
    # a query whose terms all match is more "confident" than the same query plus unknown names
    q = "terminate agreement convenience"
    assert b.score(q).max() / b.scale(q) > b.score(q + " zorblax quillfeather").max() / b.scale(q + " zorblax quillfeather")


def test_stemming_conflates_license_forms():
    assert stem("licenses") == stem("licensed") == stem("licensing") == stem("license")
    a = Analyzer(stem_words=True)
    assert a("Sublicensing licenses") == [stem("sublicensing"), stem("licenses")]


def test_legal_negations_are_not_stop_words():
    assert "not" in Analyzer()("shall not compete")


def test_bigrams_added():
    assert "governing_law" in Analyzer(ngram=2)("governing law")


def test_tfidf_and_lsa_rank_relevant_passage_first():
    for r in (TfIdf(Analyzer()).fit(DOCS), LSA(Analyzer(), 3).fit(DOCS)):
        assert int(np.argmax(r.score("terminate agreement for convenience with notice"))) == 3


def test_hybrid_rrf_and_weighted_are_deterministic_and_favour_agreement():
    parts = lambda: [BM25(Analyzer()), TfIdf(Analyzer())]
    for method in ("rrf", "weighted"):
        h = Hybrid(parts(), method).fit(DOCS)
        s1, comps = h.score_all("laws of Delaware govern")
        s2, _ = h.score_all("laws of Delaware govern")
        assert np.allclose(s1, s2) and len(comps) == 2 and int(np.argmax(s1)) == 1


def test_split_query_scope_and_question():
    scope, q = split_query("Consider the Software License Agreement between A and B; Is there a non-compete?")
    assert scope.startswith("Consider the Software License") and q == "Is there a non-compete?"
    assert split_query("Who owns the IP?") == ("", "Who owns the IP?")


def test_lexicon_expands_only_matching_topics():
    assert "exclusively" in expand_terms("Is there an exclusivity clause?")
    assert expand_terms("What is the weather?") == ""
