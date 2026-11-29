import numpy as np
import pytest
from sklearn.metrics.pairwise import cosine_similarity as sklearn_cosine_similarity

from src.data_loader import load_corpus, load_queries, get_doc_texts, get_doc_ids
from src.tfidf_search import TFIDFSearch
from src.improved_search import HybridSearch, _min_max_normalize
from src.similarity import cosine_similarity_helper


class _StubSemanticEngine:
    """Lightweight deterministic stub matching SemanticSearch.search_full()."""

    def __init__(self, ranking: list[tuple[str, float]]):
        self._ranking = ranking

    def search_full(self, query: str) -> tuple[list[dict], float]:
        results = [
            {"doc_id": doc_id, "score": score, "rank": idx + 1}
            for idx, (doc_id, score) in enumerate(self._ranking)
        ]
        return results, 0.001


class TestDataFiles:
    """Verify frozen SciFact dataset integrity."""

    def test_corpus_has_at_least_30_docs(self):
        corpus = load_corpus()
        assert len(corpus) == 30
        ids = get_doc_ids(corpus)
        assert len(set(ids)) == 30

    def test_queries_have_10_valid_entries(self):
        corpus_ids = set(get_doc_ids(load_corpus()))
        queries = load_queries()
        assert len(queries) == 10
        categories = {q["category"] for q in queries}
        assert categories == {"exact_keyword", "semantic_paraphrase", "terminology_ambiguous"}
        for q in queries:
            assert all(rid in corpus_ids for rid in q["relevant_doc_ids"])


class TestTFIDFSearch:
    """Tests for TF-IDF indexing and ranking."""

    def test_exact_keyword_ranks_first(self):
        docs = [
            "Cataract and trachoma cause blindness in Southern Sudan.",
            "MicroRNAs regulate gene expression in mammalian cells.",
            "EGFR targeted therapies treat lung and colorectal cancer.",
        ]
        ids = ["d1", "d2", "d3"]
        engine = TFIDFSearch()
        engine.index(docs, ids)

        results, latency = engine.search("trachoma blindness Southern Sudan", top_k=2)
        assert latency >= 0.0
        assert len(results) == 2
        assert results[0]["doc_id"] == "d1"
        assert results[0]["rank"] == 1
        assert results[0]["score"] > results[1]["score"]

    def test_zero_overlap_returns_zero_scores(self):
        engine = TFIDFSearch()
        engine.index(["Alpha beta gamma.", "Delta epsilon zeta."], ["d1", "d2"])
        results, _ = engine.search("completely unmatched vocabulary", top_k=2)
        assert all(r["score"] == 0.0 for r in results)


class TestHybridFusion:
    """Tests for normalization and hybrid fusion helpers."""

    def test_min_max_normalize_all_zeros(self):
        assert _min_max_normalize({"d1": 0.0, "d2": 0.0}) == {"d1": 0.0, "d2": 0.0}

    def test_rrf_excludes_zero_score_tfidf_docs(self):
        tfidf = TFIDFSearch()
        tfidf.index(["unrelated alpha", "unrelated beta"], ["d1", "d2"])
        sem = _StubSemanticEngine([("d2", 0.8), ("d1", 0.2)])

        hybrid = HybridSearch(tfidf, sem)
        results, _ = hybrid.search_rrf("missing words", top_k=2)
        # Only semantic ranks should contribute when TF-IDF scores are 0.0
        assert results[0]["doc_id"] == "d2"


class TestCosineSimilarityScratch:
    """Verify from-scratch cosine similarity matches sklearn and handles edge cases."""

    def test_dense_unnormalized_vectors(self):
        q = np.array([[2.0, 0.0, 0.0]])
        docs = np.array([
            [5.0, 0.0, 0.0],    # parallel -> 1.0
            [0.0, 3.0, 0.0],    # orthogonal -> 0.0
            [-4.0, 0.0, 0.0],   # opposite -> -1.0
            [1.0, 1.0, 0.0],    # 45 deg -> 1/sqrt(2)
        ])
        scores = cosine_similarity_helper(q, docs)
        expected = sklearn_cosine_similarity(q, docs).flatten()
        assert np.allclose(scores, expected, atol=1e-9)

    def test_zero_vector_returns_zero_not_nan(self):
        q_zero = np.array([[0.0, 0.0, 0.0]])
        docs = np.array([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]])
        scores = cosine_similarity_helper(q_zero, docs)
        assert not np.isnan(scores).any()
        assert np.allclose(scores, [0.0, 0.0])

    def test_sparse_tfidf_matches_sklearn(self):
        engine = TFIDFSearch()
        engine.index([
            "Cataract and trachoma cause blindness.",
            "MicroRNAs regulate gene expression.",
            "Mitochondria control cellular apoptosis.",
        ], ["d1", "d2", "d3"])
        q_vec = engine.vectorizer.transform(["trachoma blindness"])
        ours = cosine_similarity_helper(q_vec, engine.doc_matrix)
        theirs = sklearn_cosine_similarity(q_vec, engine.doc_matrix).flatten()
        assert np.allclose(ours, theirs, atol=1e-9)
