import time
from collections import defaultdict

from src.config import RRF_K, HYBRID_ALPHA, TOP_K
from src.tfidf_search import TFIDFSearch
from src.semantic_search import SemanticSearch


class HybridSearch:
    """Combines TF-IDF (sparse) and Semantic Search (dense) via score/rank fusion."""

    def __init__(self, tfidf_engine: TFIDFSearch, semantic_engine: SemanticSearch):
        self.tfidf = tfidf_engine
        self.semantic = semantic_engine

    # Method A: Reciprocal Rank Fusion

    def search_rrf(self, query: str, top_k: int = TOP_K, rrf_k: int = RRF_K) -> tuple[list[dict], float]:
        """Hybrid retrieval using Reciprocal Rank Fusion.

        RRF score(d) = 1/(k + rank_tfidf(d)) + 1/(k + rank_sem(d))

        Documents with TF-IDF score == 0.0 are excluded from the lexical
        rank contribution to avoid spurious tie-broken ranks inflating RRF.

        Returns (list of {doc_id, score, rank}, latency_seconds).
        """
        t0 = time.perf_counter()

        tfidf_results, _ = self.tfidf.search_full(query)
        sem_results, _ = self.semantic.search_full(query)

        latency = time.perf_counter() - t0

        # Build rank maps
        rrf_scores: dict[str, float] = defaultdict(float)

        # Semantic component (always contributes)
        for r in sem_results:
            rrf_scores[r["doc_id"]] += 1.0 / (rrf_k + r["rank"])

        # Lexical component — skip docs with 0.0 TF-IDF score
        for r in tfidf_results:
            if r["score"] > 0.0:
                rrf_scores[r["doc_id"]] += 1.0 / (rrf_k + r["rank"])

        # Sort and return top-k
        sorted_docs = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
        results = []
        for rank_0, (doc_id, score) in enumerate(sorted_docs[:top_k]):
            results.append({
                "doc_id": doc_id,
                "score": round(score, 6),
                "rank": rank_0 + 1,
            })
        return results, latency

    # Method B: Min-Max Normalized Linear Score Fusion

    def search_linear(self, query: str, top_k: int = TOP_K, alpha: float = HYBRID_ALPHA) -> tuple[list[dict], float]:
        """Hybrid retrieval using min-max normalized linear score fusion.

        Score(d) = alpha * norm_sem(d) + (1 - alpha) * norm_tfidf(d)

        where norm(s) = (s - min) / (max - min + eps).

        Returns (list of {doc_id, score, rank}, latency_seconds).
        """
        t0 = time.perf_counter()

        tfidf_results, _ = self.tfidf.search_full(query)
        sem_results, _ = self.semantic.search_full(query)

        latency = time.perf_counter() - t0

        # Normalize TF-IDF scores
        tfidf_scores = {r["doc_id"]: r["score"] for r in tfidf_results}
        sem_scores = {r["doc_id"]: r["score"] for r in sem_results}

        norm_tfidf = _min_max_normalize(tfidf_scores)
        norm_sem = _min_max_normalize(sem_scores)

        # Fuse
        all_doc_ids = set(norm_tfidf.keys()) | set(norm_sem.keys())
        fused: dict[str, float] = {}
        for doc_id in all_doc_ids:
            s_sem = norm_sem.get(doc_id, 0.0)
            s_lex = norm_tfidf.get(doc_id, 0.0)
            fused[doc_id] = alpha * s_sem + (1.0 - alpha) * s_lex

        sorted_docs = sorted(fused.items(), key=lambda x: x[1], reverse=True)
        results = []
        for rank_0, (doc_id, score) in enumerate(sorted_docs[:top_k]):
            results.append({
                "doc_id": doc_id,
                "score": round(score, 6),
                "rank": rank_0 + 1,
            })
        return results, latency


def _min_max_normalize(scores: dict[str, float], eps: float = 1e-9) -> dict[str, float]:
    """Min-max normalize a dict of scores to [0, 1].

    If max == min (or max == 0), returns all zeros.
    """
    if not scores:
        return {}
    vals = list(scores.values())
    s_min = min(vals)
    s_max = max(vals)
    denom = s_max - s_min + eps
    if s_max == 0.0:
        return {k: 0.0 for k in scores}
    return {k: (v - s_min) / denom for k, v in scores.items()}
