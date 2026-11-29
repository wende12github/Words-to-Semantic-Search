import time
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from src.config import TOP_K
from src.similarity import cosine_similarity_helper


class TFIDFSearch:
    """TF-IDF + cosine similarity retriever."""

    def __init__(self):
        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 1),
            sublinear_tf=True,
            norm="l2",
        )
        self.doc_matrix = None
        self.doc_ids: list[str] = []

    def index(self, doc_texts: list[str], doc_ids: list[str]) -> float:
        # Fit the TF-IDF vectorizer on the document corpus.

        self.doc_ids = doc_ids
        t0 = time.perf_counter()
        self.doc_matrix = self.vectorizer.fit_transform(doc_texts)
        return time.perf_counter() - t0

    def search_full(self, query: str) -> tuple[list[dict], float]:
        # Retrieve ALL documents with scores (for hybrid fusion).
        # Returns (list of {doc_id, score, rank}, latency_seconds).

        if self.doc_matrix is None:
            raise RuntimeError("Call index() before search()")

        t0 = time.perf_counter()
        q_vec = self.vectorizer.transform([query])
        scores = cosine_similarity_helper(q_vec, self.doc_matrix)
        latency = time.perf_counter() - t0

        ranked_indices = np.argsort(-scores)
        results = [
            {
                "doc_id": self.doc_ids[idx],
                "score": float(scores[idx]),
                "rank": rank_0 + 1,
            }
            for rank_0, idx in enumerate(ranked_indices)
        ]
        return results, latency

    def search(self, query: str, top_k: int = TOP_K) -> tuple[list[dict], float]:

        results, latency = self.search_full(query)
        return results[:top_k], latency
