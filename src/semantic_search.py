import time
import numpy as np
from sentence_transformers import SentenceTransformer

from src.config import SEMANTIC_MODEL_NAME, TOP_K
from src.similarity import cosine_similarity_helper


class SemanticSearch:
    """Dense bi-encoder retriever using sentence-transformers."""

    def __init__(self, model_name: str = SEMANTIC_MODEL_NAME):
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)
        self.doc_embeddings: np.ndarray | None = None
        self.doc_ids: list[str] = []

    def index(self, doc_texts: list[str], doc_ids: list[str]) -> float:
        # Encode all documents and store their embeddings. Returns indexing time in seconds.
        
        self.doc_ids = doc_ids
        t0 = time.perf_counter()
        self.doc_embeddings = self.model.encode(
            doc_texts,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return time.perf_counter() - t0

    def search_full(self, query: str) -> tuple[list[dict], float]:
        # Retrieve ALL documents with scores (for hybrid fusion).

        if self.doc_embeddings is None:
            raise RuntimeError("Call index() before search()")

        t0 = time.perf_counter()
        query_emb = self.model.encode(
            [query],
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        scores = cosine_similarity_helper(query_emb, self.doc_embeddings)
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
        # Retrieve top-k documents for a query.
        
        results, latency = self.search_full(query)
        return results[:top_k], latency
