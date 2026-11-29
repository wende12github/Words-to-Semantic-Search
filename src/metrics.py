# Evaluation metrics: Hit Rate@k and MRR@k.

def hit_at_k(retrieved_doc_ids: list[str], relevant_doc_ids: list[str], k: int = 3) -> int:
    # Returns 1 if at least one relevant document is in the top-k retrieved, else 0.

    top_k = retrieved_doc_ids[:k]
    relevant_set = set(relevant_doc_ids)
    return 1 if relevant_set.intersection(top_k) else 0


def reciprocal_rank_at_k(retrieved_doc_ids: list[str], relevant_doc_ids: list[str], k: int = 3) -> float:
    # Returns 1/r where r is the rank (1-indexed) of the first relevant document in top-k, or 0.0 if no relevant document is found in top-k.

    relevant_set = set(relevant_doc_ids)
    for i, doc_id in enumerate(retrieved_doc_ids[:k]):
        if doc_id in relevant_set:
            return 1.0 / (i + 1)
    return 0.0


def hit_rate_at_k(
    all_retrieved: list[list[str]],
    all_relevant: list[list[str]],
    k: int = 3,
) -> float:
    # Compute Hit Rate@k across all queries.

    # Returns the fraction of queries with at least one relevant doc in top-k.

    if not all_retrieved:
        return 0.0
    hits = sum(
        hit_at_k(ret, rel, k)
        for ret, rel in zip(all_retrieved, all_relevant)
    )
    return hits / len(all_retrieved)


def mrr_at_k(
    all_retrieved: list[list[str]],
    all_relevant: list[list[str]],
    k: int = 3,
) -> float:
    """Compute Mean Reciprocal Rank@k across all queries."""
    if not all_retrieved:
        return 0.0
    
    total_rr = sum(
        reciprocal_rank_at_k(ret, rel, k)
        for ret, rel in zip(all_retrieved, all_relevant)
    )
    return total_rr / len(all_retrieved)
