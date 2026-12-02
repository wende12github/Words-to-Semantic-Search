import numpy as np
from scipy import sparse


def cosine_similarity_helper(query_vec, doc_matrix) -> np.ndarray:
    """Compute cosine similarity from scratch: (q · d) / (||q||_2 * ||d||_2).

    Supports both SciPy sparse matrices (TF-IDF) and dense NumPy arrays
    (Sentence Transformers), returning 0.0 when either norm is zero.
    """
    # # Dot product
    # dot_product = sum(a * b for a, b in zip(vec1, vec2))

    # # Magnitudes
    # magnitude1 = math.sqrt(sum(a * a for a in vec1))
    # magnitude2 = math.sqrt(sum(b * b for b in vec2))

    # if magnitude1 == 0 or magnitude2 == 0:
    #     return 0.0

    # return dot_product / (magnitude1 * magnitude2)
    
    if sparse.issparse(doc_matrix) or sparse.issparse(query_vec):
        q = query_vec if sparse.issparse(query_vec) else sparse.csr_matrix(query_vec)
        docs = doc_matrix if sparse.issparse(doc_matrix) else sparse.csr_matrix(doc_matrix)

        # Dot product: (1, D) @ (D, N) -> (1, N) -> (N,)
        dot_products = (q @ docs.T).toarray().ravel()
        # dot_products = q.dot(docs.T).toarray().ravel()

        # Euclidean (L2) norms: sqrt(sum(x^2))
        q_norm = float(np.sqrt(q.multiply(q).sum()))
        doc_norms = np.sqrt(np.asarray(docs.multiply(docs).sum(axis=1)).ravel())
    else:
        q = np.asarray(query_vec, dtype=np.float64).ravel()
        docs = np.asarray(doc_matrix, dtype=np.float64)

        # Dot product: sum_j (docs[i, j] * q[j]) for each document i
        dot_products = docs @ q
        # dot_products = docs.dot(q)

        # Euclidean (L2) norms: sqrt(sum_j x_j^2)
        q_norm = float(np.sqrt(np.sum(q ** 2)))
        doc_norms = np.sqrt(np.sum(docs ** 2, axis=1))

    # Safe division: return 0.0 wherever ||q|| * ||d|| == 0 (avoids 0/0 -> NaN)
    # if q_norm == 0.0:
    #     return np.zeros(len(dot_products), dtype=np.float64)

    # result = [
    #     float(dot) / (q_norm * float(d_norm)) if d_norm > 0.0 else 0.0
    #     for dot, d_norm in zip(dot_products, doc_norms)
    # ]
    # return np.array(result, dtype=np.float64)
    denom = q_norm * doc_norms
    return np.divide(
        dot_products,
        denom,
        out=np.zeros_like(dot_products, dtype=np.float64),
        where=denom > 0.0,
    )
