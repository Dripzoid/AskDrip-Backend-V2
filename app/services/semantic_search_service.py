import numpy as np

from app.core.embedding_cache import cache


def _cosine_scores(matrix: np.ndarray, query_vec: np.ndarray) -> np.ndarray:
    """Compute dot/cosine similarity scores safely even if vectors are unnormalized."""
    q_norm = float(np.linalg.norm(query_vec))
    if q_norm == 0.0:
        return np.zeros(matrix.shape[0], dtype=np.float32)

    m_norms = np.linalg.norm(matrix, axis=1)
    safe_norms = np.where(m_norms == 0.0, 1.0, m_norms)
    return (matrix @ query_vec) / (safe_norms * q_norm)


def search_kb(
    route: str,
    query_embedding,
    top_k: int = 5,
):
    route_data = cache.kb_vectors.get(route)
    if not isinstance(route_data, dict):
        return []

    matrix = route_data.get("matrix")
    texts = route_data.get("texts") or []
    if matrix is None or getattr(matrix, "ndim", 0) != 2 or matrix.shape[0] == 0:
        return []

    query_vec = np.asarray(query_embedding, dtype=np.float32)
    if query_vec.ndim != 1 or query_vec.shape[0] != matrix.shape[1]:
        return []

    scores = _cosine_scores(matrix, query_vec)
    indices = np.argsort(scores)[::-1][:top_k]

    return [
        {
            "score": float(scores[i]),
            "text": texts[i],
        }
        for i in indices
        if i < len(texts)
    ]


def search_products(
    query_embedding,
    top_k: int = 10,
    min_score: float = 0.35,
):
    matrix = cache.product_matrix
    if matrix is None or getattr(matrix, "ndim", 0) != 2 or matrix.shape[0] == 0:
        return []

    query_vec = np.asarray(query_embedding, dtype=np.float32)
    if query_vec.ndim != 1 or query_vec.shape[0] != matrix.shape[1]:
        return []

    scores = _cosine_scores(matrix, query_vec)
    indices = np.argsort(scores)[::-1]

    results = []
    for i in indices:
        score = float(scores[i])
        if score < min_score:
            break

        product_id = cache.product_ids[i]
        product = cache.products.get(product_id)
        if not product:
            continue

        results.append(
            {
                **product,
                "semanticScore": score,
                "semanticDistance": 1.0 - score,
            }
        )
        if len(results) >= top_k:
            break

    return results
