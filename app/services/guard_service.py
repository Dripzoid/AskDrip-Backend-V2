import logging
import numpy as np

from app.core.embedding_cache import cache
from app.services.embedding_service import generate_embedding_async
from app.services.semantic_search_service import _cosine_scores

logger = logging.getLogger(__name__)

FASHION_THRESHOLD = 0.50


async def validate_fashion_prompt(
    prompt: str,
    *,
    query_embedding: list[float] | None = None,
) -> bool:
    """Async fashion-domain semantic guard using cached KB vectors."""
    try:
        route_data = cache.kb_vectors.get("/chat")
        if not isinstance(route_data, dict):
            return False

        matrix = route_data.get("matrix")
        if matrix is None or getattr(matrix, "ndim", 0) != 2 or matrix.shape[0] == 0:
            return False

        embedding = query_embedding if query_embedding is not None else await generate_embedding_async(prompt)
        if not embedding:
            return False

        query_vec = np.asarray(embedding, dtype=np.float32)
        if query_vec.ndim != 1 or query_vec.shape[0] != matrix.shape[1]:
            return False

        scores = _cosine_scores(matrix, query_vec)
        max_score = float(np.max(scores))
        logger.debug("Domain guard max_score=%.4f", max_score)
        return max_score >= FASHION_THRESHOLD
    except Exception as exc:
        logger.warning("Domain guard check failed: %s", type(exc).__name__)
        return False
