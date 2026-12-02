import logging

from app.core.config import settings
from app.services.embedding_service import generate_embedding_async
from app.services.semantic_search_service import search_kb

logger = logging.getLogger(__name__)


async def retrieve_context(
    query: str,
    route: str,
    top_k: int | None = None,
    *,
    query_embedding: list[float] | None = None,
) -> str:
    """Async RAG knowledge retrieval reusing precomputed embedding when available."""
    try:
        k = top_k if top_k is not None else settings.TOP_K_RESULTS
        embedding = query_embedding if query_embedding is not None else await generate_embedding_async(query)
        if not embedding:
            return ""

        results = search_kb(
            route=route,
            query_embedding=embedding,
            top_k=k,
        )
        return "\n".join(item["text"] for item in results if item.get("text"))
    except Exception as exc:
        logger.warning("Semantic RAG retrieval error: %s", type(exc).__name__)
        return ""
