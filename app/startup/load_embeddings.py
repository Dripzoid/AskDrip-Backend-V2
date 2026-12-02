import logging

from app.services.kb_embedding_service import (
    load_kb_vectors,
    load_kb_vectors_async,
)
from app.services.product_embedding_service import (
    load_product_vectors,
    load_product_vectors_async,
)

logger = logging.getLogger(__name__)


def initialize_embeddings():
    logger.info("Loading embeddings...")
    load_kb_vectors()
    load_product_vectors()
    logger.info("Embeddings loaded successfully")


async def initialize_embeddings_async() -> None:
    """Non-blocking startup hydration with graceful degradation if Dripzoid is unreachable."""
    logger.info("Loading embeddings asynchronously...")
    try:
        await load_kb_vectors_async()
    except Exception as exc:
        logger.warning("Failed to load KB vectors on startup: %s", type(exc).__name__)

    try:
        await load_product_vectors_async()
    except Exception as exc:
        logger.warning("Failed to load product vectors on startup: %s", type(exc).__name__)
