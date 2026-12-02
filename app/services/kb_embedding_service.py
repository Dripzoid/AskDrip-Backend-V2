import logging
import numpy as np
import requests

from app.core.config import settings
from app.core.embedding_cache import cache
from app.integrations.dripzoid_client import dripzoid_client

logger = logging.getLogger(__name__)


def _populate_kb_cache(vectors: list[dict]) -> int:
    grouped: dict[str, list[dict]] = {
        "/chat": [],
        "/recommendation": [],
        "/color": [],
        "/outfit": [],
    }

    for item in vectors:
        route = item.get("route")
        if route not in grouped:
            grouped[route] = []
        grouped[route].append(item)

    kb_cache = {}
    for route, records in grouped.items():
        texts = [record.get("fact_text", "") for record in records if record.get("embedding")]
        embeddings = [record["embedding"] for record in records if record.get("embedding")]
        matrix = (
            np.array(embeddings, dtype=np.float32)
            if embeddings
            else np.empty((0, 0), dtype=np.float32)
        )
        kb_cache[route] = {
            "records": records,
            "texts": texts,
            "matrix": matrix,
        }

    cache.kb_vectors = kb_cache
    logger.info("Loaded %d KB vectors", len(vectors))
    return len(vectors)


def load_kb_vectors():
    base_url = (settings.DRIPZOID_API_URL or "").rstrip("/")
    response = requests.get(
        f"{base_url}/api/vectors/kb",
        timeout=120,
    )
    response.raise_for_status()
    payload = response.json()
    vectors = payload.get("vectors", [])
    return _populate_kb_cache(vectors)


async def load_kb_vectors_async() -> int:
    vectors = await dripzoid_client.get_kb_vectors()
    return _populate_kb_cache(vectors)
