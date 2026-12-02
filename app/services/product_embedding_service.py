import logging
import numpy as np
import requests

from app.core.config import settings
from app.core.embedding_cache import cache
from app.integrations.dripzoid_client import dripzoid_client

logger = logging.getLogger(__name__)


def _populate_product_cache(products: list[dict]) -> int:
    product_ids = []
    embeddings = []
    product_map = {}

    for item in products:
        product_id = item.get("product_id")
        embedding = item.get("embedding")
        product = item.get("product")
        if not product_id or not embedding or not product:
            continue
        product_ids.append(product_id)
        embeddings.append(embedding)
        product_map[product_id] = product

    cache.product_ids = product_ids
    cache.product_matrix = (
        np.array(embeddings, dtype=np.float32)
        if embeddings
        else np.empty((0, 0), dtype=np.float32)
    )
    cache.products = product_map

    logger.info("Loaded %d product vectors", len(product_ids))
    return len(product_ids)


def load_product_vectors():
    base_url = (settings.DRIPZOID_API_URL or "").rstrip("/")
    response = requests.get(
        f"{base_url}/api/vectors/products",
        timeout=120,
    )
    response.raise_for_status()
    payload = response.json()
    products = payload.get("vectors", [])
    return _populate_product_cache(products)


async def load_product_vectors_async() -> int:
    products = await dripzoid_client.get_product_vectors()
    return _populate_product_cache(products)
