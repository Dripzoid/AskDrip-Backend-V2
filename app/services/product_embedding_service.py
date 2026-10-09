import requests
import numpy as np

from app.core.config import settings
from app.core.embedding_cache import cache


def load_product_vectors():
    base_url = (settings.DRIPZOID_API_URL or "").rstrip("/")
    response = requests.get(
        f"{base_url}/api/vectors/products",
        timeout=120
    )

    response.raise_for_status()

    payload = response.json()

    products = payload.get(
        "vectors",
        []
    )

    product_ids = []
    embeddings = []
    product_map = {}

    for item in products:

        product_id = (
            item["product_id"]
        )

        product_ids.append(
            product_id
        )

        embeddings.append(
            item["embedding"]
        )

        product_map[
            product_id
        ] = item["product"]

    cache.product_ids = (
        product_ids
    )

    cache.product_matrix = np.array(
        embeddings,
        dtype=np.float32
    )

    cache.products = (
        product_map
    )

    print(
        f"Loaded {len(products)} products"
    )

    print(
        f"Cached {len(cache.products)} products"
    )