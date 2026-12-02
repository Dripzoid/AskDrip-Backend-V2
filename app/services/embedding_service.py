from collections import OrderedDict
import requests

from app.core.config import settings
from app.integrations.dripzoid_client import dripzoid_client

_MAX_CACHE_SIZE = 512
_embedding_cache: OrderedDict[str, list[float]] = OrderedDict()


def _get_cached_embedding(key: str) -> list[float] | None:
    if key in _embedding_cache:
        _embedding_cache.move_to_end(key)
        return _embedding_cache[key]
    return None


def _set_cached_embedding(key: str, embedding: list[float]) -> None:
    if len(_embedding_cache) >= _MAX_CACHE_SIZE:
        _embedding_cache.popitem(last=False)
    _embedding_cache[key] = embedding


async def generate_embedding_async(text: str) -> list[float]:
    """Async embedding lookup via pooled DripzoidClient with LRU cache."""
    normalized = (text or "").strip()
    if not normalized:
        return []

    cache_key = normalized.lower()
    cached = _get_cached_embedding(cache_key)
    if cached is not None:
        return cached

    embedding = await dripzoid_client.embed_text(normalized)
    _set_cached_embedding(cache_key, embedding)
    return embedding


def generate_embedding(text: str):
    """Legacy synchronous embedding helper retained for compatibility."""
    base_url = (settings.DRIPZOID_API_URL or "").rstrip("/")
    response = requests.post(
        f"{base_url}/api/embed",
        json={"text": text},
        timeout=30,
    )
    response.raise_for_status()
    return response.json()["embedding"]
