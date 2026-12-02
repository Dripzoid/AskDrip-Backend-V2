import asyncio
import inspect
import logging
import re

from app.services.ai_service import (
    generate_ai_response,
    is_ai_fallback_response,
)
from app.services.embedding_service import generate_embedding_async
from app.services.greeting_service import get_greeting_response, is_greeting
from app.services.guard_service import validate_fashion_prompt
from app.services.product_service import retrieve_products
from app.services.rag_service import retrieve_context

logger = logging.getLogger(__name__)

MIN_SCORE = 0.35
DEFAULT_LIMIT = 2

KEYWORD_MAP = {
    # Tshirts
    "tshirt": "oversized tshirt",
    "t-shirt": "oversized tshirt",
    "tshirts": "oversized tshirt",
    "t-shirts": "oversized tshirt",
    "tee": "oversized tshirt",
    "tees": "oversized tshirt",
    "graphic tee": "oversized tshirt",
    "graphic tshirt": "oversized tshirt",
    "oversized tee": "oversized tshirt",
    "oversized t-shirt": "oversized tshirt",
    # Shirts
    "shirt": "shirt",
    "shirts": "shirt",
    "casual shirt": "shirt",
    "formal shirt": "shirt",
    "linen shirt": "shirt",
    "cotton shirt": "shirt",
    "flannel shirt": "shirt",
    # Hoodies
    "hoodie": "hoodie",
    "hoodies": "hoodie",
    "zip hoodie": "hoodie",
    "pullover": "hoodie",
    # Sweatshirts
    "sweatshirt": "sweatshirt",
    "sweatshirts": "sweatshirt",
    "sweat tshirt": "sweatshirt",
    # Jackets
    "jacket": "jacket",
    "jackets": "jacket",
    "bomber jacket": "jacket",
    "denim jacket": "jacket",
    "windcheater": "jacket",
    "blazer": "jacket",
    "coat": "jacket",
    "overcoat": "jacket",
    # Jeans
    "jeans": "jeans",
    "baggy jeans": "jeans",
    "skinny jeans": "jeans",
    "wide leg jeans": "jeans",
    "slim fit jeans": "jeans",
    "denim": "jeans",
    # Cargo
    "cargo": "cargo",
    "cargos": "cargo",
    "cargo pant": "cargo",
    "cargo pants": "cargo",
    "baggy cargo": "cargo",
    # Trousers
    "trouser": "trouser",
    "trousers": "trouser",
    "pant": "trouser",
    "pants": "trouser",
    "chinos": "trouser",
    "joggers": "trouser",
    "track pant": "trouser",
    "track pants": "trouser",
    # Shorts
    "short": "shorts",
    "shorts": "shorts",
    "cargo shorts": "shorts",
    "denim shorts": "shorts",
    # Kurti
    "kurti": "kurti",
    "kurthi": "kurti",
    "kurtis": "kurti",
    "kurthi set": "kurti",
    # Kurta
    "kurta": "kurta",
    "kurtas": "kurta",
    "kurta set": "kurta",
    "kurta pajama": "kurta",
    "kurta pyjama": "kurta",
    # Saree
    "saree": "saree",
    "sarees": "saree",
    "silk saree": "saree",
    "cotton saree": "saree",
    "designer saree": "saree",
    "banarasi saree": "saree",
    "kanjivaram saree": "saree",
    # Dresses
    "dress": "dress",
    "dresses": "dress",
    "maxi dress": "dress",
    "midi dress": "dress",
    "mini dress": "dress",
    "party dress": "dress",
    "long frock": "dress",
    "long frocks": "dress",
    "frock": "dress",
    # Gowns
    "gown": "gown",
    "evening gown": "gown",
    # Tops
    "top": "top",
    "tops": "top",
    "crop top": "top",
    "tank top": "top",
    # Bottoms
    "leggings": "leggings",
    "palazzo": "palazzo",
    "palazzos": "palazzo",
    # Others
    "co-ord set": "co-ord set",
    "coord set": "co-ord set",
    "blouse": "blouse",
    "tunic": "tunic",
    # Activewear
    "activewear": "activewear",
    "gym wear": "activewear",
    "sportswear": "sportswear",
    "training wear": "sportswear",
    "running shorts": "sportswear",
    "yoga pants": "sportswear",
    # Footwear
    "sneaker": "sneakers",
    "sneakers": "sneakers",
    "shoe": "shoes",
    "shoes": "shoes",
}

PRODUCT_KEYWORDS = sorted(KEYWORD_MAP.keys(), key=len, reverse=True)


async def _maybe_await(value):
    if inspect.isawaitable(value):
        return await value
    return value


def filter_products(products):
    """Remove weak semantic matches."""
    return [
        product
        for product in products
        if product.get("semanticScore", 0) >= MIN_SCORE
    ]


def deduplicate_products(products: list[dict]) -> list[dict]:
    """Deduplicate products by stable identifier while keeping highest semanticScore."""
    best_by_key: dict[str, dict] = {}
    for product in products:
        if not isinstance(product, dict):
            continue
        key = str(product.get("id") or product.get("product_id") or product.get("name") or "")
        if not key:
            continue
        existing = best_by_key.get(key)
        if existing is None or product.get("semanticScore", 0) > existing.get("semanticScore", 0):
            best_by_key[key] = product

    return sorted(
        best_by_key.values(),
        key=lambda p: p.get("semanticScore", 0),
        reverse=True,
    )


def extract_product_keywords(text: str):
    text = text.lower()
    found = []
    occupied = []

    for keyword in PRODUCT_KEYWORDS:
        match = re.search(rf"\b{re.escape(keyword)}\b", text)
        if not match:
            continue
        start, end = match.span()
        overlap = any(start >= s and end <= e for s, e in occupied)
        if overlap:
            continue
        occupied.append((start, end))
        found.append(KEYWORD_MAP[keyword])

    return list(dict.fromkeys(found))


async def search_products_from_keywords(keywords, limit: int = 10):
    """Non-blocking concurrent semantic search with product deduplication."""
    if not keywords:
        return []

    async def _search_one(keyword: str):
        try:
            raw = await retrieve_products(query=keyword, limit=limit)
            filtered = filter_products(raw)
            filtered.sort(key=lambda p: p.get("semanticScore", 0), reverse=True)
            return filtered[:DEFAULT_LIMIT]
        except Exception as exc:
            logger.warning("Product search failed for keyword=%s: %s", keyword, type(exc).__name__)
            return []

    batches = await asyncio.gather(*(_search_one(kw) for kw in keywords))
    all_products = [item for batch in batches for item in batch]
    return deduplicate_products(all_products)


async def generate_assistant_response(
    user_prompt: str,
    enhanced_prompt: str | None = None,
    limit: int = 8,
):
    """Main V1 AskDrip async orchestration layer."""
    prompt_for_ai = enhanced_prompt if enhanced_prompt else user_prompt

    ai_response = await generate_ai_response(
        prompt_for_ai,
        skip_guards=bool(enhanced_prompt),
    )
    ai_response = ai_response.lstrip(": ").strip()

    if is_ai_fallback_response(ai_response):
        return {
            "response": ai_response,
            "products": [],
            "is_fallback": True,
        }

    user_keywords = extract_product_keywords(user_prompt)
    ai_keywords = extract_product_keywords(ai_response)
    all_keywords = list(dict.fromkeys(user_keywords + ai_keywords))

    products = await _maybe_await(
        search_products_from_keywords(all_keywords, limit=10)
    )
    products = deduplicate_products(products)[:limit]

    return {
        "response": ai_response,
        "products": products,
    }


async def run_fashion_feature_pipeline(
    *,
    prompt: str,
    kb_route: str,
    prompt_builder,
    guard_fn=validate_fashion_prompt,
    rag_fn=retrieve_context,
    assistant_fn=generate_assistant_response,
    rejection_message: str = (
        "I focus mainly on fashion, streetwear, styling, and Dripzoid products."
    ),
):
    """Shared async pipeline for V1 chat/outfit/color/recommendation services."""
    if is_greeting(prompt):
        return {
            "response": get_greeting_response(),
            "products": [],
        }

    is_valid = await _maybe_await(guard_fn(prompt))
    if not is_valid:
        return {
            "response": rejection_message,
            "products": [],
        }

    retrieved_context = await _maybe_await(rag_fn(query=prompt, route=kb_route))
    enhanced_prompt = prompt_builder(prompt, retrieved_context)
    return await assistant_fn(
        user_prompt=prompt,
        enhanced_prompt=enhanced_prompt,
    )
