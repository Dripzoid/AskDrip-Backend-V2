from app.services.embedding_service import generate_embedding_async
from app.services.semantic_search_service import search_products


async def retrieve_products(
    query: str,
    limit: int = 10,
):
    query_embedding = await generate_embedding_async(query)
    if not query_embedding:
        return []

    return search_products(
        query_embedding=query_embedding,
        top_k=limit,
        min_score=0.35,
    )


def build_product_context(products) -> str:
    if not products:
        return ""

    lines = []
    seen = set()

    for product in products:
        name = product.get("name", "")
        if not name or name in seen:
            continue
        seen.add(name)

        category_val = product.get("category")
        if isinstance(category_val, dict):
            category_str = category_val.get("category", "")
        else:
            category_str = str(category_val or "")

        colors_val = product.get("colors", "")
        if isinstance(colors_val, list):
            colors_str = ", ".join(str(c) for c in colors_val)
        else:
            colors_str = str(colors_val or "")

        lines.append(
            f"Name: {name}\n"
            f"Price: ₹{product.get('actualPrice') or product.get('price')}\n"
            f"Category: {category_str}\n"
            f"Subcategory: {product.get('subcategory')}\n"
            f"Colors: {colors_str}\n"
            f"Semantic Score: {product.get('semanticScore', 0):.4f}"
        )

    return "\n\n".join(lines)
