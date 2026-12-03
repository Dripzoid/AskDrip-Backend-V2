import copy
import time
from typing import Any

from app.data_refining.base import (
    DomainKind,
    ProjectionAudience,
    ProjectionResult,
    RefinedCollectionProjection,
    RefinedRecord,
    RefinementError,
    ToolProjectionOutcome,
)
from app.data_refining.normalizers import (
    normalize_image_url,
    normalize_image_urls,
    normalize_list,
    normalize_nonneg_int,
    normalize_nonneg_price,
    normalize_optional_string,
    normalize_string,
    safe_json_dumps,
    sanitize_raw_dict,
)
from app.data_refining.policies import (
    DomainRefinementPolicy,
    get_policy,
    is_sensitive_field,
    redact_sensitive_fields,
)
from app.data_refining.token_budget import TokenBudgetManager, estimate_tokens


def _apply_string_caps(
    data: dict[str, Any],
    *,
    string_max_lengths: dict[str, int],
    protected_fields: set[str],
) -> dict[str, Any]:
    capped: dict[str, Any] = {}
    for key, value in data.items():
        if isinstance(value, str) and key in string_max_lengths and key not in protected_fields:
            limit = string_max_lengths[key]
            capped[key] = value[:limit].rstrip() if len(value) > limit else value
        else:
            capped[key] = value
    return capped


def project_fields(
    source: dict[str, Any],
    *,
    policy: DomainRefinementPolicy,
    audience: ProjectionAudience,
    critical_fields: tuple[str, ...] | None = None,
) -> ProjectionResult:
    """
    Create an isolated, audience-specific projection from a raw dict using `policy`.
    Never mutates `source`. Always excludes sensitive fields first.
    """
    safe_source = sanitize_raw_dict(source, field_name="source")
    redacted_copy, redacted_fields = redact_sensitive_fields(safe_source)

    allowed_tuple = (
        policy.llm_allowed_fields if audience == "llm" else policy.frontend_preserved_fields
    )
    allowed_set = set(allowed_tuple)

    selected: dict[str, Any] = {}
    preserved_fields: list[str] = []
    excluded_fields: list[str] = []

    for field_name in allowed_tuple:
        if field_name in redacted_copy and not is_sensitive_field(field_name):
            selected[field_name] = copy.deepcopy(redacted_copy[field_name])
            preserved_fields.append(field_name)

    for key in safe_source.keys():
        if key not in allowed_set and key not in redacted_fields:
            excluded_fields.append(key)

    effective_critical = tuple(critical_fields) if critical_fields is not None else policy.critical_fields
    protected_set = set(effective_critical)

    if audience == "llm":
        selected = _apply_string_caps(
            selected,
            string_max_lengths=policy.string_max_lengths,
            protected_fields=protected_set,
        )

    return ProjectionResult(
        domain=policy.domain,
        audience=audience,
        data=selected,
        preserved_fields=preserved_fields,
        excluded_fields=excluded_fields,
        redacted_fields=redacted_fields,
        critical_fields=[f for f in effective_critical if f in selected],
    )


def _normalize_available_sizes(product: dict[str, Any]) -> tuple[list[str], dict[str, int]]:
    raw_sizes = product.get("sizes")
    sizes_list: list[str] = []
    if raw_sizes is not None:
        raw_norm = normalize_list(raw_sizes, field_name="sizes", item_type=str, max_items=25)
        sizes_list = [normalize_string(s, field_name="size", max_length=24) for s in raw_norm if isinstance(s, str) and s.strip()]

    raw_size_stock = product.get("sizeStock")
    size_stock_map: dict[str, int] = {}
    if raw_size_stock is not None:
        if not isinstance(raw_size_stock, dict):
            raise RefinementError(
                f"Expected dict for 'sizeStock', got {type(raw_size_stock).__name__}.",
                error_code="invalid_size_stock",
                field="sizeStock",
            )
        for k, v in raw_size_stock.items():
            clean_key = normalize_string(k, field_name="sizeStock_key", max_length=24)
            size_stock_map[clean_key] = normalize_nonneg_int(v, field_name=f"sizeStock.{clean_key}")

    if size_stock_map:
        in_stock = [k for k, v in size_stock_map.items() if v > 0]
        available_sizes = in_stock if in_stock else list(size_stock_map.keys())
    else:
        available_sizes = sizes_list
    return available_sizes, size_stock_map


def _normalize_product_item_for_llm(
    raw_product: dict[str, Any],
    *,
    policy: DomainRefinementPolicy,
    include_variant_stock: bool,
    desc_limit: int,
) -> dict[str, Any]:
    safe_prod = sanitize_raw_dict(raw_product, field_name="product")
    clean_prod, _ = redact_sensitive_fields(safe_prod)

    raw_pid = clean_prod.get("id") if clean_prod.get("id") is not None else clean_prod.get("product_id")
    product_id = normalize_string(raw_pid, field_name="product_id", max_length=128)
    name = normalize_string(
        clean_prod.get("name"),
        field_name="name",
        max_length=policy.string_max_lengths.get("name", 120),
        truncate=True,
    )
    price = normalize_nonneg_price(clean_prod.get("price"), field_name="price")

    available_sizes, size_stock_map = _normalize_available_sizes(clean_prod)

    raw_colors = clean_prod.get("colors")
    available_colors: list[str] = []
    if raw_colors is not None:
        colors_norm = normalize_list(raw_colors, field_name="colors", item_type=str, max_items=25)
        available_colors = [normalize_string(c, field_name="color", max_length=40) for c in colors_norm]

    raw_stock = (
        clean_prod.get("stock")
        if clean_prod.get("stock") is not None
        else clean_prod.get("totalStock")
    )
    if raw_stock is not None:
        stock = normalize_nonneg_int(raw_stock, field_name="stock")
    elif size_stock_map:
        stock = sum(size_stock_map.values())
    else:
        stock = 0

    projected: dict[str, Any] = {
        "product_id": product_id,
        "name": name,
        "price": price,
        "available_sizes": available_sizes,
        "available_colors": available_colors,
        "stock": stock,
    }

    desc = normalize_optional_string(
        clean_prod.get("description"),
        field_name="description",
        max_length=desc_limit,
        truncate=True,
    )
    if desc is not None:
        projected["description"] = desc

    category = normalize_optional_string(
        clean_prod.get("category") if not isinstance(clean_prod.get("category"), dict) else clean_prod["category"].get("category"),
        field_name="category",
        max_length=60,
        truncate=True,
    )
    if category is not None:
        projected["category"] = category

    if include_variant_stock:
        subcategory = normalize_optional_string(clean_prod.get("subcategory"), field_name="subcategory", max_length=60, truncate=True)
        if subcategory is not None:
            projected["subcategory"] = subcategory
        if size_stock_map:
            projected["sizeStock"] = size_stock_map
        if clean_prod.get("actualPrice") is not None:
            projected["actualPrice"] = normalize_nonneg_price(clean_prod["actualPrice"], field_name="actualPrice")
        if clean_prod.get("originalPrice") is not None:
            projected["originalPrice"] = normalize_nonneg_price(clean_prod["originalPrice"], field_name="originalPrice")
        if clean_prod.get("rating") is not None and not isinstance(clean_prod.get("rating"), bool):
            projected["rating"] = normalize_nonneg_price(clean_prod["rating"], field_name="rating")
    else:
        score = clean_prod.get("semanticScore")
        if score is not None:
            projected["semanticScore"] = normalize_nonneg_price(score, field_name="semanticScore", precision=4)

    return projected


def normalize_wishlist_raw_item(raw: dict[str, Any]) -> dict[str, Any]:
    """Validate and normalize a raw Dripzoid wishlist record without mutating input."""
    safe = sanitize_raw_dict(raw, field_name="wishlist_item")

    raw_product_id = safe.get("product_id") if "product_id" in safe else safe.get("productId")
    product_id = normalize_string(raw_product_id, field_name="product_id", max_length=128)
    name = normalize_string(safe.get("name"), field_name="name", max_length=200)
    price = normalize_nonneg_price(safe.get("price"), field_name="price")

    item_id = normalize_optional_string(safe.get("id"), field_name="id", max_length=128)
    raw_created = safe.get("created_at") if "created_at" in safe else safe.get("createdAt")
    created_at = normalize_optional_string(raw_created, field_name="created_at", max_length=64)

    raw_images = safe.get("images")
    images = (
        normalize_image_urls(raw_images, field_name="images", max_items=10)
        if raw_images is not None
        else []
    )

    normalized: dict[str, Any] = {
        "product_id": product_id,
        "name": name,
        "price": price,
        "images": images,
    }
    if item_id is not None:
        normalized["id"] = item_id
    if created_at is not None:
        normalized["created_at"] = created_at

    cleaned_extra, _ = redact_sensitive_fields(safe)
    for k, v in cleaned_extra.items():
        if k not in normalized and k not in {"productId", "createdAt"}:
            normalized[k] = v
    return normalized


def project_wishlist_item(
    raw: dict[str, Any],
    *,
    audience: ProjectionAudience,
) -> ProjectionResult:
    """Generate independent LLM or frontend projections for a Dripzoid wishlist item."""
    policy = get_policy("wishlist")
    safe = sanitize_raw_dict(raw, field_name="wishlist_item")
    _, redacted_from_raw = redact_sensitive_fields(safe)
    normalized = normalize_wishlist_raw_item(safe)

    result = project_fields(normalized, policy=policy, audience=audience)
    merged_redacted = list(dict.fromkeys([*redacted_from_raw, *result.redacted_fields]))
    excluded = [
        k for k in safe.keys()
        if k not in result.data and k not in merged_redacted
    ]
    return result.model_copy(
        update={
            "redacted_fields": merged_redacted,
            "excluded_fields": excluded,
        }
    )


def _apply_list_budget(
    records: list[dict[str, Any]],
    *,
    policy: DomainRefinementPolicy,
    max_estimated_tokens: int | None,
) -> tuple[list[dict[str, Any]], int, int, list[str], bool]:
    budget = max_estimated_tokens if max_estimated_tokens is not None else policy.max_llm_tokens
    mgr = TokenBudgetManager(max_estimated_tokens=budget)
    budgeted = mgr.apply_budget(
        records,
        critical_fields=policy.critical_fields,
        optional_fields=policy.optional_fields,
        max_items=policy.max_llm_items,
    )
    return (
        budgeted.included_records,
        budgeted.omitted_count,
        budgeted.truncated_count,
        budgeted.omitted_record_ids,
        budgeted.budget_exceeded_by_critical_only,
    )


def _non_success_projection(
    safe_raw: dict[str, Any],
    redacted_fields: list[str],
    *,
    domain: DomainKind,
    audience: ProjectionAudience,
) -> ProjectionResult:
    clean_data, _ = redact_sensitive_fields(safe_raw)
    if audience == "llm" and isinstance(clean_data.get("candidates"), list):
        clean_candidates = [
            _normalize_order_summary_for_llm(c)
            for c in clean_data["candidates"][:5]
            if isinstance(c, dict)
        ]
        clean_data["candidates"] = clean_candidates
    return ProjectionResult(
        domain=domain,
        audience=audience,
        data=clean_data,
        preserved_fields=list(clean_data.keys()),
        excluded_fields=[],
        redacted_fields=redacted_fields,
        critical_fields=["status"] if "status" in clean_data else [],
    )


def project_product_search(
    raw_data: dict[str, Any],
    *,
    audience: ProjectionAudience = "llm",
    max_estimated_tokens: int | None = None,
) -> ProjectionResult:
    """Project product search results cleanly for LLM reasoning or full frontend rendering."""
    policy = get_policy("product_search")
    safe = sanitize_raw_dict(raw_data, field_name="product_search")
    clean, redacted_fields = redact_sensitive_fields(safe)

    if str(clean.get("status") or "") in ("error", "unavailable", "blocked") and "products" not in clean:
        return _non_success_projection(clean, redacted_fields, domain="product_search", audience=audience)

    if "products" in clean:
        raw_products = normalize_list(clean.get("products"), field_name="products", item_type=dict)
    elif "id" in clean or "product_id" in clean:
        raw_products = [clean]
    else:
        raise RefinementError("Product search payload missing 'products' list.", error_code="missing_products", field="products")

    if audience == "frontend":
        preserved_list = [
            project_fields(p, policy=policy, audience="frontend").data
            for p in raw_products[: policy.max_frontend_items]
        ]
        if "products" in clean:
            fe_payload = copy.deepcopy(clean)
            fe_payload["products"] = preserved_list
            fe_payload["count"] = clean.get("count", len(preserved_list))
        else:
            fe_payload = preserved_list[0]
        return ProjectionResult(
            domain="product_search",
            audience="frontend",
            data=fe_payload,
            preserved_fields=list(fe_payload.keys()),
            excluded_fields=[],
            redacted_fields=redacted_fields,
            critical_fields=list(policy.critical_fields),
        )

    llm_items = [
        _normalize_product_item_for_llm(
            p,
            policy=policy,
            include_variant_stock=False,
            desc_limit=policy.string_max_lengths.get("description", 200),
        )
        for p in raw_products
    ]
    included_items, omitted_count, truncated_count, omitted_ids, _ = _apply_list_budget(
        llm_items,
        policy=policy,
        max_estimated_tokens=max_estimated_tokens,
    )
    llm_payload: dict[str, Any] = {
        "status": normalize_optional_string(clean.get("status"), field_name="status") or "success",
        "count": len(included_items),
        "products": included_items,
    }
    if omitted_count > 0 or truncated_count > 0:
        llm_payload["truncated"] = True
        llm_payload["omitted_count"] = omitted_count
        llm_payload["omitted_product_ids"] = omitted_ids

    return ProjectionResult(
        domain="product_search",
        audience="llm",
        data=llm_payload,
        preserved_fields=["status", "count", "products"],
        excluded_fields=[k for k in safe.keys() if k not in {"status", "count", "products"} and k not in redacted_fields],
        redacted_fields=redacted_fields,
        critical_fields=["product_id", "name", "price"],
    )


def project_product_details(
    raw_data: dict[str, Any],
    *,
    audience: ProjectionAudience = "llm",
) -> ProjectionResult:
    """Project single-product detail payload cleanly while keeping variant inventory intact."""
    policy = get_policy("product_details")
    safe = sanitize_raw_dict(raw_data, field_name="product_details")
    clean, redacted_fields = redact_sensitive_fields(safe)

    if str(clean.get("status") or "") in ("error", "unavailable", "blocked") and "product" not in clean:
        return _non_success_projection(clean, redacted_fields, domain="product_details", audience=audience)

    if "product" in clean:
        raw_product = clean.get("product")
        if not isinstance(raw_product, dict):
            raise RefinementError(
                f"Expected dict for 'product', got {type(raw_product).__name__}.",
                error_code="invalid_product",
                field="product",
            )
    else:
        raw_product = clean

    if audience == "frontend":
        fe_product = project_fields(raw_product, policy=policy, audience="frontend").data
        fe_payload = {**copy.deepcopy(clean), "product": fe_product} if "product" in clean else fe_product
        return ProjectionResult(
            domain="product_details",
            audience="frontend",
            data=fe_payload,
            preserved_fields=list(fe_payload.keys()),
            excluded_fields=[],
            redacted_fields=redacted_fields,
            critical_fields=list(policy.critical_fields),
        )

    llm_product = _normalize_product_item_for_llm(
        raw_product,
        policy=policy,
        include_variant_stock=True,
        desc_limit=policy.string_max_lengths.get("description", 400),
    )
    llm_payload = (
        {"status": normalize_optional_string(clean.get("status"), field_name="status") or "success", "product": llm_product}
        if "product" in clean
        else llm_product
    )
    return ProjectionResult(
        domain="product_details",
        audience="llm",
        data=llm_payload,
        preserved_fields=list(llm_product.keys()),
        excluded_fields=[k for k in raw_product.keys() if k not in llm_product and k not in redacted_fields],
        redacted_fields=redacted_fields,
        critical_fields=["product_id", "name", "price", "available_sizes", "available_colors", "stock"],
    )


def project_cart(
    raw_data: dict[str, Any],
    *,
    audience: ProjectionAudience = "llm",
    max_estimated_tokens: int | None = None,
) -> ProjectionResult:
    """Project customer cart payload independently for LLM vs frontend without extra upstream reads."""
    policy = get_policy("cart")
    safe = sanitize_raw_dict(raw_data, field_name="cart")
    clean, redacted_fields = redact_sensitive_fields(safe)

    if str(clean.get("status") or "") in ("error", "unavailable", "blocked") and "items" not in clean:
        return _non_success_projection(clean, redacted_fields, domain="cart", audience=audience)

    raw_items = normalize_list(clean.get("items"), field_name="items", item_type=dict)
    normalized_items: list[dict[str, Any]] = []
    for idx, item in enumerate(raw_items):
        cart_id = normalize_string(
            item.get("cart_id") if item.get("cart_id") is not None else item.get("id"),
            field_name=f"items[{idx}].cart_id",
            max_length=128,
        )
        product_id = normalize_string(
            item.get("product_id") if item.get("product_id") is not None else item.get("productId"),
            field_name=f"items[{idx}].product_id",
            max_length=128,
        )
        name = normalize_string(
            item.get("name") or item.get("product_name") or "Product",
            field_name=f"items[{idx}].name",
            max_length=policy.string_max_lengths.get("name", 120),
            truncate=True,
        )
        quantity = normalize_nonneg_int(item.get("quantity"), field_name=f"items[{idx}].quantity")
        price = normalize_nonneg_price(item.get("price"), field_name=f"items[{idx}].price")
        stock = normalize_nonneg_int(
            0 if item.get("stock") is None else item.get("stock"),
            field_name=f"items[{idx}].stock",
        )
        selected_size = normalize_optional_string(
            item.get("selectedSize") if "selectedSize" in item else item.get("size"),
            field_name=f"items[{idx}].selectedSize",
            max_length=24,
        )
        selected_color = normalize_optional_string(
            item.get("selectedColor") if "selectedColor" in item else item.get("color"),
            field_name=f"items[{idx}].selectedColor",
            max_length=40,
        )
        images = (
            normalize_image_urls(item.get("images"), field_name=f"items[{idx}].images", max_items=5, drop_invalid=True)
            if item.get("images") is not None
            else []
        )
        normalized_items.append({
            "cart_id": cart_id,
            "product_id": product_id,
            "quantity": quantity,
            "selectedSize": selected_size,
            "selectedColor": selected_color,
            "name": name,
            "price": price,
            "images": images,
            "stock": stock,
        })

    item_count = (
        normalize_nonneg_int(clean["item_count"], field_name="item_count")
        if clean.get("item_count") is not None
        else sum(i["quantity"] for i in normalized_items)
    )
    subtotal = (
        normalize_nonneg_price(clean["subtotal"], field_name="subtotal")
        if clean.get("subtotal") is not None
        else round(sum(i["price"] * i["quantity"] for i in normalized_items), 2)
    )
    currency = normalize_optional_string(clean.get("currency"), field_name="currency", max_length=12) or "INR"
    status_val = normalize_optional_string(clean.get("status"), field_name="status") or "success"

    if audience == "frontend":
        fe_items = [
            project_fields(item, policy=policy, audience="frontend").data
            for item in normalized_items[: policy.max_frontend_items]
        ]
        fe_payload = copy.deepcopy(clean)
        fe_payload.update({
            "status": status_val,
            "items": fe_items,
            "item_count": item_count,
            "subtotal": subtotal,
            "currency": currency,
        })
        return ProjectionResult(
            domain="cart",
            audience="frontend",
            data=fe_payload,
            preserved_fields=list(fe_payload.keys()),
            excluded_fields=[],
            redacted_fields=redacted_fields,
            critical_fields=list(policy.critical_fields),
        )

    llm_items = [
        project_fields(item, policy=policy, audience="llm").data
        for item in normalized_items
    ]
    included_items, omitted_count, truncated_count, omitted_ids, _ = _apply_list_budget(
        llm_items,
        policy=policy,
        max_estimated_tokens=max_estimated_tokens,
    )
    llm_payload: dict[str, Any] = {
        "status": status_val,
        "item_count": item_count,
        "subtotal": subtotal,
        "currency": currency,
        "items": included_items,
    }
    if omitted_count > 0 or truncated_count > 0:
        llm_payload["truncated"] = True
        llm_payload["omitted_count"] = omitted_count
        llm_payload["omitted_cart_ids"] = omitted_ids

    return ProjectionResult(
        domain="cart",
        audience="llm",
        data=llm_payload,
        preserved_fields=["status", "item_count", "subtotal", "currency", "items"],
        excluded_fields=[k for k in safe.keys() if k not in llm_payload and k not in redacted_fields],
        redacted_fields=redacted_fields,
        critical_fields=list(policy.critical_fields),
    )


def project_wishlist(
    raw_data: dict[str, Any],
    *,
    audience: ProjectionAudience = "llm",
    max_estimated_tokens: int | None = None,
) -> ProjectionResult:
    """Project customer wishlist; LLM receives ONLY {product_id, name, price} per item."""
    policy = get_policy("wishlist")
    safe = sanitize_raw_dict(raw_data, field_name="wishlist")
    clean, redacted_fields = redact_sensitive_fields(safe)

    if str(clean.get("status") or "") in ("error", "unavailable", "blocked") and "items" not in clean:
        return _non_success_projection(clean, redacted_fields, domain="wishlist", audience=audience)

    raw_items = normalize_list(clean.get("items"), field_name="items", item_type=dict)
    status_val = normalize_optional_string(clean.get("status"), field_name="status") or "success"
    total_count = (
        normalize_nonneg_int(clean["count"], field_name="count")
        if clean.get("count") is not None
        else len(raw_items)
    )

    if audience == "frontend":
        fe_items = [
            project_wishlist_item(item, audience="frontend").data
            for item in raw_items[: policy.max_frontend_items]
        ]
        fe_payload = copy.deepcopy(clean)
        fe_payload.update({"status": status_val, "count": total_count, "items": fe_items})
        return ProjectionResult(
            domain="wishlist",
            audience="frontend",
            data=fe_payload,
            preserved_fields=list(fe_payload.keys()),
            excluded_fields=[],
            redacted_fields=redacted_fields,
            critical_fields=list(policy.critical_fields),
        )

    llm_items = [project_wishlist_item(item, audience="llm").data for item in raw_items]
    included_items, omitted_count, truncated_count, omitted_ids, _ = _apply_list_budget(
        llm_items,
        policy=policy,
        max_estimated_tokens=max_estimated_tokens,
    )
    llm_payload: dict[str, Any] = {
        "status": status_val,
        "count": total_count,
        "items": included_items,
    }
    if omitted_count > 0 or truncated_count > 0:
        llm_payload["truncated"] = True
        llm_payload["omitted_count"] = omitted_count
        llm_payload["omitted_product_ids"] = omitted_ids

    return ProjectionResult(
        domain="wishlist",
        audience="llm",
        data=llm_payload,
        preserved_fields=["status", "count", "items"],
        excluded_fields=[k for k in safe.keys() if k not in llm_payload and k not in redacted_fields],
        redacted_fields=redacted_fields,
        critical_fields=list(policy.critical_fields),
    )


def _normalize_order_summary_for_llm(raw_order: dict[str, Any]) -> dict[str, Any]:
    clean_order, _ = redact_sensitive_fields(sanitize_raw_dict(raw_order, field_name="order_summary"))
    shipment = clean_order.get("shipment") if isinstance(clean_order.get("shipment"), dict) else {}

    order_id = normalize_optional_string(clean_order.get("id"), field_name="order_id", max_length=128)
    order_number = normalize_optional_string(clean_order.get("orderNumber"), field_name="order_number", max_length=64)
    status_val = normalize_optional_string(
        clean_order.get("orderStatus") or clean_order.get("status"),
        field_name="order_status",
        max_length=40,
    )
    shipment_status = normalize_optional_string(
        clean_order.get("shipmentStatus") or shipment.get("shipmentStatus"),
        field_name="shipment_status",
        max_length=40,
    )
    created_at = normalize_optional_string(clean_order.get("createdAt"), field_name="created_at", max_length=64)
    delivery_date = normalize_optional_string(clean_order.get("deliveryDate"), field_name="delivery_date", max_length=64)
    payment_status = normalize_optional_string(clean_order.get("paymentStatus"), field_name="payment_status", max_length=40)

    out: dict[str, Any] = {}
    if order_id is not None:
        out["order_id"] = order_id
    if order_number is not None:
        out["order_number"] = order_number
    if status_val is not None:
        out["status"] = status_val
    if shipment_status is not None:
        out["shipment_status"] = shipment_status
    if clean_order.get("totalAmount") is not None:
        out["total_amount"] = normalize_nonneg_price(clean_order["totalAmount"], field_name="totalAmount")
    if payment_status is not None:
        out["payment_status"] = payment_status
    if created_at is not None:
        out["created_at"] = created_at
    if delivery_date is not None:
        out["delivery_date"] = delivery_date

    raw_items = clean_order.get("items")
    if isinstance(raw_items, list):
        out["item_count"] = len(raw_items)
        out["items_summary"] = [
            {
                k: v
                for k, v in {
                    "product_id": normalize_optional_string(it.get("productId") or it.get("product_id"), field_name="item.product_id", max_length=128),
                    "name": normalize_optional_string(it.get("name"), field_name="item.name", max_length=80, truncate=True),
                    "quantity": normalize_nonneg_int(it.get("quantity"), field_name="item.quantity") if it.get("quantity") is not None else None,
                    "size": normalize_optional_string(it.get("size"), field_name="item.size", max_length=24),
                    "color": normalize_optional_string(it.get("color"), field_name="item.color", max_length=40),
                }.items()
                if v is not None
            }
            for it in raw_items[:5]
            if isinstance(it, dict)
        ]
    elif clean_order.get("itemCount") is not None:
        out["item_count"] = normalize_nonneg_int(clean_order["itemCount"], field_name="itemCount")

    return out


def project_order_history(
    raw_data: dict[str, Any],
    *,
    audience: ProjectionAudience = "llm",
    max_estimated_tokens: int | None = None,
) -> ProjectionResult:
    """Project customer order history cleanly without duplicate summary/order arrays for LLM."""
    policy = get_policy("order_history")
    safe = sanitize_raw_dict(raw_data, field_name="order_history")
    clean, redacted_fields = redact_sensitive_fields(safe)

    if str(clean.get("status") or "") in ("error", "unavailable", "blocked") and "orders" not in clean:
        return _non_success_projection(clean, redacted_fields, domain="order_history", audience=audience)

    raw_orders = normalize_list(clean.get("orders"), field_name="orders", item_type=dict)
    raw_summaries = (
        normalize_list(clean.get("order_summaries"), field_name="order_summaries", item_type=dict)
        if clean.get("order_summaries") is not None
        else []
    )
    status_val = normalize_optional_string(clean.get("status"), field_name="status") or "success"

    if audience == "frontend":
        fe_payload = copy.deepcopy(clean)
        fe_payload["orders"] = raw_orders[: policy.max_frontend_items]
        if "order_summaries" in fe_payload:
            fe_payload["order_summaries"] = raw_summaries[: policy.max_frontend_items]
        return ProjectionResult(
            domain="order_history",
            audience="frontend",
            data=fe_payload,
            preserved_fields=list(fe_payload.keys()),
            excluded_fields=[],
            redacted_fields=redacted_fields,
            critical_fields=list(policy.critical_fields),
        )

    source_list = raw_orders if raw_orders else raw_summaries
    # Enrich summaries with items_summary from raw_orders if present
    llm_orders = [_normalize_order_summary_for_llm(o) for o in source_list]
    included_orders, omitted_count, truncated_count, omitted_ids, _ = _apply_list_budget(
        llm_orders,
        policy=policy,
        max_estimated_tokens=max_estimated_tokens,
    )
    llm_payload: dict[str, Any] = {
        "status": status_val,
        "count": len(included_orders),
        "empty": bool(clean.get("empty", len(included_orders) == 0)),
        "history_truncated": bool(clean.get("history_truncated", False)) or omitted_count > 0,
        "orders": included_orders,
    }
    if clean.get("message"):
        llm_payload["message"] = normalize_string(clean["message"], field_name="message", max_length=200, truncate=True)
    if clean.get("note"):
        llm_payload["note"] = normalize_string(clean["note"], field_name="note", max_length=200, truncate=True)
    if omitted_count > 0 or truncated_count > 0:
        llm_payload["omitted_count"] = omitted_count
        llm_payload["omitted_order_ids"] = omitted_ids

    return ProjectionResult(
        domain="order_history",
        audience="llm",
        data=llm_payload,
        preserved_fields=list(llm_payload.keys()),
        excluded_fields=[k for k in safe.keys() if k not in llm_payload and k not in redacted_fields],
        redacted_fields=redacted_fields,
        critical_fields=["order_id", "order_number", "status", "total_amount"],
    )


def project_order_details(
    raw_data: dict[str, Any],
    *,
    audience: ProjectionAudience = "llm",
) -> ProjectionResult:
    """Project detailed order lookup without PII or duplicate tracking/shipment bloat."""
    policy = get_policy("order_details")
    safe = sanitize_raw_dict(raw_data, field_name="order_details")
    clean, redacted_fields = redact_sensitive_fields(safe)

    if str(clean.get("status") or "") in ("error", "unavailable", "blocked") and "order" not in clean:
        return _non_success_projection(clean, redacted_fields, domain="order_details", audience=audience)

    raw_order = clean.get("order")
    if not isinstance(raw_order, dict):
        raise RefinementError(
            f"Expected dict for 'order', got {type(raw_order).__name__}.",
            error_code="invalid_order",
            field="order",
        )

    if audience == "frontend":
        fe_payload = copy.deepcopy(clean)
        return ProjectionResult(
            domain="order_details",
            audience="frontend",
            data=fe_payload,
            preserved_fields=list(fe_payload.keys()),
            excluded_fields=[],
            redacted_fields=redacted_fields,
            critical_fields=list(policy.critical_fields),
        )

    clean_order, order_redacted = redact_sensitive_fields(raw_order)
    merged_redacted = list(dict.fromkeys([*redacted_fields, *order_redacted]))

    llm_order: dict[str, Any] = {}
    if clean_order.get("id") is not None:
        llm_order["order_id"] = normalize_string(str(clean_order["id"]), field_name="order_id", max_length=128)
    if clean_order.get("orderNumber") is not None:
        llm_order["order_number"] = normalize_string(str(clean_order["orderNumber"]), field_name="order_number", max_length=64)
    if clean_order.get("status") is not None:
        llm_order["order_status"] = normalize_string(str(clean_order["status"]), field_name="order_status", max_length=40)
    if clean_order.get("totalAmount") is not None:
        llm_order["total_amount"] = normalize_nonneg_price(clean_order["totalAmount"], field_name="totalAmount")
    for src_key, dst_key in (
        ("paymentMethod", "payment_method"),
        ("paymentStatus", "payment_status"),
        ("createdAt", "created_at"),
        ("deliveryDate", "delivery_date"),
    ):
        val = normalize_optional_string(clean_order.get(src_key), field_name=dst_key, max_length=64)
        if val is not None:
            llm_order[dst_key] = val

    dest = clean_order.get("destination")
    if isinstance(dest, dict):
        region = {
            k: v
            for k, v in {
                "city": normalize_optional_string(dest.get("city"), field_name="destination.city", max_length=60),
                "state": normalize_optional_string(dest.get("state"), field_name="destination.state", max_length=60),
            }.items()
            if v is not None
        }
        if region:
            llm_order["shipping_region"] = region

    raw_items = clean_order.get("items")
    if raw_items is not None:
        items_list = normalize_list(raw_items, field_name="order.items", item_type=dict, max_items=25)
        llm_items: list[dict[str, Any]] = []
        for it in items_list:
            compact_item = {
                k: v
                for k, v in {
                    "product_id": normalize_optional_string(it.get("productId") or it.get("product_id"), field_name="item.product_id", max_length=128),
                    "name": normalize_optional_string(it.get("name"), field_name="item.name", max_length=100, truncate=True),
                    "quantity": normalize_nonneg_int(it.get("quantity"), field_name="item.quantity") if it.get("quantity") is not None else None,
                    "price": normalize_nonneg_price(it.get("price"), field_name="item.price") if it.get("price") is not None else None,
                    "size": normalize_optional_string(it.get("size"), field_name="item.size", max_length=24),
                    "color": normalize_optional_string(it.get("color"), field_name="item.color", max_length=40),
                }.items()
                if v is not None
            }
            llm_items.append(compact_item)
        llm_order["items"] = llm_items

    shipment = clean_order.get("shipment")
    if isinstance(shipment, dict):
        compact_shipment = {
            k: v
            for k, v in {
                "shipment_status": normalize_optional_string(shipment.get("shipmentStatus"), field_name="shipment_status", max_length=60),
                "courier_name": normalize_optional_string(shipment.get("courierName"), field_name="courier_name", max_length=80),
                "tracking_number": normalize_optional_string(shipment.get("awbCode"), field_name="tracking_number", max_length=64),
                "assigned_at": normalize_optional_string(shipment.get("assignedAt"), field_name="assigned_at", max_length=64),
                "pickup_scheduled_at": normalize_optional_string(shipment.get("pickupScheduledAt"), field_name="pickup_scheduled_at", max_length=64),
            }.items()
            if v is not None
        }
        if compact_shipment:
            llm_order["shipment"] = compact_shipment

    llm_payload: dict[str, Any] = {
        "status": normalize_optional_string(clean.get("status"), field_name="status") or "success",
        "order": llm_order,
    }
    ts = clean.get("tracking_summary")
    if isinstance(ts, dict) and ts.get("latest_event") is not None:
        llm_payload["latest_tracking_event"] = copy.deepcopy(ts["latest_event"])

    return ProjectionResult(
        domain="order_details",
        audience="llm",
        data=llm_payload,
        preserved_fields=list(llm_payload.keys()),
        excluded_fields=[k for k in raw_order.keys() if k not in llm_order and k not in merged_redacted],
        redacted_fields=merged_redacted,
        critical_fields=["order_id", "order_number", "order_status", "total_amount"],
    )


def _compact_tracking_event(event: Any) -> dict[str, Any] | None:
    if not isinstance(event, dict):
        return None
    clean_evt, _ = redact_sensitive_fields(event)
    compact = {
        k: v
        for k, v in {
            "status": normalize_optional_string(clean_evt.get("status"), field_name="event.status", max_length=60, truncate=True),
            "activity": normalize_optional_string(clean_evt.get("activity"), field_name="event.activity", max_length=160, truncate=True),
            "location": normalize_optional_string(clean_evt.get("location"), field_name="event.location", max_length=80, truncate=True),
            "timestamp": normalize_optional_string(clean_evt.get("timestamp"), field_name="event.timestamp", max_length=64),
        }.items()
        if v is not None
    }
    return compact or None


def project_shipment_tracking(
    raw_data: dict[str, Any],
    *,
    audience: ProjectionAudience = "llm",
) -> ProjectionResult:
    """
    Project shipment tracking without duplicating Shiprocket payloads or inventing statuses/dates.
    Preserves complete frontend structure under audience='frontend'.
    """
    policy = get_policy("shipment_tracking")
    safe = sanitize_raw_dict(raw_data, field_name="shipment_tracking")
    clean, redacted_fields = redact_sensitive_fields(safe)

    if (
        str(clean.get("status") or "") in ("error", "blocked")
        and "tracking_summary" not in clean
    ):
        return _non_success_projection(clean, redacted_fields, domain="shipment_tracking", audience=audience)

    raw_ts = clean.get("tracking_summary")
    if raw_ts is not None and not isinstance(raw_ts, dict):
        raise RefinementError(
            f"Expected dict for 'tracking_summary', got {type(raw_ts).__name__}.",
            error_code="invalid_tracking_summary",
            field="tracking_summary",
        )
    ts: dict[str, Any] = raw_ts if isinstance(raw_ts, dict) else {}

    if audience == "frontend":
        fe_payload = copy.deepcopy(clean)
        return ProjectionResult(
            domain="shipment_tracking",
            audience="frontend",
            data=fe_payload,
            preserved_fields=list(fe_payload.keys()),
            excluded_fields=[],
            redacted_fields=redacted_fields,
            critical_fields=list(policy.critical_fields),
        )

    timestamps = ts.get("timestamps") if isinstance(ts.get("timestamps"), dict) else {}
    latest_event = _compact_tracking_event(ts.get("latest_event"))
    raw_events = ts.get("events")
    recent_events: list[dict[str, Any]] = []
    if raw_events is not None:
        events_list = normalize_list(raw_events, field_name="tracking_summary.events", item_type=dict)
        for evt in events_list[:3]:
            compact_evt = _compact_tracking_event(evt)
            if compact_evt:
                recent_events.append(compact_evt)

    tracking_url = normalize_image_url(ts.get("tracking_url"), field_name="tracking_url") if ts.get("tracking_url") else None

    llm_payload: dict[str, Any] = {
        "status": normalize_optional_string(clean.get("status"), field_name="status") or "success",
        "tracking_available": bool(clean.get("tracking_available", False)),
        "shipment_created": bool(clean.get("shipment_created", False)),
        "awb_assigned": bool(clean.get("awb_assigned", False)),
        "has_tracking_events": bool(clean.get("has_tracking_events", bool(recent_events))),
    }
    for key, val in (
        ("order_id", normalize_optional_string(clean.get("order_id"), field_name="order_id", max_length=128)),
        ("order_number", normalize_optional_string(clean.get("order_number"), field_name="order_number", max_length=64)),
        ("order_status", normalize_optional_string(clean.get("order_status"), field_name="order_status", max_length=40)),
        ("shipment_status", normalize_optional_string(clean.get("shipment_status") or ts.get("shipment_status"), field_name="shipment_status", max_length=60)),
        ("courier_name", normalize_optional_string(ts.get("courier_name"), field_name="courier_name", max_length=80)),
        ("tracking_number", normalize_optional_string(ts.get("tracking_number"), field_name="tracking_number", max_length=64)),
        ("tracking_url", tracking_url),
        ("estimated_delivery", normalize_optional_string(timestamps.get("estimated_delivery"), field_name="estimated_delivery", max_length=64)),
        ("delivered_at", normalize_optional_string(timestamps.get("delivered_at"), field_name="delivered_at", max_length=64)),
        ("latest_event", latest_event),
        ("recent_events", recent_events if recent_events else None),
        ("note", normalize_optional_string(clean.get("note"), field_name="note", max_length=200, truncate=True)),
        ("reason", normalize_optional_string(clean.get("reason"), field_name="reason", max_length=200, truncate=True)),
    ):
        if val is not None:
            llm_payload[key] = val

    return ProjectionResult(
        domain="shipment_tracking",
        audience="llm",
        data=llm_payload,
        preserved_fields=list(llm_payload.keys()),
        excluded_fields=[k for k in safe.keys() if k not in llm_payload and k not in redacted_fields],
        redacted_fields=redacted_fields,
        critical_fields=list(policy.critical_fields),
    )


def _project_fashion_recommendations(
    raw_data: dict[str, Any],
    *,
    audience: ProjectionAudience,
) -> ProjectionResult:
    safe = sanitize_raw_dict(raw_data, field_name="fashion_recommendations")
    clean, redacted_fields = redact_sensitive_fields(safe)
    if audience == "frontend":
        return ProjectionResult(
            domain="product_search",
            audience="frontend",
            data=copy.deepcopy(clean),
            preserved_fields=list(clean.keys()),
            excluded_fields=[],
            redacted_fields=redacted_fields,
            critical_fields=["product_id", "name", "price"],
        )

    search_part = project_product_search(
        {"status": clean.get("status", "success"), "count": clean.get("count", 0), "products": clean.get("products", [])},
        audience="llm",
    )
    llm_payload = dict(search_part.data)
    knowledge = normalize_optional_string(
        clean.get("fashion_knowledge"),
        field_name="fashion_knowledge",
        max_length=1200,
        truncate=True,
    )
    if knowledge is not None:
        llm_payload["fashion_knowledge"] = knowledge
    return ProjectionResult(
        domain="product_search",
        audience="llm",
        data=llm_payload,
        preserved_fields=list(llm_payload.keys()),
        excluded_fields=search_part.excluded_fields,
        redacted_fields=list(dict.fromkeys([*redacted_fields, *search_part.redacted_fields])),
        critical_fields=search_part.critical_fields,
    )


def _project_order_status(
    raw_data: dict[str, Any],
    *,
    audience: ProjectionAudience,
) -> ProjectionResult:
    safe = sanitize_raw_dict(raw_data, field_name="order_status")
    clean, redacted_fields = redact_sensitive_fields(safe)
    if str(clean.get("status") or "") in ("error", "unavailable", "blocked"):
        return _non_success_projection(clean, redacted_fields, domain="order_details", audience=audience)
    if audience == "frontend":
        return ProjectionResult(
            domain="order_details",
            audience="frontend",
            data=copy.deepcopy(clean),
            preserved_fields=list(clean.keys()),
            excluded_fields=[],
            redacted_fields=redacted_fields,
            critical_fields=["order_id", "order_number", "order_status", "shipment_status"],
        )
    llm_payload = {k: v for k, v in clean.items() if k != "source_note"}
    return ProjectionResult(
        domain="order_details",
        audience="llm",
        data=llm_payload,
        preserved_fields=list(llm_payload.keys()),
        excluded_fields=["source_note"] if "source_note" in clean else [],
        redacted_fields=redacted_fields,
        critical_fields=["order_id", "order_number", "order_status", "shipment_status"],
    )


def project_tool_result(
    *,
    tool_name: str,
    raw_data: dict[str, Any],
    audience: ProjectionAudience = "llm",
) -> ToolProjectionOutcome:
    """
    Unified projection dispatcher used by orchestration to produce audience-specific
    tool payloads plus accurate non-PII size, estimate, and truncation telemetry.
    """
    t0 = time.perf_counter()
    raw_json = safe_json_dumps(sanitize_raw_dict(raw_data, field_name=f"{tool_name}_raw"))
    raw_bytes = len(raw_json.encode("utf-8"))

    domain_label: str
    if tool_name == "search_products":
        proj = project_product_search(raw_data, audience=audience)
        domain_label = "product_search"
        items_key = "products"
        omitted_key = "omitted_product_ids"
    elif tool_name == "get_fashion_recommendations":
        proj = _project_fashion_recommendations(raw_data, audience=audience)
        domain_label = "fashion_recommendations"
        items_key = "products"
        omitted_key = "omitted_product_ids"
    elif tool_name == "get_product_details":
        proj = project_product_details(raw_data, audience=audience)
        domain_label = "product_details"
        items_key = None
        omitted_key = None
    elif tool_name == "view_cart":
        proj = project_cart(raw_data, audience=audience)
        domain_label = "cart"
        items_key = "items"
        omitted_key = "omitted_cart_ids"
    elif tool_name == "view_wishlist":
        proj = project_wishlist(raw_data, audience=audience)
        domain_label = "wishlist"
        items_key = "items"
        omitted_key = "omitted_product_ids"
    elif tool_name == "get_order_history":
        proj = project_order_history(raw_data, audience=audience)
        domain_label = "order_history"
        items_key = "orders"
        omitted_key = "omitted_order_ids"
    elif tool_name == "get_order_details":
        proj = project_order_details(raw_data, audience=audience)
        domain_label = "order_details"
        items_key = None
        omitted_key = None
    elif tool_name == "get_order_status":
        proj = _project_order_status(raw_data, audience=audience)
        domain_label = "order_status"
        items_key = None
        omitted_key = None
    elif tool_name == "track_order":
        proj = project_shipment_tracking(raw_data, audience=audience)
        domain_label = "shipment_tracking"
        items_key = None
        omitted_key = None
    else:
        clean_other, _ = redact_sensitive_fields(sanitize_raw_dict(raw_data, field_name=f"{tool_name}_raw"))
        proj = ProjectionResult(
            domain="product_search",
            audience=audience,
            data=clean_other,
            preserved_fields=list(clean_other.keys()),
        )
        domain_label = "other"
        items_key = None
        omitted_key = None

    refined_json = safe_json_dumps(proj.data, field_name=f"{tool_name}_projected")
    refined_bytes = len(refined_json.encode("utf-8"))
    est_tokens = estimate_tokens(refined_json)

    included_count = (
        len(proj.data.get(items_key) or [])
        if items_key and isinstance(proj.data.get(items_key), list)
        else (1 if proj.data.get("status") == "success" else 0)
    )
    omitted_ids = list(proj.data.get(omitted_key) or []) if omitted_key else []
    omitted_count = int(proj.data.get("omitted_count") or len(omitted_ids))
    truncated_count = 1 if proj.data.get("truncated") and omitted_count == 0 else omitted_count

    return ToolProjectionOutcome(
        tool_name=tool_name,
        domain=domain_label,
        audience=audience,
        data=proj.data,
        raw_bytes=raw_bytes,
        refined_bytes=refined_bytes,
        estimated_tokens=est_tokens,
        duration_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        included_count=included_count,
        omitted_count=omitted_count,
        truncated_count=truncated_count,
        omitted_record_ids=omitted_ids,
        budget_exceeded_by_critical_only=False,
        is_estimate=True,
    )


def refine_record(
    raw: dict[str, Any],
    *,
    domain: DomainKind,
    critical: bool = False,
) -> RefinedRecord:
    """
    Produce a `RefinedRecord` explicitly separating raw upstream snapshot from redacted,
    normalized data ready for audience projection. Never mutates `raw`.
    """
    policy = get_policy(domain)
    raw_snapshot = sanitize_raw_dict(raw, field_name=f"{domain}_record")
    if domain == "wishlist":
        normalized = normalize_wishlist_raw_item(raw_snapshot)
        refined_clean, redacted_fields = redact_sensitive_fields(normalized)
        _, raw_redacted = redact_sensitive_fields(raw_snapshot)
        redacted_fields = list(dict.fromkeys([*raw_redacted, *redacted_fields]))
    else:
        refined_clean, redacted_fields = redact_sensitive_fields(raw_snapshot)

    record_id: str | None = None
    for id_field in policy.identity_fields:
        candidate = refined_clean.get(id_field)
        if candidate is not None and str(candidate).strip():
            record_id = str(candidate).strip()
            break

    dropped_fields = [k for k in raw_snapshot.keys() if k not in refined_clean and k not in redacted_fields]
    return RefinedRecord(
        domain=domain,
        record_id=record_id,
        raw_snapshot=raw_snapshot,
        refined_data=refined_clean,
        dropped_fields=dropped_fields,
        redacted_fields=redacted_fields,
        critical=critical,
    )


def project_record(
    raw: dict[str, Any],
    *,
    domain: DomainKind,
    audience: ProjectionAudience,
) -> ProjectionResult:
    """Generic projection helper supporting all defined Dripzoid commerce domains."""
    if domain == "wishlist":
        return project_wishlist_item(raw, audience=audience)
    policy = get_policy(domain)
    return project_fields(raw, policy=policy, audience=audience)


def project_collection(
    items: list[dict[str, Any]],
    *,
    domain: DomainKind,
    audience: ProjectionAudience,
    max_items: int | None = None,
) -> RefinedCollectionProjection:
    """
    Project a collection of raw domain records cleanly for a given audience.
    Enforces policy item ceiling and records exact truncation metadata.
    """
    validated_list = normalize_list(items, field_name=f"{domain}_collection", item_type=dict)
    policy = get_policy(domain)
    policy_cap = policy.max_llm_items if audience == "llm" else policy.max_frontend_items

    if max_items is not None:
        if isinstance(max_items, bool) or not isinstance(max_items, int) or max_items < 1:
            raise RefinementError(
                "max_items must be a positive integer.",
                error_code="invalid_max_items",
                field="max_items",
            )
        effective_cap = min(policy_cap, max_items)
    else:
        effective_cap = policy_cap

    total_count = len(validated_list)
    bounded = validated_list[:effective_cap]
    projected_items = [project_record(item, domain=domain, audience=audience).data for item in bounded]

    return RefinedCollectionProjection(
        domain=domain,
        audience=audience,
        items=projected_items,
        total_input_count=total_count,
        included_count=len(projected_items),
        truncated_count=max(0, total_count - len(projected_items)),
        policy_max_items=effective_cap,
    )
