from datetime import datetime
import hashlib
import logging
import math
from typing import Any
from urllib.parse import urlsplit

from pydantic import BaseModel, ValidationError

from app.agent.confirmations import ConfirmationError, PendingConfirmation, confirmation_store
from app.core.auth import AuthenticatedCustomer
from app.core.config import settings
from app.integrations.dripzoid_client import (
    DripzoidAuthError,
    DripzoidClientError,
    DripzoidNotFoundError,
    DripzoidUpstreamError,
    DripzoidValidationError,
    dripzoid_client,
)
from app.schemas.agent import (
    AddToCartArgs,
    AddToWishlistArgs,
    GetFashionRecommendationsArgs,
    GetOrderDetailsArgs,
    GetOrderHistoryArgs,
    GetOrderStatusArgs,
    GetProductDetailsArgs,
    RemoveFromCartArgs,
    RemoveFromWishlistArgs,
    RequestCheckoutHandoffArgs,
    SearchProductsArgs,
    TrackOrderArgs,
    UpdateCartArgs,
    ViewCartArgs,
    ViewWishlistArgs,
)
from app.services.rag_service import retrieve_context

logger = logging.getLogger(__name__)

TOOL_ARG_MODELS: dict[str, type[BaseModel]] = {
    "search_products": SearchProductsArgs,
    "get_product_details": GetProductDetailsArgs,
    "get_fashion_recommendations": GetFashionRecommendationsArgs,
    "view_cart": ViewCartArgs,
    "add_to_cart": AddToCartArgs,
    "update_cart": UpdateCartArgs,
    "remove_from_cart": RemoveFromCartArgs,
    "view_wishlist": ViewWishlistArgs,
    "add_to_wishlist": AddToWishlistArgs,
    "remove_from_wishlist": RemoveFromWishlistArgs,
    "get_order_history": GetOrderHistoryArgs,
    "get_order_details": GetOrderDetailsArgs,
    "get_order_status": GetOrderStatusArgs,
    "track_order": TrackOrderArgs,
    "request_checkout_handoff": RequestCheckoutHandoffArgs,
}

TOOL_DESCRIPTIONS: dict[str, str] = {
    "search_products": "Search Dripzoid products by query, category, price, color, size, and stock.",
    "get_product_details": "Get live price, stock, sizes, and colors for product_id.",
    "get_fashion_recommendations": "Get outfit/styling tips and matching Dripzoid products.",
    "view_cart": "View customer cart items, stock, and subtotal.",
    "add_to_cart": "Propose adding product_id (qty, size, color) to cart; requires confirmation.",
    "update_cart": "Propose updating quantity for cart_id; requires confirmation.",
    "remove_from_cart": "Propose removing cart_id from cart; requires confirmation.",
    "view_wishlist": "View customer wishlist items.",
    "add_to_wishlist": "Propose saving product_id to wishlist; requires confirmation.",
    "remove_from_wishlist": "Propose removing product_id from wishlist; requires confirmation.",
    "get_order_history": "List recent customer orders, statuses, totals, and shipments.",
    "get_order_details": "Get order details by ID, DRIP orderNumber, or 'latest'.",
    "get_order_status": "Check order and shipment status by ID, DRIP orderNumber, or 'latest'.",
    "track_order": "Get courier tracking, AWB, URL, and scan events by ID, DRIP orderNumber, or 'latest'.",
    "request_checkout_handoff": "Propose Dripzoid checkout handoff; requires confirmation.",
}


def _compact_parameter_schema(prop_schema: dict[str, Any]) -> dict[str, Any]:
    """Remove redundant Pydantic metadata while preserving types, constraints, and nullability."""
    cleaned: dict[str, Any] = {}
    any_of = prop_schema.get("anyOf")
    if isinstance(any_of, list):
        non_null = [branch for branch in any_of if isinstance(branch, dict) and branch.get("type") != "null"]
        has_null = any(isinstance(branch, dict) and branch.get("type") == "null" for branch in any_of)
        if len(non_null) == 1:
            base = dict(non_null[0])
            base_type = base.get("type")
            if has_null and isinstance(base_type, str):
                base["type"] = [base_type, "null"]
            for k, v in base.items():
                if k != "title":
                    cleaned[k] = v
        else:
            cleaned["anyOf"] = any_of

    for key, val in prop_schema.items():
        if key in {"title", "anyOf"}:
            continue
        if key == "default" and val is None:
            continue
        if key not in cleaned:
            cleaned[key] = val
    return cleaned


def _compact_parameters_schema(json_schema: dict[str, Any]) -> dict[str, Any]:
    compacted: dict[str, Any] = {
        "type": json_schema.get("type", "object"),
        "properties": {},
    }
    raw_props = json_schema.get("properties")
    if isinstance(raw_props, dict):
        for prop_name, prop_def in raw_props.items():
            compacted["properties"][prop_name] = (
                _compact_parameter_schema(prop_def) if isinstance(prop_def, dict) else prop_def
            )
    if json_schema.get("required"):
        compacted["required"] = list(json_schema["required"])
    return compacted


def get_openai_tool_schemas() -> list[dict[str, Any]]:
    """Build OpenAI/Groq-compatible compact tool schema definitions from Pydantic models."""
    schemas = []
    for name, model in TOOL_ARG_MODELS.items():
        json_schema = _compact_parameters_schema(model.model_json_schema())
        schemas.append(
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": TOOL_DESCRIPTIONS[name],
                    "parameters": json_schema,
                },
            }
        )
    return schemas


def validate_tool_args(tool_name: str, raw_args: dict[str, Any]) -> BaseModel:
    model = TOOL_ARG_MODELS.get(tool_name)
    if model is None:
        raise ValueError(f"Unknown tool '{tool_name}'")
    try:
        return model.model_validate(raw_args)
    except ValidationError as exc:
        raise ValueError(f"Invalid arguments for '{tool_name}': {exc.errors()}") from exc


def _normalize_product(product: dict[str, Any]) -> dict[str, Any]:
    images = product.get("images")
    if not isinstance(images, list):
        images = [product["image"]] if product.get("image") else []
    colors = product.get("colors")
    if not isinstance(colors, list):
        colors = [colors] if isinstance(colors, str) and colors else []
    sizes = product.get("sizes")
    if not isinstance(sizes, list):
        sizes = []

    category_val = product.get("category")
    if isinstance(category_val, dict):
        category_val = category_val.get("category")

    return {
        "id": product.get("id") or product.get("product_id"),
        "name": product.get("name"),
        "slug": product.get("slug"),
        "price": product.get("price"),
        "actualPrice": product.get("actualPrice"),
        "originalPrice": product.get("originalPrice"),
        "category": category_val,
        "subcategory": product.get("subcategory"),
        "colors": colors,
        "sizes": sizes,
        "sizeStock": product.get("sizeStock") or {},
        "stock": product.get("stock"),
        "totalStock": product.get("totalStock"),
        "image": images[0] if images else product.get("image"),
        "images": images[:3],
        "rating": product.get("rating"),
        "semanticScore": product.get("semanticScore"),
    }


def _deduplicate_products(products: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: dict[str, dict[str, Any]] = {}
    for item in products:
        pid = str(item.get("id") or "")
        if not pid:
            continue
        if pid not in seen:
            seen[pid] = item
    return list(seen.values())


def _coerce_nonneg_int(value: Any, *, field_name: str, default: int | None = None) -> int:
    if value is None:
        if default is not None:
            return default
        raise DripzoidUpstreamError(f"Malformed {field_name} from commerce service")
    if isinstance(value, bool):
        raise DripzoidUpstreamError(f"Malformed {field_name} from commerce service")
    if isinstance(value, int):
        if value < 0:
            raise DripzoidUpstreamError(f"Negative {field_name} from commerce service")
        return value
    if isinstance(value, float):
        if not math.isfinite(value) or value < 0 or not value.is_integer():
            raise DripzoidUpstreamError(f"Malformed {field_name} from commerce service")
        return int(value)
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            if default is not None:
                return default
            raise DripzoidUpstreamError(f"Malformed {field_name} from commerce service")
        try:
            parsed = float(stripped) if "." in stripped else int(stripped)
        except ValueError as exc:
            raise DripzoidUpstreamError(f"Malformed {field_name} from commerce service") from exc
        return _coerce_nonneg_int(parsed, field_name=field_name)
    raise DripzoidUpstreamError(f"Malformed {field_name} from commerce service")


def _coerce_price(value: Any, *, field_name: str = "price", default: float | None = None) -> float:
    if value is None:
        if default is not None:
            return default
        raise DripzoidUpstreamError(f"Malformed {field_name} from commerce service")
    if isinstance(value, bool):
        raise DripzoidUpstreamError(f"Malformed {field_name} from commerce service")
    if isinstance(value, (int, float)):
        numeric = float(value)
    elif isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            if default is not None:
                return default
            raise DripzoidUpstreamError(f"Malformed {field_name} from commerce service")
        try:
            numeric = float(stripped)
        except ValueError as exc:
            raise DripzoidUpstreamError(f"Malformed {field_name} from commerce service") from exc
    else:
        raise DripzoidUpstreamError(f"Malformed {field_name} from commerce service")
    if not math.isfinite(numeric) or numeric < 0:
        raise DripzoidUpstreamError(f"Malformed {field_name} from commerce service")
    return round(numeric, 2)


def _canonical_choice(value: str | None, candidates: list[Any]) -> str | None:
    if not value:
        return None
    target = value.strip().lower()
    for candidate in candidates:
        cand_str = str(candidate).strip()
        if cand_str and cand_str.lower() == target:
            return cand_str
    return None


def _available_in_stock_sizes(product: dict[str, Any]) -> list[str]:
    size_stock = product.get("sizeStock")
    if isinstance(size_stock, dict) and size_stock:
        available = []
        for k, v in size_stock.items():
            qty = _coerce_nonneg_int(v, field_name="sizeStock", default=0)
            if qty > 0:
                available.append(str(k))
        return available
    return [str(s) for s in (product.get("sizes") or []) if str(s).strip()]


def _product_stock_for_size(product: dict[str, Any], selected_size: str | None) -> int:
    size_stock = product.get("sizeStock")
    if selected_size and isinstance(size_stock, dict) and size_stock:
        for size_key, qty in size_stock.items():
            if str(size_key).strip().lower() == selected_size.strip().lower():
                return _coerce_nonneg_int(qty, field_name="sizeStock", default=0)
        return -1  # Indicates size does not exist
    if selected_size and product.get("sizes"):
        if _canonical_choice(selected_size, product.get("sizes") or []) is None:
            return -1
    raw_stock = product.get("stock") if product.get("stock") is not None else product.get("totalStock")
    return _coerce_nonneg_int(raw_stock, field_name="stock", default=0)


def _product_has_color(product: dict[str, Any], selected_color: str) -> bool:
    colors = product.get("colors") or []
    if not isinstance(colors, list) or not colors:
        return True
    target = selected_color.strip().lower()
    return any(str(c).strip().lower() == target for c in colors)


def _normalize_cart_item(item: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(item, dict):
        raise DripzoidUpstreamError("Malformed cart item from commerce service")
    cart_id = str(item.get("cart_id") or item.get("id") or "").strip()
    product_id = str(item.get("product_id") or item.get("productId") or "").strip()
    if not cart_id or not product_id:
        raise DripzoidUpstreamError("Cart item missing required identifiers from commerce service")
    quantity = _coerce_nonneg_int(item.get("quantity"), field_name="cart quantity")
    price = _coerce_price(item.get("price"), field_name="cart price", default=0.0)
    stock = _coerce_nonneg_int(item.get("stock"), field_name="cart stock", default=0)
    return {
        "cart_id": cart_id,
        "product_id": product_id,
        "quantity": quantity,
        "selectedSize": item.get("selectedSize") if "selectedSize" in item else item.get("size"),
        "selectedColor": item.get("selectedColor") if "selectedColor" in item else item.get("color"),
        "name": item.get("name") or item.get("product_name") or "Product",
        "price": price,
        "images": item.get("images") if isinstance(item.get("images"), list) else [],
        "stock": stock,
    }


def _normalize_wishlist_item(item: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(item, dict):
        raise DripzoidUpstreamError("Malformed wishlist item from commerce service")
    product_id = str(item.get("product_id") or item.get("productId") or "").strip()
    if not product_id:
        raise DripzoidUpstreamError("Wishlist item missing product identifier from commerce service")
    price = _coerce_price(item.get("price"), field_name="wishlist price", default=0.0)
    return {
        "id": item.get("id"),
        "product_id": product_id,
        "name": item.get("name") or "Product",
        "price": price,
        "images": item.get("images") if isinstance(item.get("images"), list) else [],
        "created_at": item.get("created_at") or item.get("createdAt"),
    }


def _find_matching_cart_qty(
    cart_items: list[dict[str, Any]],
    *,
    product_id: str,
    selected_size: str | None,
    selected_color: str | None,
) -> int:
    norm_size = (selected_size or "").strip().lower()
    norm_color = (selected_color or "").strip().lower()
    total = 0
    for item in cart_items:
        norm_item = _normalize_cart_item(item)
        if norm_item["product_id"] != product_id:
            continue
        item_size = str(norm_item.get("selectedSize") or "").strip().lower()
        item_color = str(norm_item.get("selectedColor") or "").strip().lower()
        if item_size == norm_size and item_color == norm_color:
            total += norm_item["quantity"]
    return total


async def _run_search_products(args: SearchProductsArgs) -> dict[str, Any]:
    raw_items = await dripzoid_client.search_products(
        query=args.query,
        limit=min(args.limit * 2, 40),
        min_price=args.min_price,
        max_price=args.max_price,
        category=args.category,
    )

    normalized = _deduplicate_products([_normalize_product(p) for p in raw_items if isinstance(p, dict)])

    post_filtered = []
    filtered = normalized
    if args.color:
        target_color = args.color.strip().lower()
        filtered = [
            p for p in filtered
            if any(target_color in str(c).lower() for c in (p.get("colors") or []))
        ]
        post_filtered.append("color")

    if args.size:
        target_size = args.size.strip().lower()
        size_matches = []
        for p in filtered:
            size_stock = p.get("sizeStock") or {}
            if isinstance(size_stock, dict) and size_stock:
                matched_qty = next(
                    (int(v or 0) for k, v in size_stock.items() if str(k).strip().lower() == target_size),
                    0,
                )
                if matched_qty > 0:
                    size_matches.append(p)
            elif any(str(s).strip().lower() == target_size for s in (p.get("sizes") or [])):
                size_matches.append(p)
        filtered = size_matches
        post_filtered.append("size")

    if args.min_price is not None:
        filtered = [p for p in filtered if p.get("price") is not None and float(p["price"]) >= args.min_price]
        if "min_price" not in post_filtered:
            post_filtered.append("min_price")

    if args.max_price is not None:
        filtered = [p for p in filtered if p.get("price") is not None and float(p["price"]) <= args.max_price]
        if "max_price" not in post_filtered:
            post_filtered.append("max_price")

    if args.in_stock_only:
        def _has_stock(p: dict[str, Any]) -> bool:
            raw_stock = p.get("stock")
            if raw_stock is not None:
                return int(raw_stock) > 0
            if p.get("totalStock") is not None:
                return int(p["totalStock"]) > 0
            size_stock = p.get("sizeStock") or {}
            if isinstance(size_stock, dict) and size_stock:
                return sum(int(v or 0) for v in size_stock.values()) > 0
            return False

        filtered = [p for p in filtered if _has_stock(p)]
        post_filtered.append("in_stock_only")

    results = filtered[: args.limit]
    return {
        "status": "success",
        "count": len(results),
        "products": results,
        "filter_report": {
            "backend_applied": [
                k for k, v in (
                    ("category", args.category),
                    ("min_price", args.min_price),
                    ("max_price", args.max_price),
                )
                if v is not None
            ],
            "post_filtered": post_filtered,
        },
    }


class _AmbiguousOrderError(Exception):
    def __init__(self, message: str, candidates: list[dict[str, Any]]):
        super().__init__(message)
        self.candidates = candidates


def _parse_iso_timestamp(value: Any) -> float:
    if not isinstance(value, str) or not value.strip():
        return 0.0
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        return datetime.fromisoformat(text).timestamp()
    except ValueError:
        for fmt in ("%Y-%m-%d %H:%M:%S", "%d-%m-%Y %H:%M:%S", "%d-%m-%Y %H:%M"):
            try:
                return datetime.strptime(text, fmt).timestamp()
            except ValueError:
                continue
        return 0.0


def _order_has_detail_fields(order: dict[str, Any]) -> bool:
    return isinstance(order, dict) and "shipment" in order and "items" in order


def _customer_cache_scope(
    turn_cache: dict[str, Any] | None,
    customer: AuthenticatedCustomer,
) -> dict[str, Any] | None:
    """Scope any mutable turn cache strictly to the verified customer identity and token."""
    if turn_cache is None:
        return None
    tok_hash = hashlib.sha256(customer.raw_token.encode("utf-8")).hexdigest()[:12]
    scope_key = f"cust:{customer.user_id}:{tok_hash}"
    return turn_cache.setdefault(scope_key, {})


def _cache_resolved_order(cust_cache: dict[str, Any] | None, order: dict[str, Any]) -> None:
    if cust_cache is None or not isinstance(order, dict) or not order.get("id"):
        return
    if not _order_has_detail_fields(order):
        return
    by_ref = cust_cache.setdefault("orders_by_ref", {})
    by_ref[str(order["id"])] = order
    if order.get("orderNumber"):
        by_ref[str(order["orderNumber"]).strip().lower()] = order


def _sanitize_order_for_agent(order: dict[str, Any]) -> dict[str, Any]:
    """Return a clean copy of a scrubbed order without internal routing flags."""
    if not isinstance(order, dict):
        return {}
    clean = dict(order)
    shipment = clean.get("shipment")
    if isinstance(shipment, dict):
        clean_shipment = {k: v for k, v in shipment.items() if k not in {"id", "hasShiprocketOrder", "shiprocketOrderId", "pickupTokenNumber"}}
        clean["shipment"] = clean_shipment
    return clean


def _validate_tracking_url(raw_url: Any) -> str | None:
    if not isinstance(raw_url, str):
        return None
    cleaned = raw_url.strip()
    if not cleaned or any(ch.isspace() or ch in "<>\"'" for ch in cleaned):
        return None
    try:
        parsed = urlsplit(cleaned)
    except ValueError:
        return None
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.netloc:
        return None
    return cleaned


def _build_order_summary(order: dict[str, Any]) -> dict[str, Any]:
    shipment = order.get("shipment") if isinstance(order.get("shipment"), dict) else {}
    return {
        "id": order.get("id"),
        "orderNumber": order.get("orderNumber"),
        "createdAt": order.get("createdAt"),
        "totalAmount": order.get("totalAmount"),
        "paymentMethod": order.get("paymentMethod"),
        "paymentStatus": order.get("paymentStatus"),
        "orderStatus": order.get("status"),
        "shipmentStatus": shipment.get("shipmentStatus") if shipment else None,
        "deliveryDate": order.get("deliveryDate"),
        "courierName": shipment.get("courierName") if shipment else None,
        "trackingNumber": shipment.get("awbCode") if shipment else None,
        "itemCount": len(order.get("items") or []),
    }


def _explain_order_and_shipment_status(order_status: str | None, shipment_status: str | None) -> str:
    parts: list[str] = []
    if order_status:
        parts.append(f"Order status is '{order_status}'")
    if shipment_status:
        parts.append(f"shipment status is '{shipment_status}'")
    elif order_status and str(order_status).lower() in {"pending", "confirmed"}:
        parts.append("courier shipment details have not been assigned yet")
    return "; ".join(parts) + "." if parts else "Order status is unavailable."


def _pick_latest_order(orders: list[dict[str, Any]]) -> dict[str, Any]:
    valid_orders = [o for o in orders if isinstance(o, dict) and o.get("id")]
    if not valid_orders:
        raise DripzoidNotFoundError("You do not have any orders yet.")
    if len(valid_orders) == 1:
        return valid_orders[0]

    parsed_pairs = [(o, _parse_iso_timestamp(o.get("createdAt"))) for o in valid_orders]
    if any(ts <= 0.0 for _, ts in parsed_pairs):
        raise _AmbiguousOrderError(
            "Unable to determine the latest order because source order timestamps are incomplete. Please specify an order number.",
            [_build_order_summary(o) for o in valid_orders[:5]],
        )

    max_ts = max(ts for _, ts in parsed_pairs)
    newest_matches = [o for o, ts in parsed_pairs if ts == max_ts]
    if len(newest_matches) > 1:
        raise _AmbiguousOrderError(
            "Multiple orders share the exact latest timestamp. Please specify the order number you want.",
            [_build_order_summary(o) for o in newest_matches[:5]],
        )
    return newest_matches[0]


async def _get_recent_orders_cached(
    customer_token: str,
    *,
    max_pages: int = 3,
    page_limit: int = 20,
    cust_cache: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], bool]:
    requested_max = max_pages * page_limit
    if (
        cust_cache is not None
        and isinstance(cust_cache.get("recent_orders"), list)
        and (
            cust_cache.get("recent_orders_exhausted", False)
            or cust_cache.get("recent_orders_capacity", 0) >= requested_max
        )
    ):
        return cust_cache["recent_orders"][:requested_max], bool(cust_cache.get("recent_orders_truncated", False))

    collected: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    exhausted = False
    for page in range(1, max_pages + 1):
        res = await dripzoid_client.get_orders(customer_token, page=page, limit=page_limit)
        batch = res.get("orders") or []
        if not isinstance(batch, list) or not batch:
            exhausted = True
            break
        for order in batch:
            if not isinstance(order, dict):
                continue
            oid = str(order.get("id") or "")
            if oid and oid in seen_ids:
                continue
            if oid:
                seen_ids.add(oid)
            collected.append(order)
            if _order_has_detail_fields(order):
                _cache_resolved_order(cust_cache, order)
        if len(batch) < page_limit:
            exhausted = True
            break

    truncated = not exhausted and len(collected) >= requested_max
    if cust_cache is not None:
        cust_cache["recent_orders"] = collected
        cust_cache["recent_orders_capacity"] = requested_max
        cust_cache["recent_orders_exhausted"] = exhausted
        cust_cache["recent_orders_truncated"] = truncated
    return collected, truncated


async def _resolve_order(
    customer: AuthenticatedCustomer,
    order_id_or_number: str | None,
    *,
    cust_cache: dict[str, Any] | None = None,
) -> dict[str, Any]:
    customer_token = customer.raw_token
    ref = (order_id_or_number or "").strip()
    by_ref = cust_cache.get("orders_by_ref", {}) if cust_cache is not None else {}

    if not ref or ref.lower() == "latest":
        cached_latest = by_ref.get("latest")
        if isinstance(cached_latest, dict):
            return cached_latest
        recent, _ = await _get_recent_orders_cached(
            customer_token,
            max_pages=2,
            page_limit=20,
            cust_cache=cust_cache,
        )
        latest = _pick_latest_order(recent)
        if not _order_has_detail_fields(latest):
            latest = await dripzoid_client.get_order_by_id(customer_token, order_id=latest["id"])
        _cache_resolved_order(cust_cache, latest)
        if cust_cache is not None and _order_has_detail_fields(latest):
            cust_cache.setdefault("orders_by_ref", {})["latest"] = latest
        return latest

    cached = by_ref.get(ref) or by_ref.get(ref.lower())
    if isinstance(cached, dict):
        return cached

    if ref.upper().startswith("DRIP-"):
        recent, truncated = await _get_recent_orders_cached(
            customer_token,
            max_pages=3,
            page_limit=20,
            cust_cache=cust_cache,
        )
        matches = [
            o
            for o in recent
            if str(o.get("orderNumber", "")).strip().lower() == ref.lower()
        ]
        if len(matches) == 1:
            matched = matches[0]
            if not _order_has_detail_fields(matched):
                matched = await dripzoid_client.get_order_by_id(customer_token, order_id=matched["id"])
            _cache_resolved_order(cust_cache, matched)
            return matched
        if len(matches) > 1:
            raise _AmbiguousOrderError(
                "Multiple orders matched that reference. Please specify the exact order ID.",
                [_build_order_summary(m) for m in matches[:5]],
            )
        suffix_hint = " within your most recent 60 orders" if truncated else ""
        raise DripzoidNotFoundError(f"Order '{ref}' was not found{suffix_hint}.")

    try:
        resolved = await dripzoid_client.get_order_by_id(customer_token, order_id=ref)
        _cache_resolved_order(cust_cache, resolved)
        return resolved
    except DripzoidNotFoundError:
        if len(ref) >= 4:
            recent, _ = await _get_recent_orders_cached(
                customer_token,
                max_pages=2,
                page_limit=20,
                cust_cache=cust_cache,
            )
            ref_low = ref.lower()
            exact_matches = [
                o
                for o in recent
                if str(o.get("orderNumber") or "").strip().lower() == ref_low
                or str(o.get("id") or "").strip().lower() == ref_low
            ]
            suffix_matches = [
                o
                for o in recent
                if str(o.get("orderNumber") or "").lower().endswith(f"-{ref_low}")
                or str(o.get("id") or "").lower().endswith(ref_low)
            ]
            substring_matches = [
                o
                for o in recent
                if ref_low in str(o.get("orderNumber") or "").lower()
                or ref_low in str(o.get("id") or "").lower()
            ]
            candidates = exact_matches or suffix_matches or substring_matches
            if len(candidates) == 1:
                chosen = candidates[0]
                if not _order_has_detail_fields(chosen):
                    chosen = await dripzoid_client.get_order_by_id(customer_token, order_id=chosen["id"])
                _cache_resolved_order(cust_cache, chosen)
                return chosen
            if len(candidates) > 1:
                raise _AmbiguousOrderError(
                    f"Multiple orders match '{ref}'. Ask the customer which order number they want to inspect.",
                    [_build_order_summary(c) for c in candidates[:5]],
                )
        raise


def _extract_tracking_summary(
    order: dict[str, Any],
    live_tracking: dict[str, Any] | None = None,
) -> dict[str, Any]:
    shipment = order.get("shipment") if isinstance(order.get("shipment"), dict) else {}

    tracking_data: dict[str, Any] = {}
    if isinstance(live_tracking, dict):
        if isinstance(live_tracking.get("tracking_data"), dict):
            tracking_data = live_tracking["tracking_data"]
        elif isinstance(live_tracking.get("data"), dict) and isinstance(live_tracking["data"].get("tracking_data"), dict):
            tracking_data = live_tracking["data"]["tracking_data"]
        elif isinstance(live_tracking.get("track_data"), dict):
            tracking_data = live_tracking["track_data"]
        else:
            tracking_data = live_tracking

    track_summary = {}
    shipment_track = tracking_data.get("shipment_track")
    if isinstance(shipment_track, list) and shipment_track and isinstance(shipment_track[0], dict):
        track_summary = shipment_track[0]
    elif isinstance(shipment_track, dict):
        track_summary = shipment_track

    raw_live_events = tracking_data.get("shipment_track_activities")
    if not isinstance(raw_live_events, list) and isinstance(track_summary.get("activities"), list):
        raw_live_events = track_summary.get("activities")

    normalized_events: list[dict[str, Any]] = []
    if isinstance(raw_live_events, list) and raw_live_events:
        for evt in raw_live_events:
            if not isinstance(evt, dict):
                continue
            normalized_events.append(
                {
                    "status": evt.get("sr-status-label") or evt.get("status") or evt.get("current_status"),
                    "activity": evt.get("activity") or evt.get("note") or evt.get("details"),
                    "location": evt.get("location") or evt.get("city"),
                    "timestamp": evt.get("date") or evt.get("scan_timestamp") or evt.get("scanTimestamp"),
                }
            )
    else:
        for evt in shipment.get("trackingEvents") or []:
            if not isinstance(evt, dict):
                continue
            normalized_events.append(
                {
                    "status": evt.get("status"),
                    "activity": evt.get("activity"),
                    "location": evt.get("location"),
                    "timestamp": evt.get("scanTimestamp") or evt.get("createdAt"),
                }
            )

    # Sort events newest-first using parsed timestamps, keeping stable order for ties/missing timestamps
    if len(normalized_events) > 1:
        indexed = list(enumerate(normalized_events))
        indexed.sort(
            key=lambda pair: (_parse_iso_timestamp(pair[1].get("timestamp")), -pair[0]),
            reverse=True,
        )
        normalized_events = [pair[1] for pair in indexed]

    raw_url = (
        tracking_data.get("track_url")
        or track_summary.get("track_url")
        or (live_tracking.get("track_url") if isinstance(live_tracking, dict) else None)
    )
    tracking_url = _validate_tracking_url(raw_url)

    tracking_number = (
        track_summary.get("awb_code")
        or tracking_data.get("awb_code")
        or shipment.get("awbCode")
    )
    courier_name = (
        track_summary.get("courier_name")
        or tracking_data.get("courier_name")
        or shipment.get("courierName")
    )
    shipment_status = (
        track_summary.get("current_status")
        or shipment.get("shipmentStatus")
    )

    latest_event = normalized_events[0] if normalized_events else None
    timestamps = {
        k: v
        for k, v in {
            "order_created_at": order.get("createdAt"),
            "assigned_at": shipment.get("assignedAt"),
            "pickup_scheduled_at": shipment.get("pickupScheduledAt"),
            "pickup_date": track_summary.get("pickup_date"),
            "estimated_delivery": track_summary.get("edd") or tracking_data.get("etd") or order.get("deliveryDate"),
            "delivered_at": track_summary.get("delivered_date"),
            "latest_event_at": latest_event.get("timestamp") if latest_event else None,
        }.items()
        if v is not None
    }

    return {
        "tracking_number": tracking_number or None,
        "courier_name": courier_name or None,
        "tracking_url": tracking_url,
        "shipment_status": shipment_status or None,
        "latest_event": latest_event,
        "timestamps": timestamps,
        "events": normalized_events[:10],
    }


def _checkout_handoff_url() -> str:
    for origin in settings.ALLOWED_ORIGINS:
        if origin.startswith("https://") and "dripzoid" in origin:
            return f"{origin.rstrip('/')}/checkout"
    return "https://dripzoid.yuvatejasainadh.me/checkout"


async def execute_automatic_tool(
    tool_name: str,
    validated_args: BaseModel,
    customer: AuthenticatedCustomer | None,
    *,
    turn_cache: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute read-only / automatic tools with normalized Dripzoid errors."""
    try:
        if tool_name == "search_products":
            assert isinstance(validated_args, SearchProductsArgs)
            return await _run_search_products(validated_args)

        if tool_name == "get_product_details":
            assert isinstance(validated_args, GetProductDetailsArgs)
            raw = await dripzoid_client.get_product_by_id(validated_args.product_id)
            return {"status": "success", "product": _normalize_product(raw)}

        if tool_name == "get_fashion_recommendations":
            assert isinstance(validated_args, GetFashionRecommendationsArgs)
            search_args = SearchProductsArgs(
                query=" ".join(
                    p for p in (validated_args.query, validated_args.occasion, validated_args.season) if p
                ),
                color=validated_args.color,
                limit=validated_args.limit,
            )
            search_res = await _run_search_products(search_args)
            kb_rec = await retrieve_context(query=validated_args.query, route="/recommendation")
            kb_outfit = await retrieve_context(query=validated_args.query, route="/outfit")
            kb_color = await retrieve_context(query=validated_args.query, route="/color") if validated_args.color else ""
            knowledge = "\n".join(part for part in (kb_rec, kb_outfit, kb_color) if part)
            return {
                "status": "success",
                "fashion_knowledge": knowledge,
                "products": search_res["products"],
                "count": search_res["count"],
            }

        assert customer is not None and customer.raw_token
        token = customer.raw_token
        cust_cache = _customer_cache_scope(turn_cache, customer)

        if tool_name == "view_cart":
            raw_items = await dripzoid_client.get_cart(token)
            items = [_normalize_cart_item(item) for item in raw_items]
            subtotal = round(sum(item["price"] * item["quantity"] for item in items), 2)
            item_count = sum(item["quantity"] for item in items)
            summary = (
                f"Cart has {item_count} item(s) across {len(items)} line item(s), subtotal ₹{subtotal:.2f}."
                if items
                else "Your shopping cart is currently empty."
            )
            return {
                "status": "success",
                "summary": summary,
                "items": items,
                "item_count": item_count,
                "subtotal": subtotal,
                "currency": "INR",
                "note": "Dripzoid automatically validates and adjusts cart stock on retrieval.",
            }

        if tool_name == "view_wishlist":
            raw_items = await dripzoid_client.get_wishlist(token)
            items = [_normalize_wishlist_item(item) for item in raw_items]
            summary = (
                f"Wishlist has {len(items)} saved item(s)."
                if items
                else "Your wishlist is currently empty."
            )
            return {
                "status": "success",
                "summary": summary,
                "count": len(items),
                "items": items,
            }

        if tool_name == "get_order_history":
            assert isinstance(validated_args, GetOrderHistoryArgs)
            res = await dripzoid_client.get_orders(
                token,
                page=validated_args.page,
                limit=validated_args.limit,
                status=validated_args.status,
            )
            raw_orders = res.get("orders") or []
            seen_ids: set[str] = set()
            orders: list[dict[str, Any]] = []
            for order in raw_orders:
                if not isinstance(order, dict):
                    continue
                oid = str(order.get("id") or "")
                if oid and oid in seen_ids:
                    continue
                if oid:
                    seen_ids.add(oid)
                orders.append(_sanitize_order_for_agent(order))
                if _order_has_detail_fields(order):
                    _cache_resolved_order(cust_cache, order)
            if cust_cache is not None and validated_args.page == 1 and not validated_args.status and orders:
                try:
                    cust_cache.setdefault("orders_by_ref", {})["latest"] = _pick_latest_order(
                        [o for o in raw_orders if isinstance(o, dict)]
                    )
                except _AmbiguousOrderError:
                    pass
            summaries = [_build_order_summary(o) for o in orders]
            payload: dict[str, Any] = {
                "status": "success",
                "count": len(orders),
                "empty": len(orders) == 0,
                "history_truncated": len(orders) >= validated_args.limit,
                "order_summaries": summaries,
                "orders": orders,
                "meta": res.get("meta") or {},
            }
            if not orders:
                payload["message"] = "You do not have any matching orders yet."
            elif payload["history_truncated"]:
                payload["note"] = "Showing up to the requested limit; older orders may exist on earlier pages."
            return payload

        if tool_name == "get_order_details":
            assert isinstance(validated_args, GetOrderDetailsArgs)
            order = await _resolve_order(
                customer,
                validated_args.order_id_or_number,
                cust_cache=cust_cache,
            )
            clean_order = _sanitize_order_for_agent(order)
            return {
                "status": "success",
                "order": clean_order,
                "tracking_summary": _extract_tracking_summary(clean_order) if clean_order.get("shipment") else None,
            }

        if tool_name == "get_order_status":
            assert isinstance(validated_args, GetOrderStatusArgs)
            order = await _resolve_order(
                customer,
                validated_args.order_id_or_number,
                cust_cache=cust_cache,
            )
            clean_order = _sanitize_order_for_agent(order)
            shipment = clean_order.get("shipment") or {}
            order_status = clean_order.get("status")
            shipment_status = shipment.get("shipmentStatus") if isinstance(shipment, dict) else None
            tracking_summary = _extract_tracking_summary(clean_order) if shipment else None
            return {
                "status": "success",
                "order_id": clean_order.get("id"),
                "order_number": clean_order.get("orderNumber"),
                "created_at": clean_order.get("createdAt"),
                "order_status": order_status,
                "shipment_status": shipment_status,
                "status_explanation": _explain_order_and_shipment_status(order_status, shipment_status),
                "payment_method": clean_order.get("paymentMethod"),
                "payment_status": clean_order.get("paymentStatus"),
                "delivery_date": clean_order.get("deliveryDate"),
                "latest_tracking_event": tracking_summary.get("latest_event") if tracking_summary else None,
                "can_cancel": str(order_status or "").lower() in {"pending", "confirmed", "packed"},
                "source_note": "Read-only order inquiry derived from Dripzoid order details endpoint (cancellation via chat is not supported).",
            }

        if tool_name == "track_order":
            assert isinstance(validated_args, TrackOrderArgs)
            order = await _resolve_order(
                customer,
                validated_args.order_id_or_number,
                cust_cache=cust_cache,
            )
            order_id = str(order["id"])
            raw_shipment = order.get("shipment")
            clean_order = _sanitize_order_for_agent(order)
            shipment = clean_order.get("shipment") or {}
            local_summary = _extract_tracking_summary(clean_order)

            cache_key = f"track:{order_id}"
            if cust_cache is not None and isinstance(cust_cache.get(cache_key), dict):
                return cust_cache[cache_key]

            if isinstance(raw_shipment, dict) and raw_shipment.get("hasShiprocketOrder") is False:
                return {
                    "status": "unavailable",
                    "tracking_available": False,
                    "shipment_created": bool(shipment),
                    "awb_assigned": bool(local_summary.get("tracking_number")),
                    "order_id": clean_order.get("id"),
                    "order_number": clean_order.get("orderNumber"),
                    "order_status": clean_order.get("status"),
                    "shipment_status": local_summary.get("shipment_status"),
                    "local_shipment": shipment or None,
                    "tracking_summary": local_summary,
                    "reason": "Shipment not created yet with the courier.",
                }

            try:
                live_tracking = await dripzoid_client.track_order(token, order_id=order_id)
                tracking_summary = _extract_tracking_summary(clean_order, live_tracking)
                awb_assigned = bool(tracking_summary.get("tracking_number"))
                has_events = bool(tracking_summary.get("events"))
                has_tracking = bool(
                    awb_assigned
                    or tracking_summary.get("tracking_url")
                    or has_events
                    or tracking_summary.get("shipment_status")
                )
                result: dict[str, Any] = {
                    "status": "success",
                    "tracking_available": has_tracking,
                    "shipment_created": True,
                    "awb_assigned": awb_assigned,
                    "has_tracking_events": has_events,
                    "order_id": clean_order.get("id"),
                    "order_number": clean_order.get("orderNumber"),
                    "order_status": clean_order.get("status"),
                    "shipment_status": tracking_summary.get("shipment_status"),
                    "tracking_summary": tracking_summary,
                    "shipment": shipment or None,
                }
                if not awb_assigned and not has_events:
                    result["note"] = "Shipment has been created, but AWB and tracking events are not available from the courier yet."
                if cust_cache is not None and has_tracking:
                    cust_cache[cache_key] = result
                return result
            except DripzoidAuthError:
                raise
            except DripzoidNotFoundError:
                raise
            except DripzoidValidationError as exc:
                if "order not found" in str(exc).lower():
                    raise DripzoidNotFoundError("Order not found") from exc
                # Never fabricate live tracking if Shiprocket hasn't assigned shipment yet
                return {
                    "status": "unavailable",
                    "tracking_available": False,
                    "shipment_created": bool(shipment),
                    "awb_assigned": bool(local_summary.get("tracking_number")),
                    "order_id": clean_order.get("id"),
                    "order_number": clean_order.get("orderNumber"),
                    "order_status": clean_order.get("status"),
                    "shipment_status": local_summary.get("shipment_status"),
                    "local_shipment": shipment or None,
                    "tracking_summary": local_summary,
                    "reason": str(exc),
                }
            except DripzoidClientError as exc:
                # Never fabricate live tracking if Shiprocket returns an upstream/network error
                return {
                    "status": "unavailable",
                    "tracking_available": False,
                    "shipment_created": bool(shipment),
                    "awb_assigned": bool(local_summary.get("tracking_number")),
                    "order_id": clean_order.get("id"),
                    "order_number": clean_order.get("orderNumber"),
                    "order_status": clean_order.get("status"),
                    "shipment_status": local_summary.get("shipment_status"),
                    "local_shipment": shipment or None,
                    "tracking_summary": local_summary,
                    "reason": str(exc),
                }

        return {"status": "error", "error": f"Unsupported automatic tool '{tool_name}'"}

    except _AmbiguousOrderError as exc:
        return {
            "status": "error",
            "ambiguous": True,
            "error": str(exc),
            "candidates": exc.candidates,
            "instruction": "Ask the customer to select the intended order number before proceeding.",
        }
    except DripzoidClientError as exc:
        return {"status": "unavailable" if exc.status_code >= 500 else "error", "error": str(exc)}


async def prepare_confirmation_request(
    *,
    tool_name: str,
    validated_args: BaseModel,
    customer: AuthenticatedCustomer,
    conversation_id: str,
) -> PendingConfirmation:
    """
    Validate live state from Dripzoid BEFORE creating a server-side confirmation token.
    Executes zero mutations.
    """
    token = customer.raw_token

    if tool_name == "add_to_cart":
        assert isinstance(validated_args, AddToCartArgs)
        raw_product = await dripzoid_client.get_product_by_id(validated_args.product_id)
        product = _normalize_product(raw_product)
        product_name = str(product.get("name") or validated_args.product_id)
        price = _coerce_price(product.get("price"), field_name="product price", default=0.0)

        sizes = product.get("sizes") or []
        size_candidates = list((product.get("sizeStock") or {}).keys()) or list(sizes)
        in_stock_sizes = _available_in_stock_sizes(product)
        colors = product.get("colors") or []

        # If every available variant/total is out of stock, fail clearly upfront
        overall_stock = _product_stock_for_size(product, None)
        if (sizes or product.get("sizeStock")) and not in_stock_sizes:
            raise ConfirmationError(
                f"{product_name} is currently out of stock across all sizes.",
                status_code=400,
                error_code="out_of_stock",
            )
        if not sizes and not product.get("sizeStock") and overall_stock <= 0:
            raise ConfirmationError(
                f"{product_name} is currently out of stock.",
                status_code=400,
                error_code="out_of_stock",
            )

        selected_size = validated_args.selected_size
        if sizes and not selected_size:
            raise ConfirmationError(
                f"Please select a size for {product_name} (available: {', '.join(in_stock_sizes or sizes)}).",
                status_code=400,
                error_code="missing_variant",
            )
        if selected_size and size_candidates:
            canonical_size = _canonical_choice(selected_size, size_candidates)
            if canonical_size is None:
                raise ConfirmationError(
                    f"Size '{selected_size}' is not available for {product_name} "
                    f"(available: {', '.join(in_stock_sizes or size_candidates)}).",
                    status_code=400,
                    error_code="invalid_variant",
                )
            selected_size = canonical_size

        selected_color = validated_args.selected_color
        if len(colors) > 1 and not selected_color:
            raise ConfirmationError(
                f"Please select a color for {product_name} (available: {', '.join(str(c) for c in colors)}).",
                status_code=400,
                error_code="missing_variant",
            )
        if selected_color:
            if not _product_has_color(product, selected_color):
                raise ConfirmationError(
                    f"Color '{selected_color}' is not available for {product_name} "
                    f"(available: {', '.join(str(c) for c in colors)}).",
                    status_code=400,
                    error_code="invalid_variant",
                )
            canonical_color = _canonical_choice(selected_color, colors)
            if canonical_color:
                selected_color = canonical_color

        avail = _product_stock_for_size(product, selected_size)
        if avail < 0:
            raise ConfirmationError(
                f"Size '{selected_size}' is not available for {product_name}.",
                status_code=400,
                error_code="invalid_variant",
            )
        if avail <= 0:
            size_label = f" in size {selected_size}" if selected_size else ""
            raise ConfirmationError(
                f"{product_name}{size_label} is currently out of stock.",
                status_code=400,
                error_code="out_of_stock",
            )

        cart_items = await dripzoid_client.get_cart(token)
        existing_qty = _find_matching_cart_qty(
            cart_items,
            product_id=validated_args.product_id,
            selected_size=selected_size,
            selected_color=selected_color,
        )
        final_qty = existing_qty + validated_args.quantity
        if final_qty > avail:
            if existing_qty > 0:
                raise ConfirmationError(
                    f"Only {avail} units available for {product_name} "
                    f"(you already have {existing_qty} in your cart).",
                    status_code=400,
                    error_code="insufficient_stock",
                )
            raise ConfirmationError(
                f"Only {max(0, avail)} units available for {product_name}.",
                status_code=400,
                error_code="insufficient_stock",
            )

        canonical_args = validated_args.model_copy(
            update={"selected_size": selected_size, "selected_color": selected_color}
        )
        summary = f"Add {canonical_args.quantity}x {product_name}"
        if selected_size:
            summary += f" (Size: {selected_size})"
        if selected_color:
            summary += f" (Color: {selected_color})"
        summary += f" at ₹{price:.2f} each to your cart"
        if existing_qty > 0:
            summary += f" (currently {existing_qty} in cart; new total quantity: {final_qty})"

        return confirmation_store.create(
            user_id=customer.user_id,
            conversation_id=conversation_id,
            tool_name=tool_name,
            action_summary=summary,
            arguments=canonical_args.model_dump(),
            expected_price=price,
            available_stock=avail,
        )

    if tool_name == "update_cart":
        assert isinstance(validated_args, UpdateCartArgs)
        raw_items = await dripzoid_client.get_cart(token)
        cart_items = [_normalize_cart_item(item) for item in raw_items]
        target = next((item for item in cart_items if item["cart_id"] == validated_args.cart_id), None)
        if not target:
            by_product = [item for item in cart_items if item["product_id"] == validated_args.cart_id]
            if by_product:
                raise ConfirmationError(
                    "Cart item ID not found. Call view_cart first to get the exact cart_id rather than product_id.",
                    status_code=404,
                    error_code="not_found",
                )
            raise ConfirmationError("Cart item not found in your cart.", status_code=404, error_code="not_found")

        avail = target["stock"]
        if avail <= 0:
            raise ConfirmationError(
                f"{target['name']} is currently out of stock.",
                status_code=400,
                error_code="out_of_stock",
            )
        if validated_args.quantity > avail:
            raise ConfirmationError(
                f"Only {avail} units available for {target['name']}.",
                status_code=400,
                error_code="insufficient_stock",
            )

        price = target["price"]
        return confirmation_store.create(
            user_id=customer.user_id,
            conversation_id=conversation_id,
            tool_name=tool_name,
            action_summary=f"Update quantity of {target['name']} to {validated_args.quantity}",
            arguments=validated_args.model_dump(),
            expected_price=price,
            available_stock=avail,
        )

    if tool_name == "remove_from_cart":
        assert isinstance(validated_args, RemoveFromCartArgs)
        raw_items = await dripzoid_client.get_cart(token)
        cart_items = [_normalize_cart_item(item) for item in raw_items]
        target = next((item for item in cart_items if item["cart_id"] == validated_args.cart_id), None)
        if not target:
            by_product = [item for item in cart_items if item["product_id"] == validated_args.cart_id]
            if by_product:
                raise ConfirmationError(
                    "Cart item ID not found. Call view_cart first to get the exact cart_id rather than product_id.",
                    status_code=404,
                    error_code="not_found",
                )
            raise ConfirmationError("Cart item not found in your cart.", status_code=404, error_code="not_found")

        return confirmation_store.create(
            user_id=customer.user_id,
            conversation_id=conversation_id,
            tool_name=tool_name,
            action_summary=f"Remove {target['name']} from your cart",
            arguments=validated_args.model_dump(),
            expected_price=target["price"],
        )

    if tool_name == "add_to_wishlist":
        assert isinstance(validated_args, AddToWishlistArgs)
        raw_product = await dripzoid_client.get_product_by_id(validated_args.product_id)
        product = _normalize_product(raw_product)
        product_name = str(product.get("name") or validated_args.product_id)
        price = _coerce_price(product.get("price"), field_name="product price", default=0.0)

        raw_wishlist = await dripzoid_client.get_wishlist(token)
        wishlist_items = [_normalize_wishlist_item(item) for item in raw_wishlist]
        if any(item["product_id"] == validated_args.product_id for item in wishlist_items):
            raise ConfirmationError(
                f"{product_name} is already in your wishlist.",
                status_code=409,
                error_code="already_in_wishlist",
            )

        return confirmation_store.create(
            user_id=customer.user_id,
            conversation_id=conversation_id,
            tool_name=tool_name,
            action_summary=f"Add {product_name} to your wishlist",
            arguments=validated_args.model_dump(),
            expected_price=price,
        )

    if tool_name == "remove_from_wishlist":
        assert isinstance(validated_args, RemoveFromWishlistArgs)
        raw_wishlist = await dripzoid_client.get_wishlist(token)
        wishlist_items = [_normalize_wishlist_item(item) for item in raw_wishlist]
        target = next((item for item in wishlist_items if item["product_id"] == validated_args.product_id), None)
        if not target:
            by_row = next(
                (item for item in wishlist_items if str(item.get("id") or "") == validated_args.product_id),
                None,
            )
            if by_row:
                raise ConfirmationError(
                    f"Wishlist item matched row ID instead of product_id. Please use product_id '{by_row['product_id']}'.",
                    status_code=404,
                    error_code="not_found",
                )
            raise ConfirmationError("Item is not in your wishlist.", status_code=404, error_code="not_found")

        return confirmation_store.create(
            user_id=customer.user_id,
            conversation_id=conversation_id,
            tool_name=tool_name,
            action_summary=f"Remove {target['name']} from your wishlist",
            arguments=validated_args.model_dump(),
            expected_price=target["price"],
        )

    if tool_name == "request_checkout_handoff":
        assert isinstance(validated_args, RequestCheckoutHandoffArgs)
        raw_items = await dripzoid_client.get_cart(token)
        cart_items = [_normalize_cart_item(item) for item in raw_items]
        if not cart_items:
            raise ConfirmationError(
                "Your cart is empty. Add items before checking out.",
                status_code=400,
                error_code="empty_cart",
            )
        subtotal = round(sum(item["price"] * item["quantity"] for item in cart_items), 2)
        return confirmation_store.create(
            user_id=customer.user_id,
            conversation_id=conversation_id,
            tool_name=tool_name,
            action_summary=f"Proceed to Dripzoid checkout with {len(cart_items)} item(s) (Subtotal: ₹{subtotal:.2f})",
            arguments=validated_args.model_dump(),
            expected_price=subtotal,
        )

    raise ConfirmationError(
        f"Unsupported confirmation tool '{tool_name}'",
        status_code=400,
        error_code="unsupported_tool",
    )


async def execute_confirmed_action(
    *,
    confirmation: PendingConfirmation,
    customer: AuthenticatedCustomer,
) -> dict[str, Any]:
    """
    Revalidate live Dripzoid price & stock, then execute a one-time confirmed mutation.
    Raises ConfirmationError(409/404) if state drifted since confirmation was created.
    """
    token = customer.raw_token
    tool_name = confirmation.tool_name
    args = confirmation.arguments

    if tool_name not in {"add_to_cart", "update_cart", "remove_from_cart", "add_to_wishlist", "remove_from_wishlist", "request_checkout_handoff"}:
        raise ConfirmationError(
            f"Unsupported confirmation tool '{tool_name}'",
            status_code=400,
            error_code="unsupported_tool",
        )

    if tool_name == "add_to_cart":
        parsed = AddToCartArgs.model_validate(args)
        raw_product = await dripzoid_client.get_product_by_id(parsed.product_id)
        product = _normalize_product(raw_product)
        product_name = str(product.get("name") or parsed.product_id)
        live_price = _coerce_price(product.get("price"), field_name="product price", default=0.0)
        live_stock = _product_stock_for_size(product, parsed.selected_size)

        if confirmation.expected_price is not None and abs(live_price - confirmation.expected_price) > 0.01:
            raise ConfirmationError(
                f"Price for {product_name} changed from ₹{confirmation.expected_price:.2f} "
                f"to ₹{live_price:.2f}. Please confirm again.",
                status_code=409,
                error_code="price_changed",
            )
        if live_stock < 0:
            raise ConfirmationError(
                f"Selected size '{parsed.selected_size}' for {product_name} is no longer available. "
                "Please review options and confirm again.",
                status_code=409,
                error_code="invalid_variant",
            )
        if parsed.selected_color and not _product_has_color(product, parsed.selected_color):
            raise ConfirmationError(
                f"Selected color '{parsed.selected_color}' for {product_name} is no longer available. "
                "Please review options and confirm again.",
                status_code=409,
                error_code="invalid_variant",
            )

        cart_items = await dripzoid_client.get_cart(token)
        existing_qty = _find_matching_cart_qty(
            cart_items,
            product_id=parsed.product_id,
            selected_size=parsed.selected_size,
            selected_color=parsed.selected_color,
        )
        if live_stock < existing_qty + parsed.quantity:
            raise ConfirmationError(
                f"Insufficient stock for {product_name} (available: {max(0, live_stock)}, "
                f"in cart: {existing_qty}). Please review and confirm again.",
                status_code=409,
                error_code="insufficient_stock",
            )

        res = await dripzoid_client.add_to_cart(
            token,
            product_id=parsed.product_id,
            quantity=parsed.quantity,
            selected_size=parsed.selected_size,
            selected_color=parsed.selected_color,
        )
        return {"tool_name": tool_name, "result": res, "product": product}

    if tool_name == "update_cart":
        parsed = UpdateCartArgs.model_validate(args)
        raw_items = await dripzoid_client.get_cart(token)
        cart_items = [_normalize_cart_item(item) for item in raw_items]
        target = next((item for item in cart_items if item["cart_id"] == parsed.cart_id), None)
        if not target:
            raise ConfirmationError(
                "Cart item no longer exists in your cart.",
                status_code=404,
                error_code="not_found",
            )

        live_price = target["price"]
        live_stock = target["stock"]
        if confirmation.expected_price is not None and abs(live_price - confirmation.expected_price) > 0.01:
            raise ConfirmationError(
                f"Price for {target['name']} changed from ₹{confirmation.expected_price:.2f} "
                f"to ₹{live_price:.2f}. Please confirm again.",
                status_code=409,
                error_code="price_changed",
            )
        if live_stock <= 0 or parsed.quantity > live_stock:
            raise ConfirmationError(
                f"Only {live_stock} units currently in stock for {target['name']}.",
                status_code=409,
                error_code="insufficient_stock",
            )

        res = await dripzoid_client.update_cart_item(
            token,
            cart_id=parsed.cart_id,
            quantity=parsed.quantity,
        )
        return {"tool_name": tool_name, "result": res}

    if tool_name == "remove_from_cart":
        parsed = RemoveFromCartArgs.model_validate(args)
        raw_items = await dripzoid_client.get_cart(token)
        cart_items = [_normalize_cart_item(item) for item in raw_items]
        target = next((item for item in cart_items if item["cart_id"] == parsed.cart_id), None)
        if not target:
            raise ConfirmationError(
                "Cart item no longer exists in your cart.",
                status_code=404,
                error_code="not_found",
            )
        res = await dripzoid_client.remove_cart_item(token, cart_id=parsed.cart_id)
        return {"tool_name": tool_name, "result": res}

    if tool_name == "add_to_wishlist":
        parsed = AddToWishlistArgs.model_validate(args)
        raw_product = await dripzoid_client.get_product_by_id(parsed.product_id)
        product = _normalize_product(raw_product)
        product_name = str(product.get("name") or parsed.product_id)
        live_price = _coerce_price(product.get("price"), field_name="product price", default=0.0)
        if confirmation.expected_price is not None and abs(live_price - confirmation.expected_price) > 0.01:
            raise ConfirmationError(
                f"Price for {product_name} changed from ₹{confirmation.expected_price:.2f} "
                f"to ₹{live_price:.2f}. Please confirm again.",
                status_code=409,
                error_code="price_changed",
            )
        raw_wishlist = await dripzoid_client.get_wishlist(token)
        wishlist_items = [_normalize_wishlist_item(item) for item in raw_wishlist]
        if any(item["product_id"] == parsed.product_id for item in wishlist_items):
            raise ConfirmationError(
                f"{product_name} is already in your wishlist.",
                status_code=409,
                error_code="already_in_wishlist",
            )
        res = await dripzoid_client.add_to_wishlist(token, product_id=parsed.product_id)
        return {"tool_name": tool_name, "result": res}

    if tool_name == "remove_from_wishlist":
        parsed = RemoveFromWishlistArgs.model_validate(args)
        raw_wishlist = await dripzoid_client.get_wishlist(token)
        wishlist_items = [_normalize_wishlist_item(item) for item in raw_wishlist]
        if not any(item["product_id"] == parsed.product_id for item in wishlist_items):
            raise ConfirmationError(
                "Item is no longer in your wishlist.",
                status_code=404,
                error_code="not_found",
            )
        res = await dripzoid_client.remove_from_wishlist(token, product_id=parsed.product_id)
        return {"tool_name": tool_name, "result": res}

    if tool_name == "request_checkout_handoff":
        raw_items = await dripzoid_client.get_cart(token)
        cart_items = [_normalize_cart_item(item) for item in raw_items]
        if not cart_items:
            raise ConfirmationError("Your cart is empty.", status_code=400, error_code="empty_cart")
        subtotal = round(sum(item["price"] * item["quantity"] for item in cart_items), 2)
        if confirmation.expected_price is not None and abs(subtotal - confirmation.expected_price) > 0.01:
            raise ConfirmationError(
                f"Cart subtotal changed from ₹{confirmation.expected_price:.2f} to ₹{subtotal:.2f}. "
                "Please confirm checkout handoff again.",
                status_code=409,
                error_code="price_changed",
            )
        return {
            "tool_name": tool_name,
            "checkout_handoff_url": _checkout_handoff_url(),
            "subtotal": subtotal,
            "item_count": sum(item["quantity"] for item in cart_items),
        }

    raise ConfirmationError(
        f"Unsupported confirmation tool '{tool_name}'",
        status_code=400,
        error_code="unsupported_tool",
    )
