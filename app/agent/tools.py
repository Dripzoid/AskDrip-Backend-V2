import logging
from typing import Any

from pydantic import BaseModel, ValidationError

from app.agent.confirmations import ConfirmationError, PendingConfirmation, confirmation_store
from app.core.auth import AuthenticatedCustomer
from app.core.config import settings
from app.integrations.dripzoid_client import (
    DripzoidClientError,
    DripzoidNotFoundError,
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
    "search_products": (
        "Search the Dripzoid catalog for fashion products. Supports query, category, min_price, "
        "max_price, color, size, in_stock_only, and limit. Never invent product fields."
    ),
    "get_product_details": "Fetch verified live product details (price, stock, sizes, colors, images) by product_id.",
    "get_fashion_recommendations": (
        "Get styling advice and grounded Dripzoid product recommendations for an occasion, season, or color."
    ),
    "view_cart": "View the authenticated customer's Dripzoid shopping cart items, stock, and computed subtotal.",
    "add_to_cart": "Propose adding a Dripzoid product variant (product_id, quantity, selected_size, selected_color) to cart. Requires customer confirmation.",
    "update_cart": "Propose updating quantity of an existing cart item by cart_id. Requires customer confirmation. Does not change size/color.",
    "remove_from_cart": "Propose removing an item from the cart by cart_id. Requires customer confirmation.",
    "view_wishlist": "View the authenticated customer's Dripzoid wishlist.",
    "add_to_wishlist": "Propose adding a product to the customer's wishlist. Requires customer confirmation.",
    "remove_from_wishlist": "Propose removing a product from the customer's wishlist. Requires customer confirmation.",
    "get_order_history": "List the authenticated customer's past orders (PII-redacted).",
    "get_order_details": "Fetch details of a customer's order by order UUID or DRIP-... orderNumber.",
    "get_order_status": "Check current order and shipment status plus cancellation eligibility.",
    "track_order": "Retrieve live Shiprocket tracking or local shipment tracking events for a customer's order.",
    "request_checkout_handoff": "Prepare a confirmed handoff to Dripzoid's official checkout page (no payment details collected here).",
}


def get_openai_tool_schemas() -> list[dict[str, Any]]:
    """Build OpenAI/Groq-compatible tool schema definitions from Pydantic models."""
    schemas = []
    for name, model in TOOL_ARG_MODELS.items():
        json_schema = model.model_json_schema()
        json_schema.pop("title", None)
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


def _product_stock_for_size(product: dict[str, Any], selected_size: str | None) -> int:
    size_stock = product.get("sizeStock")
    if selected_size and isinstance(size_stock, dict) and size_stock:
        for size_key, qty in size_stock.items():
            if str(size_key).strip().lower() == selected_size.strip().lower():
                return int(qty or 0)
        return -1  # Indicates size does not exist
    return int(product.get("stock") or product.get("totalStock") or 0)


def _product_has_color(product: dict[str, Any], selected_color: str) -> bool:
    colors = product.get("colors") or []
    if not isinstance(colors, list) or not colors:
        return True
    target = selected_color.strip().lower()
    return any(str(c).strip().lower() == target for c in colors)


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


async def _resolve_order(customer_token: str, order_id_or_number: str) -> dict[str, Any]:
    ref = order_id_or_number.strip()
    if ref.upper().startswith("DRIP-"):
        orders_res = await dripzoid_client.get_orders(customer_token, page=1, limit=25)
        for order in orders_res.get("orders", []):
            if str(order.get("orderNumber", "")).strip().lower() == ref.lower():
                return await dripzoid_client.get_order_by_id(customer_token, order_id=order["id"])
        raise DripzoidNotFoundError(f"Order '{ref}' was not found in your recent orders.")
    return await dripzoid_client.get_order_by_id(customer_token, order_id=ref)


def _checkout_handoff_url() -> str:
    for origin in settings.ALLOWED_ORIGINS:
        if origin.startswith("https://") and "dripzoid" in origin:
            return f"{origin.rstrip('/')}/checkout"
    return "https://dripzoid.yuvatejasainadh.me/checkout"


async def execute_automatic_tool(
    tool_name: str,
    validated_args: BaseModel,
    customer: AuthenticatedCustomer | None,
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

        if tool_name == "view_cart":
            items = await dripzoid_client.get_cart(token)
            subtotal = sum(float(item.get("price") or 0) * int(item.get("quantity") or 0) for item in items)
            item_count = sum(int(item.get("quantity") or 0) for item in items)
            return {
                "status": "success",
                "items": items,
                "item_count": item_count,
                "subtotal": round(subtotal, 2),
                "currency": "INR",
                "note": "Dripzoid automatically validates and adjusts cart stock on retrieval.",
            }

        if tool_name == "view_wishlist":
            items = await dripzoid_client.get_wishlist(token)
            return {
                "status": "success",
                "count": len(items),
                "items": items,
            }

        if tool_name == "get_order_history":
            assert isinstance(validated_args, GetOrderHistoryArgs)
            return {
                "status": "success",
                **await dripzoid_client.get_orders(
                    token,
                    page=validated_args.page,
                    limit=validated_args.limit,
                    status=validated_args.status,
                ),
            }

        if tool_name == "get_order_details":
            assert isinstance(validated_args, GetOrderDetailsArgs)
            order = await _resolve_order(token, validated_args.order_id_or_number)
            order["can_cancel"] = str(order.get("status", "")).lower() in {"pending", "confirmed", "packed"}
            return {"status": "success", "order": order}

        if tool_name == "get_order_status":
            assert isinstance(validated_args, GetOrderStatusArgs)
            order = await _resolve_order(token, validated_args.order_id_or_number)
            shipment = order.get("shipment") or {}
            return {
                "status": "success",
                "order_id": order.get("id"),
                "order_number": order.get("orderNumber"),
                "order_status": order.get("status"),
                "shipment_status": shipment.get("shipmentStatus"),
                "delivery_date": order.get("deliveryDate"),
                "can_cancel": str(order.get("status", "")).lower() in {"pending", "confirmed", "packed"},
                "source_note": "Derived from Dripzoid order details endpoint.",
            }

        if tool_name == "track_order":
            assert isinstance(validated_args, TrackOrderArgs)
            order = await _resolve_order(token, validated_args.order_id_or_number)
            shipment = order.get("shipment") or {}
            try:
                tracking = await dripzoid_client.track_order(token, order_id=order["id"])
                return {
                    "status": "success",
                    "order_id": order.get("id"),
                    "order_number": order.get("orderNumber"),
                    "order_status": order.get("status"),
                    "shipment": shipment,
                    "tracking": tracking,
                }
            except (DripzoidValidationError, DripzoidClientError) as exc:
                # Never fabricate live tracking if Shiprocket hasn't assigned shipment or returned an error
                return {
                    "status": "unavailable",
                    "order_id": order.get("id"),
                    "order_number": order.get("orderNumber"),
                    "order_status": order.get("status"),
                    "local_shipment": shipment or None,
                    "reason": str(exc),
                }

        return {"status": "error", "error": f"Unsupported automatic tool '{tool_name}'"}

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

        if product.get("sizes") and not validated_args.selected_size:
            raise ConfirmationError(
                f"Please select a size for {product['name']} (available: {', '.join(product['sizes'])}).",
                status_code=400,
            )

        if validated_args.selected_color and not _product_has_color(product, validated_args.selected_color):
            raise ConfirmationError(
                f"Color '{validated_args.selected_color}' is not available for {product['name']} "
                f"(available: {', '.join(product.get('colors') or [])}).",
                status_code=400,
            )

        avail = _product_stock_for_size(product, validated_args.selected_size)
        if avail < 0:
            raise ConfirmationError(
                f"Size '{validated_args.selected_size}' is not available for {product['name']}.",
                status_code=400,
            )
        if avail < validated_args.quantity:
            raise ConfirmationError(
                f"Only {max(0, avail)} units available for {product['name']}.",
                status_code=400,
            )

        price = float(product.get("price") or 0)
        summary = f"Add {validated_args.quantity}x {product['name']}"
        if validated_args.selected_size:
            summary += f" (Size: {validated_args.selected_size})"
        if validated_args.selected_color:
            summary += f" (Color: {validated_args.selected_color})"
        summary += f" at ₹{price:.2f} each to your cart"

        return confirmation_store.create(
            user_id=customer.user_id,
            conversation_id=conversation_id,
            tool_name=tool_name,
            action_summary=summary,
            arguments=validated_args.model_dump(),
            expected_price=price,
            available_stock=avail,
        )

    if tool_name == "update_cart":
        assert isinstance(validated_args, UpdateCartArgs)
        cart_items = await dripzoid_client.get_cart(token)
        target = next((item for item in cart_items if item.get("cart_id") == validated_args.cart_id), None)
        if not target:
            raise ConfirmationError("Cart item not found in your cart.", status_code=404)

        avail = int(target.get("stock") or 0)
        if validated_args.quantity > avail:
            raise ConfirmationError(f"Only {avail} units available for {target.get('name')}.", status_code=400)

        price = float(target.get("price") or 0)
        return confirmation_store.create(
            user_id=customer.user_id,
            conversation_id=conversation_id,
            tool_name=tool_name,
            action_summary=f"Update quantity of {target.get('name')} to {validated_args.quantity}",
            arguments=validated_args.model_dump(),
            expected_price=price,
            available_stock=avail,
        )

    if tool_name == "remove_from_cart":
        assert isinstance(validated_args, RemoveFromCartArgs)
        cart_items = await dripzoid_client.get_cart(token)
        target = next((item for item in cart_items if item.get("cart_id") == validated_args.cart_id), None)
        if not target:
            raise ConfirmationError("Cart item not found in your cart.", status_code=404)

        return confirmation_store.create(
            user_id=customer.user_id,
            conversation_id=conversation_id,
            tool_name=tool_name,
            action_summary=f"Remove {target.get('name')} from your cart",
            arguments=validated_args.model_dump(),
        )

    if tool_name == "add_to_wishlist":
        assert isinstance(validated_args, AddToWishlistArgs)
        raw_product = await dripzoid_client.get_product_by_id(validated_args.product_id)
        product = _normalize_product(raw_product)
        return confirmation_store.create(
            user_id=customer.user_id,
            conversation_id=conversation_id,
            tool_name=tool_name,
            action_summary=f"Add {product['name']} to your wishlist",
            arguments=validated_args.model_dump(),
            expected_price=float(product.get("price") or 0),
        )

    if tool_name == "remove_from_wishlist":
        assert isinstance(validated_args, RemoveFromWishlistArgs)
        return confirmation_store.create(
            user_id=customer.user_id,
            conversation_id=conversation_id,
            tool_name=tool_name,
            action_summary=f"Remove product {validated_args.product_id} from your wishlist",
            arguments=validated_args.model_dump(),
        )

    if tool_name == "request_checkout_handoff":
        assert isinstance(validated_args, RequestCheckoutHandoffArgs)
        cart_items = await dripzoid_client.get_cart(token)
        if not cart_items:
            raise ConfirmationError("Your cart is empty. Add items before checking out.", status_code=400)
        subtotal = sum(float(item.get("price") or 0) * int(item.get("quantity") or 0) for item in cart_items)
        return confirmation_store.create(
            user_id=customer.user_id,
            conversation_id=conversation_id,
            tool_name=tool_name,
            action_summary=f"Proceed to Dripzoid checkout with {len(cart_items)} item(s) (Subtotal: ₹{subtotal:.2f})",
            arguments=validated_args.model_dump(),
            expected_price=round(subtotal, 2),
        )

    raise ConfirmationError(f"Unsupported confirmation tool '{tool_name}'", status_code=400)


async def execute_confirmed_action(
    *,
    confirmation: PendingConfirmation,
    customer: AuthenticatedCustomer,
) -> dict[str, Any]:
    """
    Revalidate live Dripzoid price & stock, then execute a one-time confirmed mutation.
    Raises ConfirmationError(409) if price/stock changed since confirmation was created.
    """
    token = customer.raw_token
    tool_name = confirmation.tool_name
    args = confirmation.arguments

    if tool_name not in {"add_to_cart", "update_cart", "remove_from_cart", "add_to_wishlist", "remove_from_wishlist", "request_checkout_handoff"}:
        raise ConfirmationError(f"Unsupported confirmation tool '{tool_name}'", status_code=400)

    if tool_name == "add_to_cart":
        parsed = AddToCartArgs.model_validate(args)
        raw_product = await dripzoid_client.get_product_by_id(parsed.product_id)
        product = _normalize_product(raw_product)
        live_price = float(product.get("price") or 0)
        live_stock = _product_stock_for_size(product, parsed.selected_size)

        if confirmation.expected_price is not None and abs(live_price - confirmation.expected_price) > 0.01:
            raise ConfirmationError(
                f"Price for {product['name']} changed from ₹{confirmation.expected_price:.2f} "
                f"to ₹{live_price:.2f}. Please confirm again.",
                status_code=409,
            )
        if live_stock < parsed.quantity:
            raise ConfirmationError(
                f"Insufficient stock for {product['name']} (available: {max(0, live_stock)}). Please review and confirm again.",
                status_code=409,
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
        cart_items = await dripzoid_client.get_cart(token)
        target = next((item for item in cart_items if item.get("cart_id") == parsed.cart_id), None)
        if not target:
            raise ConfirmationError("Cart item no longer exists in your cart.", status_code=404)

        live_price = float(target.get("price") or 0)
        live_stock = int(target.get("stock") or 0)
        if confirmation.expected_price is not None and abs(live_price - confirmation.expected_price) > 0.01:
            raise ConfirmationError(
                f"Price for {target.get('name')} changed from ₹{confirmation.expected_price:.2f} "
                f"to ₹{live_price:.2f}. Please confirm again.",
                status_code=409,
            )
        if parsed.quantity > live_stock:
            raise ConfirmationError(
                f"Only {live_stock} units currently in stock for {target.get('name')}.",
                status_code=409,
            )

        res = await dripzoid_client.update_cart_item(
            token,
            cart_id=parsed.cart_id,
            quantity=parsed.quantity,
        )
        return {"tool_name": tool_name, "result": res}

    if tool_name == "remove_from_cart":
        parsed = RemoveFromCartArgs.model_validate(args)
        res = await dripzoid_client.remove_cart_item(token, cart_id=parsed.cart_id)
        return {"tool_name": tool_name, "result": res}

    if tool_name == "add_to_wishlist":
        parsed = AddToWishlistArgs.model_validate(args)
        res = await dripzoid_client.add_to_wishlist(token, product_id=parsed.product_id)
        return {"tool_name": tool_name, "result": res}

    if tool_name == "remove_from_wishlist":
        parsed = RemoveFromWishlistArgs.model_validate(args)
        res = await dripzoid_client.remove_from_wishlist(token, product_id=parsed.product_id)
        return {"tool_name": tool_name, "result": res}

    if tool_name == "request_checkout_handoff":
        cart_items = await dripzoid_client.get_cart(token)
        if not cart_items:
            raise ConfirmationError("Your cart is empty.", status_code=400)
        subtotal = round(
            sum(float(item.get("price") or 0) * int(item.get("quantity") or 0) for item in cart_items),
            2,
        )
        if confirmation.expected_price is not None and abs(subtotal - confirmation.expected_price) > 0.01:
            raise ConfirmationError(
                f"Cart subtotal changed from ₹{confirmation.expected_price:.2f} to ₹{subtotal:.2f}. "
                "Please confirm checkout handoff again.",
                status_code=409,
            )
        return {
            "tool_name": tool_name,
            "checkout_handoff_url": _checkout_handoff_url(),
            "subtotal": subtotal,
            "item_count": sum(int(item.get("quantity") or 0) for item in cart_items),
        }

    raise ConfirmationError(f"Unsupported confirmation tool '{tool_name}'", status_code=400)
