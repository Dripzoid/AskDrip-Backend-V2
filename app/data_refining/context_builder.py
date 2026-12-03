import hashlib
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from app.data_refining.base import DomainKind, RefinedRecord, RefinementError
from app.data_refining.normalizers import (
    ensure_json_serializable,
    normalize_list,
    normalize_optional_string,
    safe_json_dumps,
    sanitize_raw_dict,
)
from app.data_refining.policies import get_policy, redact_sensitive_fields
from app.data_refining.token_budget import TokenBudgetManager, estimate_tokens


class ContextBuildResult(BaseModel):
    """Compact structured context output with deduplication and truncation telemetry."""

    model_config = ConfigDict(frozen=True)

    domain: DomainKind
    records: list[dict[str, Any]] = Field(default_factory=list)
    formatted_text: str = ""
    total_received: int
    included_count: int
    deduplicated_count: int
    truncated_count: int
    omitted_record_ids: list[str] = Field(default_factory=list)


class ContextBuilder:
    """
    Standalone context builder operating exclusively on already-refined records.
    Preserves record boundaries, avoids duplicates by domain identity, and caps sizes.
    """

    def _extract_record_dict(self, item: RefinedRecord | dict[str, Any], idx: int) -> dict[str, Any]:
        if isinstance(item, RefinedRecord):
            raw_data = item.refined_data
        elif isinstance(item, dict):
            raw_data = item
        else:
            raise RefinementError(
                f"Context record at index {idx} must be RefinedRecord or dict.",
                error_code="invalid_context_record",
            )
        json_safe = ensure_json_serializable(raw_data, field_name=f"records[{idx}]")
        cleaned, _ = redact_sensitive_fields(json_safe)
        return cleaned

    def _identity_key(self, record: dict[str, Any], identity_fields: tuple[str, ...]) -> tuple[str, str]:
        for field_name in identity_fields:
            value = record.get(field_name)
            if value is not None and str(value).strip():
                ident = str(value).strip()
                return f"{field_name}:{ident}", ident
        canonical_hash = hashlib.sha256(safe_json_dumps(record).encode("utf-8")).hexdigest()[:16]
        return f"hash:{canonical_hash}", f"hash:{canonical_hash}"

    def build(
        self,
        records: list[RefinedRecord | dict[str, Any]],
        *,
        domain: DomainKind,
        max_items: int | None = None,
        header: str | None = None,
    ) -> ContextBuildResult:
        if not isinstance(records, list):
            raise RefinementError(
                f"Expected list of refined records, got {type(records).__name__}.",
                error_code="invalid_list",
                field="records",
            )

        policy = get_policy(domain)
        if max_items is not None:
            if isinstance(max_items, bool) or not isinstance(max_items, int) or max_items < 1:
                raise RefinementError(
                    "max_items must be a positive integer.",
                    error_code="invalid_max_items",
                    field="max_items",
                )
            effective_max = min(policy.max_llm_items, max_items)
        else:
            effective_max = policy.max_llm_items

        unique_records: list[dict[str, Any]] = []
        unique_ids: list[str] = []
        seen_keys: set[str] = set()
        deduplicated_count = 0

        for idx, item in enumerate(records):
            clean_record = self._extract_record_dict(item, idx)
            dedup_key, display_id = self._identity_key(clean_record, policy.identity_fields)
            if dedup_key in seen_keys:
                deduplicated_count += 1
                continue
            seen_keys.add(dedup_key)
            unique_records.append(clean_record)
            unique_ids.append(display_id)

        included_records = unique_records[:effective_max]
        omitted_ids = unique_ids[effective_max:]
        truncated_count = len(omitted_ids)

        lines: list[str] = []
        if header and header.strip():
            lines.append(f"[{header.strip()}]")
        for idx, rec in enumerate(included_records, start=1):
            lines.append(f"<record index=\"{idx}\" domain=\"{domain}\">{safe_json_dumps(rec)}</record>")

        # Ensure normalization validation agrees included_records remain clean JSON list
        normalize_list(included_records, field_name="included_records", item_type=dict)

        return ContextBuildResult(
            domain=domain,
            records=included_records,
            formatted_text="\n".join(lines),
            total_received=len(records),
            included_count=len(included_records),
            deduplicated_count=deduplicated_count,
            truncated_count=truncated_count,
            omitted_record_ids=omitted_ids,
        )


CompactContextCategory = Literal["products", "cart", "wishlist", "orders"]


class CompactConversationContext(BaseModel):
    """Compact refined context entry safe for cross-turn conversation memory (never raw)."""

    model_config = ConfigDict(frozen=True)

    tool_name: str
    domain: DomainKind
    category: CompactContextCategory
    records: list[dict[str, Any]] = Field(default_factory=list)
    context_bytes: int = 0
    estimated_tokens: int = 0
    retained_count: int = 0
    omitted_count: int = 0
    budget_overflow: bool = False
    is_estimate: Literal[True] = True


def _compact_product_summary(item: dict[str, Any]) -> dict[str, Any]:
    product_id = normalize_optional_string(
        item.get("product_id") if item.get("product_id") is not None else item.get("id"),
        field_name="product_id",
        max_length=128,
    )
    if not product_id:
        raise RefinementError(
            "Product summary missing critical 'product_id' identifier.",
            error_code="missing_critical_identifier",
            field="product_id",
        )
    name = normalize_optional_string(item.get("name"), field_name="name", max_length=80, truncate=True) or product_id
    sizes = list(item.get("available_sizes") or item.get("sizes") or [])[:8]
    colors = list(item.get("available_colors") or item.get("colors") or [])[:6]
    summary: dict[str, Any] = {
        "product_id": product_id,
        "name": name,
        "price": item.get("price"),
        "sizes": sizes,
        "colors": colors,
    }
    if item.get("stock") is not None:
        summary["stock"] = item.get("stock")
    return summary


def _compact_order_summary(item: dict[str, Any]) -> dict[str, Any]:
    order_id = normalize_optional_string(
        item.get("order_id") if item.get("order_id") is not None else item.get("id"),
        field_name="order_id",
        max_length=128,
    )
    order_number = normalize_optional_string(
        item.get("order_number") if item.get("order_number") is not None else item.get("orderNumber"),
        field_name="order_number",
        max_length=64,
    )
    if not order_id and not order_number:
        raise RefinementError(
            "Order summary missing critical order identifier.",
            error_code="missing_critical_identifier",
            field="order_id",
        )
    summary: dict[str, Any] = {}
    if order_id is not None:
        summary["order_id"] = order_id
    if order_number is not None:
        summary["order_number"] = order_number
    for src_key, dst_key in (
        ("status", "status"),
        ("order_status", "status"),
        ("shipment_status", "shipment_status"),
        ("total_amount", "total_amount"),
        ("created_at", "created_at"),
        ("item_count", "item_count"),
        ("courier_name", "courier_name"),
        ("tracking_number", "tracking_number"),
    ):
        val = item.get(src_key)
        if val is not None and dst_key not in summary:
            summary[dst_key] = val
    return summary


def build_compact_context(
    *,
    tool_name: str,
    refined_data: dict[str, Any],
    max_estimated_tokens: int = 800,
) -> CompactConversationContext:
    """
    Construct compact, identifier-safe conversation context strictly from already-refined LLM data.
    Never stores raw product/order payloads, image arrays, semantic blobs, or tracking histories.
    """
    safe_refined = sanitize_raw_dict(refined_data, field_name=f"{tool_name}_refined_context")
    clean_data, _ = redact_sensitive_fields(safe_refined)

    domain: DomainKind
    category: CompactContextCategory
    raw_candidates: list[dict[str, Any]]
    critical_fields: tuple[str, ...]
    optional_fields: tuple[str, ...]
    max_items: int

    if tool_name in ("search_products", "get_fashion_recommendations"):
        domain = "product_search"
        category = "products"
        items = clean_data.get("products") if isinstance(clean_data.get("products"), list) else []
        raw_candidates = [_compact_product_summary(p) for p in items if isinstance(p, dict)]
        critical_fields = ("product_id", "name", "price")
        optional_fields = ("sizes", "colors", "stock")
        max_items = 6
    elif tool_name == "get_product_details":
        domain = "product_details"
        category = "products"
        prod = clean_data.get("product") if isinstance(clean_data.get("product"), dict) else None
        raw_candidates = [_compact_product_summary(prod)] if prod else []
        critical_fields = ("product_id", "name", "price")
        optional_fields = ("sizes", "colors", "stock")
        max_items = 1
    elif tool_name == "view_cart":
        domain = "cart"
        category = "cart"
        items = clean_data.get("items") if isinstance(clean_data.get("items"), list) else []
        raw_candidates = []
        for it in items:
            if not isinstance(it, dict):
                continue
            cid = normalize_optional_string(it.get("cart_id"), field_name="cart_id", max_length=128)
            pid = normalize_optional_string(it.get("product_id"), field_name="product_id", max_length=128)
            if not cid or not pid:
                raise RefinementError(
                    "Cart summary missing critical identifier.",
                    error_code="missing_critical_identifier",
                    field="cart_id",
                )
            raw_candidates.append({
                "cart_id": cid,
                "product_id": pid,
                "name": normalize_optional_string(it.get("name"), field_name="name", max_length=80, truncate=True) or pid,
                "size": it.get("selectedSize"),
                "color": it.get("selectedColor"),
                "quantity": it.get("quantity"),
                "price": it.get("price"),
            })
        critical_fields = ("cart_id", "product_id", "name", "quantity")
        optional_fields = ("size", "color", "price")
        max_items = 10
    elif tool_name == "view_wishlist":
        domain = "wishlist"
        category = "wishlist"
        items = clean_data.get("items") if isinstance(clean_data.get("items"), list) else []
        raw_candidates = []
        for it in items:
            if not isinstance(it, dict):
                continue
            pid = normalize_optional_string(it.get("product_id"), field_name="product_id", max_length=128)
            if not pid:
                raise RefinementError(
                    "Wishlist summary missing critical 'product_id'.",
                    error_code="missing_critical_identifier",
                    field="product_id",
                )
            raw_candidates.append({
                "product_id": pid,
                "name": normalize_optional_string(it.get("name"), field_name="name", max_length=80, truncate=True) or pid,
                "price": it.get("price"),
            })
        critical_fields = ("product_id", "name")
        optional_fields = ("price",)
        max_items = 10
    elif tool_name == "get_order_history":
        domain = "order_history"
        category = "orders"
        orders = clean_data.get("orders") if isinstance(clean_data.get("orders"), list) else []
        raw_candidates = [_compact_order_summary(o) for o in orders if isinstance(o, dict)]
        critical_fields = ("order_id", "order_number", "status")
        optional_fields = ("shipment_status", "total_amount", "created_at", "item_count")
        max_items = 6
    elif tool_name == "get_order_details":
        domain = "order_details"
        category = "orders"
        order = clean_data.get("order") if isinstance(clean_data.get("order"), dict) else None
        raw_candidates = [_compact_order_summary(order)] if order else []
        critical_fields = ("order_id", "order_number", "status")
        optional_fields = ("shipment_status", "total_amount", "created_at")
        max_items = 1
    elif tool_name == "get_order_status":
        domain = "order_details"
        category = "orders"
        has_id = bool(clean_data.get("order_id") or clean_data.get("order_number"))
        raw_candidates = [_compact_order_summary(clean_data)] if has_id else []
        critical_fields = ("order_id", "order_number", "status")
        optional_fields = ("shipment_status",)
        max_items = 1
    elif tool_name == "track_order":
        domain = "shipment_tracking"
        category = "orders"
        has_id = bool(clean_data.get("order_id") or clean_data.get("order_number"))
        raw_candidates = [_compact_order_summary(clean_data)] if has_id else []
        critical_fields = ("order_id", "order_number", "status")
        optional_fields = ("shipment_status", "courier_name", "tracking_number")
        max_items = 1
    else:
        return CompactConversationContext(
            tool_name=tool_name,
            domain="product_search",
            category="products",
            records=[],
            context_bytes=2,
            estimated_tokens=0,
            retained_count=0,
            omitted_count=0,
        )

    built = ContextBuilder().build(raw_candidates, domain=domain, max_items=max_items)
    budget_res = TokenBudgetManager(max_estimated_tokens=max_estimated_tokens).apply_budget(
        built.records,
        critical_fields=critical_fields,
        optional_fields=optional_fields,
        max_items=max_items,
    )
    serialized = safe_json_dumps(budget_res.included_records, field_name=f"{tool_name}_compact_context")
    return CompactConversationContext(
        tool_name=tool_name,
        domain=domain,
        category=category,
        records=budget_res.included_records,
        context_bytes=len(serialized.encode("utf-8")),
        estimated_tokens=budget_res.estimated_total_tokens,
        retained_count=budget_res.included_count,
        omitted_count=budget_res.omitted_count + built.truncated_count,
        budget_overflow=budget_res.budget_exceeded_by_critical_only,
    )


ContextIntent = Literal["product", "order", "cart", "wishlist", "general_fashion"]


class SelectedContextPayload(BaseModel):
    """Intent-prioritized compact entity context lines for prompt assembly."""

    model_config = ConfigDict(frozen=True)

    intent: ContextIntent
    critical_lines: list[str] = Field(default_factory=list)
    optional_lines: list[str] = Field(default_factory=list)
    formatted_text: str = ""
    estimated_tokens: int = 0
    retained_count: int = 0
    omitted_count: int = 0
    is_estimate: Literal[True] = True


def classify_request_intent(prompt: str) -> ContextIntent:
    """Deterministically classify request intent for context relevance prioritization (never for auth)."""
    lower = (prompt or "").strip().lower()
    if any(k in lower for k in ("cart", "bag", "checkout", "remove from cart", "update quantity")):
        return "cart"
    if any(k in lower for k in ("wishlist", "save for later", "saved item", "favourite", "favorite")):
        return "wishlist"
    if any(k in lower for k in ("order", "track", "shipment", "delivery", "drip-", "awb", "courier")):
        return "order"
    if any(
        k in lower
        for k in (
            "product",
            "shirt",
            "t-shirt",
            "tee",
            "hoodie",
            "jeans",
            "cargo",
            "sneaker",
            "jacket",
            "kurta",
            "dress",
            "price",
            "size",
            "stock",
            "buy",
            "add ",
            "first one",
            "second one",
            "third one",
            "that one",
        )
    ):
        return "product"
    return "general_fashion"


def select_relevant_context(
    *,
    prompt: str,
    recent_products: list[dict[str, Any]] | None = None,
    recent_cart_items: list[dict[str, Any]] | None = None,
    recent_wishlist_items: list[dict[str, Any]] | None = None,
    recent_orders: list[dict[str, Any]] | None = None,
    last_confirmation: dict[str, str] | None = None,
    max_estimated_tokens: int = 600,
    model: str | None = None,
) -> SelectedContextPayload:
    """
    Prioritize compact refined entity context blocks by current request intent while preserving
    critical identifiers and omitting unrelated historical domains.
    """
    intent = classify_request_intent(prompt)
    prods = list(recent_products or [])
    cart = list(recent_cart_items or [])
    wishlist = list(recent_wishlist_items or [])
    orders = list(recent_orders or [])

    prod_line = (
        "- Last shown products: "
        + "; ".join(
            f"#{idx}: id={p.get('id') or p.get('product_id')}, name={p.get('name')}, "
            f"price={p.get('price')}, sizes={p.get('sizes')}, colors={p.get('colors')}"
            for idx, p in enumerate(prods[:6], start=1)
        )
        if prods
        else ""
    )
    cart_line = (
        "- Last viewed cart items: "
        + "; ".join(
            f"#{idx}: cart_id={c.get('cart_id')}, product_id={c.get('product_id')}, name={c.get('name')}, "
            f"size={c.get('size')}, color={c.get('color')}, qty={c.get('quantity')}, price={c.get('price')}"
            for idx, c in enumerate(cart[:8], start=1)
        )
        if cart
        else ""
    )
    wl_line = (
        "- Last viewed wishlist items: "
        + "; ".join(
            f"#{idx}: product_id={w.get('product_id')}, name={w.get('name')}, price={w.get('price')}"
            for idx, w in enumerate(wishlist[:8], start=1)
        )
        if wishlist
        else ""
    )
    ord_line = (
        "- Last viewed orders: "
        + "; ".join(
            f"#{idx}: order_id={o.get('order_id')}, order_number={o.get('order_number')}, "
            f"status={o.get('status')}, shipment={o.get('shipment_status')}, total={o.get('total_amount')}"
            for idx, o in enumerate(orders[:6], start=1)
        )
        if orders
        else ""
    )
    conf_line = (
        f"- Latest confirmation state in this chat: tool={last_confirmation['tool_name']}, "
        f"status={last_confirmation['status']} ({last_confirmation['summary']})"
        if isinstance(last_confirmation, dict) and last_confirmation.get("tool_name")
        else ""
    )

    critical_lines: list[str] = []
    optional_lines: list[str] = []
    omitted_count = 0

    if intent == "order":
        if ord_line:
            critical_lines.append(ord_line)
        if conf_line:
            optional_lines.append(conf_line)
        for deprioritized in (prod_line, cart_line, wl_line):
            if deprioritized:
                optional_lines.append(deprioritized)
    elif intent == "cart":
        if cart_line:
            critical_lines.append(cart_line)
        if conf_line:
            critical_lines.append(conf_line)
        if prod_line:
            optional_lines.append(prod_line)
        for deprioritized in (wl_line, ord_line):
            if deprioritized:
                optional_lines.append(deprioritized)
    elif intent == "wishlist":
        if wl_line:
            critical_lines.append(wl_line)
        if conf_line:
            critical_lines.append(conf_line)
        if prod_line:
            optional_lines.append(prod_line)
        for deprioritized in (cart_line, ord_line):
            if deprioritized:
                optional_lines.append(deprioritized)
    elif intent == "product":
        if prod_line:
            critical_lines.append(prod_line)
        for deprioritized in (cart_line, wl_line, ord_line):
            if deprioritized:
                optional_lines.append(deprioritized)
    else:
        # general_fashion: prioritize recent products & active confirmation; deprioritize order/cart/wishlist
        if prod_line:
            optional_lines.append(prod_line)
        if conf_line:
            optional_lines.append(conf_line)
        for deprioritized in (cart_line, wl_line, ord_line):
            if deprioritized:
                optional_lines.append(deprioritized)

    selected_lines: list[str] = []
    used_tokens = 0
    for line in critical_lines:
        cost = estimate_tokens(line, model=model)
        selected_lines.append(line)
        used_tokens += cost

    for line in optional_lines:
        cost = estimate_tokens(line, model=model)
        if used_tokens + cost <= max_estimated_tokens:
            selected_lines.append(line)
            used_tokens += cost
        else:
            omitted_count += 1

    formatted = (
        "Conversation Item Context (for reference resolution; revalidate live state before mutating):\n"
        + "\n".join(selected_lines)
        if selected_lines
        else ""
    )
    return SelectedContextPayload(
        intent=intent,
        critical_lines=critical_lines,
        optional_lines=[l for l in selected_lines if l not in critical_lines],
        formatted_text=formatted,
        estimated_tokens=used_tokens,
        retained_count=len(selected_lines),
        omitted_count=omitted_count,
    )
