import copy
import re
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from app.data_refining.base import DomainKind, RefinementError

_KEY_SPLIT_RE = re.compile(r"[^a-z0-9]+")

# Explicit allow/deny vocabulary for credentials, tokens, cookies, internal keys, and PII.
SENSITIVE_FIELD_NAMES: frozenset[str] = frozenset({
    "jwt",
    "token",
    "raw_token",
    "access_token",
    "refresh_token",
    "id_token",
    "authorization",
    "auth_header",
    "bearer",
    "cookie",
    "cookies",
    "session_id",
    "session_token",
    "x_internal_key",
    "internal_key",
    "api_key",
    "secret",
    "secret_key",
    "password",
    "password_hash",
    "pin",
    "otp",
    "cvv",
    "card_number",
    "pan",
    "upi_pin",
    "bank_account",
    "payment_details",
    "shipping_address",
    "billing_address",
    "street",
    "address_line",
    "phone",
    "phone_number",
    "mobile",
    "email",
    "email_address",
})

_SENSITIVE_COMPACT_NAMES: frozenset[str] = frozenset(
    name.replace("_", "") for name in SENSITIVE_FIELD_NAMES
)


def _canonical_key_tokens(key: str) -> tuple[str, str]:
    # Handle camelCase and snake_case consistently (e.g. shippingAddress -> shipping_address)
    with_underscores = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", key).lower()
    normalized = _KEY_SPLIT_RE.sub("_", with_underscores).strip("_")
    compact = normalized.replace("_", "")
    return normalized, compact


def is_sensitive_field(field_name: str) -> bool:
    """Return True if field_name identifies auth, secret, payment credential, or sensitive PII data."""
    if not isinstance(field_name, str) or not field_name.strip():
        return False
    normalized, compact = _canonical_key_tokens(field_name)
    return normalized in SENSITIVE_FIELD_NAMES or compact in _SENSITIVE_COMPACT_NAMES


def redact_sensitive_fields(
    data: dict[str, Any],
    *,
    prefix: str = "",
) -> tuple[dict[str, Any], list[str]]:
    """
    Return a detached copy of `data` with all sensitive keys stripped recursively.
    Does not mutate the input dictionary.
    """
    cleaned: dict[str, Any] = {}
    redacted: list[str] = []

    for key, value in data.items():
        path = f"{prefix}.{key}" if prefix else key
        if is_sensitive_field(key):
            redacted.append(path)
            continue
        if isinstance(value, dict):
            nested_cleaned, nested_redacted = redact_sensitive_fields(value, prefix=path)
            cleaned[key] = nested_cleaned
            redacted.extend(nested_redacted)
        elif isinstance(value, list):
            new_list: list[Any] = []
            for idx, item in enumerate(value):
                if isinstance(item, dict):
                    item_cleaned, item_redacted = redact_sensitive_fields(item, prefix=f"{path}[{idx}]")
                    new_list.append(item_cleaned)
                    redacted.extend(item_redacted)
                else:
                    new_list.append(copy.deepcopy(item))
            cleaned[key] = new_list
        else:
            cleaned[key] = copy.deepcopy(value)

    return cleaned, redacted


class DomainRefinementPolicy(BaseModel):
    """Defines field separation, bounds, and truncation protection for one commerce domain."""

    model_config = ConfigDict(frozen=True)

    domain: DomainKind
    llm_allowed_fields: tuple[str, ...]
    frontend_preserved_fields: tuple[str, ...]
    internal_execution_fields: tuple[str, ...] = ()
    critical_fields: tuple[str, ...] = ()
    optional_fields: tuple[str, ...] = ()
    identity_fields: tuple[str, ...] = ()
    max_llm_items: int = Field(default=10, ge=1, le=50)
    max_frontend_items: int = Field(default=50, ge=1, le=200)
    max_llm_tokens: int = Field(default=1400, ge=64, le=16000)
    string_max_lengths: dict[str, int] = Field(default_factory=dict)


DOMAIN_POLICIES: dict[DomainKind, DomainRefinementPolicy] = {
    "product_search": DomainRefinementPolicy(
        domain="product_search",
        llm_allowed_fields=(
            "product_id",
            "id",
            "name",
            "price",
            "description",
            "available_sizes",
            "available_colors",
            "category",
            "sizes",
            "colors",
            "stock",
            "totalStock",
            "semanticScore",
        ),
        frontend_preserved_fields=(
            "id",
            "name",
            "slug",
            "price",
            "actualPrice",
            "originalPrice",
            "category",
            "subcategory",
            "description",
            "colors",
            "sizes",
            "sizeStock",
            "stock",
            "totalStock",
            "image",
            "images",
            "rating",
            "semanticScore",
        ),
        internal_execution_fields=("id", "price", "sizes", "colors", "sizeStock", "stock", "totalStock"),
        critical_fields=("product_id", "id", "name", "price", "available_sizes", "available_colors", "stock"),
        optional_fields=("description", "category", "semanticScore", "totalStock"),
        identity_fields=("product_id", "id"),
        max_llm_items=8,
        max_frontend_items=20,
        max_llm_tokens=1400,
        string_max_lengths={"name": 120, "description": 200, "category": 60, "subcategory": 60},
    ),
    "product_details": DomainRefinementPolicy(
        domain="product_details",
        llm_allowed_fields=(
            "product_id",
            "id",
            "name",
            "price",
            "actualPrice",
            "originalPrice",
            "category",
            "subcategory",
            "available_colors",
            "available_sizes",
            "colors",
            "sizes",
            "sizeStock",
            "stock",
            "totalStock",
            "rating",
            "description",
        ),
        frontend_preserved_fields=(
            "id",
            "name",
            "slug",
            "price",
            "actualPrice",
            "originalPrice",
            "category",
            "subcategory",
            "colors",
            "sizes",
            "sizeStock",
            "stock",
            "totalStock",
            "image",
            "images",
            "rating",
            "description",
        ),
        internal_execution_fields=("id", "price", "sizes", "colors", "sizeStock", "stock", "totalStock"),
        critical_fields=("product_id", "id", "name", "price", "available_sizes", "available_colors", "sizeStock", "stock"),
        optional_fields=("actualPrice", "originalPrice", "category", "subcategory", "rating", "description"),
        identity_fields=("product_id", "id"),
        max_llm_items=5,
        max_frontend_items=10,
        max_llm_tokens=1200,
        string_max_lengths={"name": 120, "description": 400, "category": 60},
    ),
    "cart": DomainRefinementPolicy(
        domain="cart",
        llm_allowed_fields=(
            "cart_id",
            "product_id",
            "name",
            "quantity",
            "selectedSize",
            "selectedColor",
            "price",
            "stock",
        ),
        frontend_preserved_fields=(
            "cart_id",
            "product_id",
            "quantity",
            "selectedSize",
            "selectedColor",
            "name",
            "price",
            "images",
            "stock",
        ),
        internal_execution_fields=("cart_id", "product_id", "quantity", "selectedSize", "selectedColor", "price", "stock"),
        critical_fields=("cart_id", "product_id", "name", "quantity", "price"),
        optional_fields=("selectedSize", "selectedColor", "stock"),
        identity_fields=("cart_id", "product_id"),
        max_llm_items=15,
        max_frontend_items=50,
        max_llm_tokens=1200,
        string_max_lengths={"name": 120, "selectedSize": 24, "selectedColor": 40},
    ),
    "wishlist": DomainRefinementPolicy(
        domain="wishlist",
        llm_allowed_fields=("product_id", "name", "price"),
        frontend_preserved_fields=("id", "product_id", "name", "price", "images", "created_at"),
        internal_execution_fields=("id", "product_id", "name", "price"),
        critical_fields=("product_id", "name", "price"),
        optional_fields=("images", "created_at"),
        identity_fields=("product_id", "id"),
        max_llm_items=15,
        max_frontend_items=50,
        max_llm_tokens=1000,
        string_max_lengths={"name": 120},
    ),
    "order_history": DomainRefinementPolicy(
        domain="order_history",
        llm_allowed_fields=(
            "order_id",
            "id",
            "order_number",
            "orderNumber",
            "status",
            "orderStatus",
            "shipment_status",
            "shipmentStatus",
            "total_amount",
            "totalAmount",
            "payment_status",
            "paymentStatus",
            "created_at",
            "createdAt",
            "delivery_date",
            "deliveryDate",
            "item_count",
            "itemCount",
            "items_summary",
        ),
        frontend_preserved_fields=(
            "id",
            "orderNumber",
            "createdAt",
            "totalAmount",
            "paymentMethod",
            "paymentStatus",
            "orderStatus",
            "shipmentStatus",
            "deliveryDate",
            "courierName",
            "trackingNumber",
            "itemCount",
        ),
        internal_execution_fields=("id", "orderNumber", "orderStatus", "shipmentStatus"),
        critical_fields=("order_id", "id", "order_number", "orderNumber", "status", "orderStatus", "total_amount", "totalAmount"),
        optional_fields=("shipment_status", "shipmentStatus", "delivery_date", "deliveryDate", "payment_status", "paymentStatus", "item_count", "itemCount", "items_summary"),
        identity_fields=("order_id", "id", "order_number", "orderNumber"),
        max_llm_items=10,
        max_frontend_items=25,
        max_llm_tokens=1400,
        string_max_lengths={"order_number": 64, "orderNumber": 64, "status": 40, "orderStatus": 40, "shipmentStatus": 40},
    ),
    "order_details": DomainRefinementPolicy(
        domain="order_details",
        llm_allowed_fields=(
            "order_id",
            "id",
            "order_number",
            "orderNumber",
            "order_status",
            "status",
            "total_amount",
            "totalAmount",
            "payment_method",
            "paymentMethod",
            "payment_status",
            "paymentStatus",
            "delivery_date",
            "deliveryDate",
            "created_at",
            "createdAt",
            "shipping_region",
            "items",
            "shipment",
        ),
        frontend_preserved_fields=(
            "id",
            "orderNumber",
            "status",
            "totalAmount",
            "paymentMethod",
            "paymentStatus",
            "deliveryDate",
            "createdAt",
            "updatedAt",
            "destination",
            "items",
            "shipment",
        ),
        internal_execution_fields=("id", "orderNumber", "status", "totalAmount", "shipment"),
        critical_fields=("order_id", "id", "order_number", "orderNumber", "order_status", "status", "total_amount", "totalAmount"),
        optional_fields=("payment_method", "paymentMethod", "payment_status", "paymentStatus", "delivery_date", "deliveryDate", "shipping_region"),
        identity_fields=("order_id", "id", "order_number", "orderNumber"),
        max_llm_items=5,
        max_frontend_items=20,
        max_llm_tokens=1400,
        string_max_lengths={"orderNumber": 64, "order_number": 64, "status": 40, "order_status": 40},
    ),
    "shipment_tracking": DomainRefinementPolicy(
        domain="shipment_tracking",
        llm_allowed_fields=(
            "order_id",
            "order_number",
            "order_status",
            "shipment_status",
            "tracking_number",
            "courier_name",
            "tracking_url",
            "estimated_delivery",
            "delivered_at",
            "latest_event",
            "recent_events",
            "timestamps",
        ),
        frontend_preserved_fields=(
            "order_id",
            "order_number",
            "order_status",
            "shipment_status",
            "tracking_number",
            "courier_name",
            "tracking_url",
            "latest_event",
            "timestamps",
            "events",
        ),
        internal_execution_fields=("order_id", "order_number", "tracking_number"),
        critical_fields=("order_id", "order_number", "order_status", "shipment_status"),
        optional_fields=("tracking_number", "courier_name", "tracking_url", "estimated_delivery", "delivered_at", "latest_event", "recent_events", "timestamps"),
        identity_fields=("order_id", "order_number", "tracking_number"),
        max_llm_items=5,
        max_frontend_items=10,
        max_llm_tokens=1200,
        string_max_lengths={"order_number": 64, "courier_name": 80, "shipment_status": 60},
    ),
}


def get_policy(domain: DomainKind) -> DomainRefinementPolicy:
    policy = DOMAIN_POLICIES.get(domain)
    if policy is None:
        raise RefinementError(
            f"Unsupported refinement domain '{domain}'.",
            error_code="unsupported_domain",
        )
    return policy
