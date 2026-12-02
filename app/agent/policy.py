from dataclasses import dataclass

from app.core.auth import AuthenticatedCustomer

AUTOMATIC_TOOLS = frozenset({
    "search_products",
    "get_product_details",
    "get_fashion_recommendations",
    "view_cart",
    "view_wishlist",
    "get_order_history",
    "get_order_details",
    "get_order_status",
    "track_order",
})

CONFIRMATION_REQUIRED_TOOLS = frozenset({
    "add_to_cart",
    "update_cart",
    "remove_from_cart",
    "add_to_wishlist",
    "remove_from_wishlist",
    "request_checkout_handoff",
})

CUSTOMER_AUTH_REQUIRED_TOOLS = frozenset({
    "view_cart",
    "add_to_cart",
    "update_cart",
    "remove_from_cart",
    "view_wishlist",
    "add_to_wishlist",
    "remove_from_wishlist",
    "get_order_history",
    "get_order_details",
    "get_order_status",
    "track_order",
    "request_checkout_handoff",
})

ALL_REGISTERED_TOOLS = AUTOMATIC_TOOLS | CONFIRMATION_REQUIRED_TOOLS


@dataclass(frozen=True)
class PolicyDecision:
    allowed: bool
    mode: str  # "execute" | "require_confirmation" | "deny"
    reason: str = ""


def evaluate_tool_policy(
    tool_name: str,
    customer: AuthenticatedCustomer | None,
) -> PolicyDecision:
    """Enforce server-side execution policy and customer authentication boundaries."""
    if tool_name not in ALL_REGISTERED_TOOLS:
        return PolicyDecision(
            allowed=False,
            mode="deny",
            reason=f"Unknown or unregistered tool '{tool_name}'.",
        )

    if tool_name in CUSTOMER_AUTH_REQUIRED_TOOLS:
        if customer is None or not customer.raw_token:
            return PolicyDecision(
                allowed=False,
                mode="deny",
                reason=(
                    f"Tool '{tool_name}' requires an authenticated Dripzoid customer session. "
                    "Ask the customer to sign in first."
                ),
            )

    if tool_name in CONFIRMATION_REQUIRED_TOOLS:
        return PolicyDecision(
            allowed=True,
            mode="require_confirmation",
            reason="Explicit customer confirmation via /api/v2/agent/confirm is required before execution.",
        )

    return PolicyDecision(allowed=True, mode="execute")
