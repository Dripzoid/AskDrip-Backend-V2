import copy
from dataclasses import dataclass, field
import re
from typing import Any

from app.data_refining.context_builder import SelectedContextPayload, select_relevant_context

# Sensitive keywords/patterns that must NEVER be stored in preference memory
_SENSITIVE_PATTERNS = (
    re.compile(r"\b\d{12,19}\b"),  # Card / bank numbers
    re.compile(r"\bcvv\b|\bupi\b|\bpin\b|\bpassword\b|\botp\b|\bpan\b|\baadhaar\b", re.IGNORECASE),
)

_KNOWN_COLORS = {
    "black", "white", "grey", "gray", "cream", "beige", "olive", "navy",
    "brown", "tan", "khaki", "blue", "maroon", "burgundy", "charcoal",
    "green", "sage", "pink", "lavender", "red", "purple", "yellow", "orange",
}
_KNOWN_SIZES = {"xs", "s", "m", "l", "xl", "xxl", "28", "30", "32", "34", "36"}
_KNOWN_STYLES = {
    "streetwear", "oversized", "minimal", "minimalist", "smart-casual",
    "casual", "formal", "ethnic", "festive", "activewear", "sportswear",
}
_KNOWN_CATEGORIES = {
    "men", "women", "kids", "tshirts", "tees", "shirts", "hoodies",
    "sweatshirts", "jackets", "jeans", "cargos", "trousers", "shorts",
    "kurtis", "kurtas", "sarees", "dresses", "sneakers", "shoes",
}


@dataclass
class CustomerPreferences:
    """
    Session-scoped customer preference memory.
    Note: Stored in server RAM per verified user_id; NOT persisted durably across restarts
    because Dripzoid does not expose a fashion-preference persistence API.
    """

    preferred_categories: list[str] = field(default_factory=list)
    preferred_colors: list[str] = field(default_factory=list)
    preferred_sizes: list[str] = field(default_factory=list)
    budget_max: float | None = None
    style_preferences: list[str] = field(default_factory=list)
    shopping_interests: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "preferred_categories": list(self.preferred_categories),
            "preferred_colors": list(self.preferred_colors),
            "preferred_sizes": list(self.preferred_sizes),
            "budget_max": self.budget_max,
            "style_preferences": list(self.style_preferences),
            "shopping_interests": list(self.shopping_interests),
        }

    def is_empty(self) -> bool:
        return not (
            self.preferred_categories
            or self.preferred_colors
            or self.preferred_sizes
            or self.budget_max is not None
            or self.style_preferences
            or self.shopping_interests
        )


def _merge_bounded(existing: list[str], additions: list[str], cap: int = 6) -> list[str]:
    merged = list(dict.fromkeys([*existing, *additions]))
    return merged[-cap:]


class CustomerMemoryStore:
    """Strictly isolated per-customer session preference memory."""

    def __init__(self) -> None:
        self._store: dict[str, CustomerPreferences] = {}

    def clear_all(self) -> None:
        self._store.clear()

    def get(self, user_id: str) -> CustomerPreferences:
        if user_id not in self._store:
            self._store[user_id] = CustomerPreferences()
        return self._store[user_id]

    def reset_user(self, user_id: str) -> None:
        self._store.pop(user_id, None)

    def update_from_message(self, user_id: str, text: str) -> CustomerPreferences:
        """
        Safely update non-sensitive shopping preferences from explicit customer statements
        and handle explicit corrections/resets.
        """
        prefs = self.get(user_id)
        cleaned = (text or "").strip()
        if not cleaned:
            return prefs

        if any(p.search(cleaned) for p in _SENSITIVE_PATTERNS):
            return prefs

        lower = cleaned.lower()

        if any(phrase in lower for phrase in ("forget my preferences", "clear my preferences", "reset my preferences")):
            self.reset_user(user_id)
            return self.get(user_id)

        if "forget my color" in lower or "clear my color" in lower:
            prefs.preferred_colors.clear()
        if "forget my size" in lower or "clear my size" in lower:
            prefs.preferred_sizes.clear()
        if "forget my budget" in lower or "clear my budget" in lower:
            prefs.budget_max = None

        # Only capture preferences when user expresses preference/fit/budget intent
        has_pref_signal = any(
            k in lower
            for k in (
                "i prefer", "i like", "my size", "size ", "under ", "budget",
                "my favorite", "favourite", "i wear", "i usually wear", "looking for",
            )
        )
        if not has_pref_signal:
            return prefs

        tokens = set(re.findall(r"\b[a-z0-9\-]+\b", lower))

        # Size extraction (explicit "size X" or "i wear X")
        size_matches = re.findall(r"\b(?:size|wear)\s+(xs|s|m|l|xl|xxl|28|30|32|34|36)\b", lower)
        if size_matches:
            prefs.preferred_sizes = _merge_bounded(
                prefs.preferred_sizes,
                [s.upper() for s in size_matches],
                cap=3,
            )

        # Budget extraction ("under 1500", "budget 2000", "below ₹1200")
        budget_match = re.search(r"\b(?:under|below|max|budget(?:\s+of)?)\s*(?:rs\.?|inr|₹)?\s*(\d{2,6})\b", lower)
        if budget_match:
            val = float(budget_match.group(1))
            if 50 <= val <= 200000:
                prefs.budget_max = val

        colors = [c for c in _KNOWN_COLORS if c in tokens]
        if colors and any(w in lower for w in ("prefer", "like", "favorite", "favourite", "love")):
            prefs.preferred_colors = _merge_bounded(prefs.preferred_colors, colors, cap=5)

        styles = [s for s in _KNOWN_STYLES if s in lower]
        if styles:
            prefs.style_preferences = _merge_bounded(prefs.style_preferences, styles, cap=4)

        categories = [cat for cat in _KNOWN_CATEGORIES if cat in tokens]
        if categories:
            prefs.preferred_categories = _merge_bounded(prefs.preferred_categories, categories, cap=5)

        return prefs

    def format_prompt_context(self, user_id: str) -> str:
        prefs = self._store.get(user_id)
        if not prefs or prefs.is_empty():
            return ""

        parts = []
        if prefs.preferred_categories:
            parts.append(f"categories={', '.join(prefs.preferred_categories)}")
        if prefs.preferred_colors:
            parts.append(f"colors={', '.join(prefs.preferred_colors)}")
        if prefs.preferred_sizes:
            parts.append(f"sizes={', '.join(prefs.preferred_sizes)}")
        if prefs.budget_max is not None:
            parts.append(f"max_budget_inr={int(prefs.budget_max)}")
        if prefs.style_preferences:
            parts.append(f"styles={', '.join(prefs.style_preferences)}")

        return "Session Customer Preferences (non-authoritative hints): " + "; ".join(parts)


customer_memory = CustomerMemoryStore()


@dataclass
class ConversationItemContext:
    """
    Non-PII, session-scoped compact entity index for one authenticated (user_id, conversation_id).
    Never stores raw upstream payloads, image arrays, semantic scores, addresses, or tracking histories.
    """

    recent_products: list[dict[str, Any]] = field(default_factory=list)
    recent_cart_items: list[dict[str, Any]] = field(default_factory=list)
    recent_wishlist_items: list[dict[str, Any]] = field(default_factory=list)
    recent_orders: list[dict[str, Any]] = field(default_factory=list)
    last_confirmation: dict[str, str] | None = None


class ConversationItemContextStore:
    """Strictly isolated per-(user_id, conversation_id) compact refined context store."""

    def __init__(self, max_conversations: int = 500) -> None:
        self._store: dict[tuple[str, str], ConversationItemContext] = {}
        self._max_conversations = max_conversations

    def clear_all(self) -> None:
        self._store.clear()

    def _get_or_create(self, user_id: str, conversation_id: str) -> ConversationItemContext:
        key = (user_id, conversation_id)
        if key not in self._store:
            if len(self._store) >= self._max_conversations:
                oldest_key = next(iter(self._store))
                self._store.pop(oldest_key, None)
            self._store[key] = ConversationItemContext()
        return self._store[key]

    def get_context_snapshot(self, user_id: str, conversation_id: str | None) -> dict[str, Any] | None:
        if not user_id or not conversation_id:
            return None
        ctx = self._store.get((user_id, conversation_id))
        if ctx is None:
            return None
        return copy.deepcopy({
            "recent_products": ctx.recent_products,
            "recent_cart_items": ctx.recent_cart_items,
            "recent_wishlist_items": ctx.recent_wishlist_items,
            "recent_orders": ctx.recent_orders,
            "last_confirmation": ctx.last_confirmation,
        })

    def record_compact_context(self, user_id: str, conversation_id: str, compact_ctx: Any) -> None:
        """Store compact refined context records produced by DRL `build_compact_context`."""
        if not user_id or not conversation_id or compact_ctx is None:
            return
        category = getattr(compact_ctx, "category", None)
        records = getattr(compact_ctx, "records", None)
        if not isinstance(records, list):
            return
        if category == "products":
            self.record_products(user_id, conversation_id, records)
        elif category == "cart":
            self.record_cart_items(user_id, conversation_id, records)
        elif category == "wishlist":
            self.record_wishlist_items(user_id, conversation_id, records)
        elif category == "orders":
            self.record_orders(user_id, conversation_id, records)

    def record_products(self, user_id: str, conversation_id: str, products: list[dict[str, Any]]) -> None:
        if not user_id or not conversation_id or not products:
            return
        ctx = self._get_or_create(user_id, conversation_id)
        compact: list[dict[str, Any]] = []
        for p in products[:6]:
            if not isinstance(p, dict):
                continue
            pid = p.get("product_id") if p.get("product_id") is not None else p.get("id")
            if not pid:
                continue
            entry: dict[str, Any] = {
                "id": str(pid),
                "name": str(p.get("name") or "")[:80],
                "price": p.get("price"),
                "sizes": [str(s) for s in (p.get("available_sizes") or p.get("sizes") or [])[:8]],
                "colors": [str(c) for c in (p.get("available_colors") or p.get("colors") or [])[:6]],
            }
            if p.get("stock") is not None:
                entry["stock"] = p.get("stock")
            compact.append(entry)
        if compact:
            ctx.recent_products = compact

    def record_cart_items(self, user_id: str, conversation_id: str, items: list[dict[str, Any]]) -> None:
        if not user_id or not conversation_id:
            return
        ctx = self._get_or_create(user_id, conversation_id)
        compact: list[dict[str, Any]] = []
        for item in items[:10]:
            if not isinstance(item, dict) or not item.get("cart_id"):
                continue
            compact.append({
                "cart_id": str(item["cart_id"]),
                "product_id": str(item.get("product_id") or ""),
                "name": str(item.get("name") or "")[:80],
                "size": item.get("size") if "size" in item else item.get("selectedSize"),
                "color": item.get("color") if "color" in item else item.get("selectedColor"),
                "quantity": item.get("quantity"),
                "price": item.get("price"),
            })
        ctx.recent_cart_items = compact

    def record_wishlist_items(self, user_id: str, conversation_id: str, items: list[dict[str, Any]]) -> None:
        if not user_id or not conversation_id:
            return
        ctx = self._get_or_create(user_id, conversation_id)
        compact: list[dict[str, Any]] = []
        for item in items[:10]:
            if not isinstance(item, dict) or not item.get("product_id"):
                continue
            compact.append({
                "product_id": str(item["product_id"]),
                "name": str(item.get("name") or "")[:80],
                "price": item.get("price"),
            })
        ctx.recent_wishlist_items = compact

    def record_orders(self, user_id: str, conversation_id: str, orders: list[dict[str, Any]]) -> None:
        if not user_id or not conversation_id:
            return
        ctx = self._get_or_create(user_id, conversation_id)
        compact: list[dict[str, Any]] = []
        for order in orders[:6]:
            if not isinstance(order, dict):
                continue
            oid = order.get("order_id") if order.get("order_id") is not None else order.get("id")
            onum = order.get("order_number") if order.get("order_number") is not None else order.get("orderNumber")
            if not oid and not onum:
                continue
            entry: dict[str, Any] = {}
            if oid:
                entry["order_id"] = str(oid)
            if onum:
                entry["order_number"] = str(onum)
            for key in ("status", "shipment_status", "total_amount", "created_at", "courier_name", "tracking_number"):
                if order.get(key) is not None:
                    entry[key] = order[key]
            compact.append(entry)
        if compact:
            ctx.recent_orders = compact

    def record_confirmation_state(
        self,
        user_id: str,
        conversation_id: str,
        *,
        tool_name: str,
        status: str,
        summary: str,
    ) -> None:
        if not user_id or not conversation_id:
            return
        ctx = self._get_or_create(user_id, conversation_id)
        ctx.last_confirmation = {
            "tool_name": tool_name,
            "status": status,
            "summary": summary[:140],
        }

    def select_prompt_context(
        self,
        user_id: str,
        conversation_id: str | None,
        *,
        prompt: str,
        max_estimated_tokens: int = 600,
        model: str | None = None,
    ) -> SelectedContextPayload:
        if not user_id or not conversation_id:
            return select_relevant_context(prompt=prompt, max_estimated_tokens=max_estimated_tokens, model=model)
        ctx = self._store.get((user_id, conversation_id))
        if ctx is None:
            return select_relevant_context(prompt=prompt, max_estimated_tokens=max_estimated_tokens, model=model)
        return select_relevant_context(
            prompt=prompt,
            recent_products=ctx.recent_products,
            recent_cart_items=ctx.recent_cart_items,
            recent_wishlist_items=ctx.recent_wishlist_items,
            recent_orders=ctx.recent_orders,
            last_confirmation=ctx.last_confirmation,
            max_estimated_tokens=max_estimated_tokens,
            model=model,
        )

    def format_prompt_context(
        self,
        user_id: str,
        conversation_id: str | None,
        *,
        prompt: str | None = None,
        max_estimated_tokens: int = 600,
        model: str | None = None,
    ) -> str:
        if not user_id or not conversation_id:
            return ""
        ctx = self._store.get((user_id, conversation_id))
        if ctx is None:
            return ""

        if prompt is not None:
            return self.select_prompt_context(
                user_id,
                conversation_id,
                prompt=prompt,
                max_estimated_tokens=max_estimated_tokens,
                model=model,
            ).formatted_text

        lines: list[str] = []
        if ctx.recent_products:
            prod_str = "; ".join(
                f"#{idx}: id={p['id']}, name={p['name']}, price={p.get('price')}, sizes={p['sizes']}, colors={p['colors']}"
                for idx, p in enumerate(ctx.recent_products, start=1)
            )
            lines.append(f"- Last shown products: {prod_str}")
        if ctx.recent_cart_items:
            cart_str = "; ".join(
                f"#{idx}: cart_id={c['cart_id']}, product_id={c['product_id']}, name={c['name']}, "
                f"size={c['size']}, color={c['color']}, qty={c['quantity']}"
                for idx, c in enumerate(ctx.recent_cart_items, start=1)
            )
            lines.append(f"- Last viewed cart items: {cart_str}")
        if ctx.recent_wishlist_items:
            wl_str = "; ".join(
                f"#{idx}: product_id={w['product_id']}, name={w['name']}"
                for idx, w in enumerate(ctx.recent_wishlist_items, start=1)
            )
            lines.append(f"- Last viewed wishlist items: {wl_str}")
        if ctx.recent_orders:
            ord_str = "; ".join(
                f"#{idx}: order_id={o.get('order_id')}, order_number={o.get('order_number')}, "
                f"status={o.get('status')}, shipment={o.get('shipment_status')}, total={o.get('total_amount')}"
                for idx, o in enumerate(ctx.recent_orders, start=1)
            )
            lines.append(f"- Last viewed orders: {ord_str}")
        if ctx.last_confirmation:
            lc = ctx.last_confirmation
            lines.append(
                f"- Latest confirmation state in this chat: tool={lc['tool_name']}, "
                f"status={lc['status']} ({lc['summary']})"
            )

        if not lines:
            return ""
        return "Conversation Item Context (for reference resolution; revalidate live state before mutating):\n" + "\n".join(lines)


conversation_item_context = ConversationItemContextStore()
