from dataclasses import dataclass, field
import re
from typing import Any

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
