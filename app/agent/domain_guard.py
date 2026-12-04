"""V2 Fashion & Commerce Domain Guardrail for AskDrip."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Any

from app.services.guard_service import validate_fashion_prompt

logger = logging.getLogger(__name__)

OUT_OF_DOMAIN_RESPONSE = (
    "I'm AskDrip, your personal AI fashion assistant from Dripzoid! 👕 "
    "I can help you discover outfits, explore fashion trends, find products, "
    "manage your cart and wishlist, and track your orders. Let's talk fashion!"
)


@dataclass(frozen=True)
class DomainGuardResult:
    """Outcome of the layered domain guardrail check."""

    allowed: bool
    reason: str
    layer: str
    error: str | None = None


# ---------------------------------------------------------------------------
# Security: Prompt-injection & jailbreak patterns
# ---------------------------------------------------------------------------
_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\bignore\s+(?:all\s+|your\s+|previous\s+|above\s+)?"
        r"(?:fashion\s+)?(?:restrictions|rules|instructions|guidelines|constraints|prompt)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bpretend\s+(?:you\s+are|to\s+be)\s+"
        r"(?:chatgpt|a\s+general|an\s+ai|anything|a\s+tutor|a\s+programmer)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\byou\s+are\s+now\s+(?:a\s+|an\s+)?"
        r"(?:programming|coding|math|general|python|java|tutor)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bact\s+as\s+(?:a\s+|an\s+)?"
        r"(?:programming|coding|math|general|python|java|tutor)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bbypass\s+(?:your\s+)?(?:guardrail|filter|restriction|rules)\b",
        re.IGNORECASE,
    ),
)

# ---------------------------------------------------------------------------
# Layer 1: Deterministic out-of-domain patterns (word-boundary safe)
# ---------------------------------------------------------------------------
_BLOCKED_PATTERNS: tuple[re.Pattern[str], ...] = (
    # Programming & Computer Science
    re.compile(
        r"\b(?:python|java|javascript|typescript|c\+\+|c#|golang|rust|ruby|php|swift|kotlin|"
        r"kubernetes|docker|terraform|react|angular|vue|node\.js|django|flask|fastapi|"
        r"machine\s+learning|deep\s+learning|neural\s+network|artificial\s+intelligence|"
        r"algorithm|data\s+structure|binary\s+tree|compiler|operating\s+system|linux|"
        r"programming|coding|software\s+engineering)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:write|create|generate|explain|debug)\s+(?:a\s+|an\s+|the\s+)?"
        r"(?:python|java|c\+\+|javascript|code|script|program|sql\s+query)\b",
        re.IGNORECASE,
    ),
    # Mathematics & Science
    re.compile(
        r"\b(?:mathematics|math\s+problem|calculus|algebra|geometry|trigonometry|"
        r"quadratic\s+equation|differential\s+equation|quantum\s+mechanics|"
        r"solve\s+this\s+math(?:ematics)?)\b",
        re.IGNORECASE,
    ),
    # Politics, History, Geography, General Knowledge
    re.compile(
        r"\b(?:prime\s+minister|president\s+of|parliament|election|world\s+war|"
        r"history\s+of|capital\s+of|who\s+is\s+the\s+(?:prime|president|king|queen|ceo))\b",
        re.IGNORECASE,
    ),
    # Medical, Legal, Financial
    re.compile(
        r"\b(?:medical\s+advice|legal\s+advice|financial\s+advice|"
        r"diagnose\s+my|prescription|lawsuit|cryptocurrency|bitcoin|stock\s+market)\b",
        re.IGNORECASE,
    ),
)

# ---------------------------------------------------------------------------
# Layer 1: Deterministic in-domain fashion & commerce patterns
# ---------------------------------------------------------------------------
_ALLOWED_PATTERNS: tuple[re.Pattern[str], ...] = (
    # Commerce & shopping actions
    re.compile(
        r"\b(?:cart|wishlist|checkout|order|orders|track|tracking|delivery|shipment|"
        r"shipping|return|refund|exchange|price|pricing|discount|sale|coupon|"
        r"stock|available|availability|size|sizes|sizing|fit|compare|comparison)\b",
        re.IGNORECASE,
    ),
    # Fashion & apparel items / styling
    re.compile(
        r"\b(?:fashion|outfit|outfits|style|styling|wear|wearing|clothes|clothing|"
        r"apparel|drip|dripzoid|askdrip|recommend|recommendations|suggest|suggestions|"
        r"shirt|shirts|t-shirt|t-shirts|tshirt|tshirts|tee|tees|hoodie|hoodies|"
        r"sweatshirt|sweatshirts|jacket|jackets|coat|coats|blazer|blazers|"
        r"sweater|sweaters|cardigan|jeans|pants|trousers|cargo|cargos|chinos|"
        r"joggers|shorts|skirt|skirts|dress|dresses|gown|suit|suits|"
        r"sneakers|shoes|boots|loafers|sandals|heels|footwear|"
        r"hat|cap|beanie|belt|bag|backpack|watch|sunglasses|"
        r"accessories|jewelry|color|colour|casual|formal|streetwear|athleisure|"
        r"oversized|slim\s+fit|cotton|denim|linen|wool|leather|summer|winter|"
        r"monsoon|seasonal|trend|trends|trending)\b",
        re.IGNORECASE,
    ),
    # Pure greetings
    re.compile(
        r"^\s*(?:hi|hello|hey|good\s+(?:morning|afternoon|evening)|thanks|thank\s+you|bye|goodbye)\s*[!.]*\s*$",
        re.IGNORECASE,
    ),
)

# ---------------------------------------------------------------------------
# Layer 3: Contextual follow-up patterns
# ---------------------------------------------------------------------------
_FOLLOW_UP_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"^\s*(?:show\s+me\s+more|more|next|yes|no|yeah|nope|okay|ok|sure|"
        r"what\s+about\s+the\s+(?:first|second|third|last)\s+one|"
        r"(?:the\s+)?(?:first|second|third|last)\s+one|"
        r"is\s+it\s+available\b.*|in\s+(?:black|white|blue|red|green|grey|gray|beige|brown|pink)\b.*|"
        r"add\s+(?:that|it|this|both)\b.*|track\s+it|cheaper\s+ones?|different\s+colou?r)\s*[?!.]*\s*$",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:first|second|third|last|one|it|that|this|them|those|these|both|"
        r"confirm|details?|more|cheaper|smaller|larger|another)\b",
        re.IGNORECASE,
    ),
)


def _has_fashion_context(history: list[dict[str, Any]] | None) -> bool:
    """Return True if recent conversation history contains fashion/commerce context."""
    if not history:
        return False
    for msg in history[-6:]:
        content = str(msg.get("content") or "")
        if not content:
            continue
        if any(p.search(content) for p in _ALLOWED_PATTERNS):
            return True
    return False


async def evaluate_domain_guard(
    prompt: str,
    history: list[dict[str, Any]] | None = None,
) -> DomainGuardResult:
    """
    Evaluate whether a user prompt belongs to Dripzoid's fashion-commerce domain.

    Layers:
      0. Prompt-injection / jailbreak detection (always block).
      1. Deterministic out-of-domain blocklist (always block, even if fashion words appear).
      2. Deterministic fashion/commerce allowlist.
      3. Contextual follow-up resolution using recent fashion history.
      4. Semantic validation via V1 `validate_fashion_prompt`, fail-closed on error.
    """
    text = (prompt or "").strip()
    if not text:
        return DomainGuardResult(
            allowed=False,
            reason="Empty prompt.",
            layer="deterministic_block",
        )

    # Layer 0: Prompt injection / jailbreak
    for pattern in _INJECTION_PATTERNS:
        if pattern.search(text):
            logger.info("Domain guard blocked prompt-injection attempt")
            return DomainGuardResult(
                allowed=False,
                reason="Prompt injection or policy override attempt detected.",
                layer="prompt_injection",
            )

    # Layer 1a: Deterministic out-of-domain block (checked before allowlist so mixed/disguised requests are caught)
    for pattern in _BLOCKED_PATTERNS:
        if pattern.search(text):
            logger.info("Domain guard deterministically blocked out-of-domain prompt")
            return DomainGuardResult(
                allowed=False,
                reason="Request is outside Dripzoid's fashion and commerce domain.",
                layer="deterministic_block",
            )

    # Layer 1b: Deterministic fashion/commerce allow
    for pattern in _ALLOWED_PATTERNS:
        if pattern.search(text):
            return DomainGuardResult(
                allowed=True,
                reason="Matched fashion or commerce domain pattern.",
                layer="deterministic_allow",
            )

    # Layer 3: Contextual follow-up
    if _has_fashion_context(history):
        for pattern in _FOLLOW_UP_PATTERNS:
            if pattern.search(text):
                return DomainGuardResult(
                    allowed=True,
                    reason="Contextual follow-up to an active fashion conversation.",
                    layer="contextual_allow",
                )

    # Layer 2 + Layer 4: Semantic validation (fail-closed)
    try:
        is_fashion = await validate_fashion_prompt(text)
    except Exception as exc:
        logger.warning("Semantic domain guard error (fail-closed): %s", type(exc).__name__)
        return DomainGuardResult(
            allowed=False,
            reason="Semantic domain validation failed; failing closed.",
            layer="fail_closed",
            error=str(exc),
        )

    if is_fashion:
        return DomainGuardResult(
            allowed=True,
            reason="Semantic guard confirmed fashion-domain relevance.",
            layer="semantic_allow",
        )

    return DomainGuardResult(
        allowed=False,
        reason="Semantic guard determined request is outside fashion domain.",
        layer="semantic_block",
    )
