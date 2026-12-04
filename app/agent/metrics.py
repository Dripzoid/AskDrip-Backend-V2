import contextvars
from dataclasses import dataclass, field
import json
import logging
import math
import re
import time
from typing import Any

from pydantic import BaseModel

from app.agent.policy import ALL_REGISTERED_TOOLS
from app.core.logging import request_id_ctx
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
)

logger = logging.getLogger(__name__)

ALLOWED_HTTP_METHODS: frozenset[str] = frozenset({"GET", "POST", "PUT", "DELETE"})

ALLOWED_DRIPZOID_CONTEXTS: frozenset[str] = frozenset({
    "embed_text",
    "get_kb_vectors",
    "get_product_vectors",
    "search_products",
    "list_products",
    "get_product_by_id",
    "get_cart",
    "add_to_cart",
    "update_cart_item",
    "remove_cart_item",
    "get_wishlist",
    "add_to_wishlist",
    "remove_from_wishlist",
    "get_orders",
    "get_order_by_id",
    "track_order",
    "create_conversation",
    "get_conversations",
    "get_conversation_messages",
    "save_message",
})

ALLOWED_PERSISTENCE_OUTCOMES: frozenset[str] = frozenset({"not_attempted", "success", "failure"})
ALLOWED_GROQ_OUTCOMES: frozenset[str] = frozenset({"success", "error"})
ALLOWED_DRIPZOID_OUTCOMES: frozenset[str] = frozenset({"success", "retry", "error"})
ALLOWED_TOOL_STATUSES: frozenset[str] = frozenset({
    "success",
    "confirmation_required",
    "blocked",
    "unavailable",
    "error",
})
ALLOWED_TURN_OUTCOMES: frozenset[str] = frozenset({
    "in_progress",
    "success",
    "greeting",
    "max_iterations",
    "error",
    "exception",
})
ALLOWED_CONVERSATION_ACTIONS: frozenset[str] = frozenset({"none", "create", "load_history"})
ALLOWED_REFINEMENT_DOMAINS: frozenset[str] = frozenset({
    "product_search",
    "product_details",
    "cart",
    "wishlist",
    "order_history",
    "order_details",
    "shipment_tracking",
    "fashion_recommendations",
    "order_status",
    "other",
})
ALLOWED_CONFIRMATION_ACTIONS: frozenset[str] = frozenset({"proposal", "confirm", "cancel"})
ALLOWED_CONFIRMATION_OUTCOMES: frozenset[str] = frozenset({
    "pending",
    "executed",
    "cancelled",
    "expired",
    "rejected",
    "upstream_error",
    "error",
})
ALLOWED_CONFIRMATION_REASONS: frozenset[str] = frozenset({
    "none",
    "not_found",
    "forbidden",
    "conversation_mismatch",
    "integrity_mismatch",
    "expired",
    "already_cancelled",
    "already_executed",
    "in_progress",
    "price_changed",
    "insufficient_stock",
    "out_of_stock",
    "missing_variant",
    "invalid_variant",
    "already_in_wishlist",
    "empty_cart",
    "pending_conflict",
    "auth_error",
    "upstream_error",
    "validation_error",
    "unexpected_error",
    "confirmation_error",
    "unsupported_tool",
})

MAX_REASONABLE_TOKEN_COUNT = 10_000_000
MAX_LOGGED_TOOL_CALLS = 20
_SAFE_ERROR_TYPE_RE = re.compile(r"[A-Za-z0-9_]{1,64}")

_ALLOWED_TOKEN_USAGE_KEYS: tuple[str, ...] = (
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "reasoning_tokens",
)

_ALLOWED_TOOL_META_TYPES: dict[str, type] = {
    "query_len": int,
    "query_words": int,
    "has_category": bool,
    "has_min_price": bool,
    "has_max_price": bool,
    "has_color": bool,
    "has_size": bool,
    "in_stock_only": bool,
    "limit": int,
    "has_occasion": bool,
    "has_season": bool,
    "has_product_id": bool,
    "quantity": int,
    "has_cart_id": bool,
    "page": int,
    "has_status": bool,
    "is_drip_number": bool,
    "has_note": bool,
    "tool_known": bool,
    "validation": str,
}

_ALLOWED_VALIDATION_MARKERS: frozenset[str] = frozenset({"unvalidated", "malformed", "invalid_meta"})

current_metrics_ctx: contextvars.ContextVar["TurnMetrics | None"] = contextvars.ContextVar(
    "v2_turn_metrics",
    default=None,
)


def sanitize_tool_name(tool_name: str | None) -> str:
    """Restrict logged tool names strictly to registered tools."""
    cleaned = str(tool_name or "").strip()
    return cleaned if cleaned in ALL_REGISTERED_TOOLS else "unknown_tool"


def sanitize_dripzoid_context(context: str | None) -> str:
    """Restrict logged Dripzoid context labels to the verified client allowlist."""
    cleaned = str(context or "").strip()
    return cleaned if cleaned in ALLOWED_DRIPZOID_CONTEXTS else "other"


def sanitize_http_method(method: str | None) -> str:
    """Restrict logged HTTP methods to expected verbs."""
    cleaned = str(method or "").strip().upper()
    return cleaned if cleaned in ALLOWED_HTTP_METHODS else "OTHER"


def _round_ms(start_perf: float, end_perf: float | None = None) -> float:
    end = time.perf_counter() if end_perf is None else end_perf
    return round(max(0.0, (end - start_perf) * 1000.0), 3)


def _safe_nonnegative_token_int(value: Any) -> int | None:
    """Accept only finite, non-boolean, integral, non-negative numbers within token ceiling."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        if 0 <= value <= MAX_REASONABLE_TOKEN_COUNT:
            return value
        return None
    if isinstance(value, float):
        if math.isfinite(value) and 0.0 <= value <= MAX_REASONABLE_TOKEN_COUNT and value.is_integer():
            return int(value)
        return None
    return None


def _safe_duration_ms(value: Any) -> float:
    """Accept only finite, non-boolean, non-negative durations; fallback to 0.0."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0.0
    try:
        numeric = float(value)
    except (TypeError, ValueError, OverflowError):
        return 0.0
    if not math.isfinite(numeric) or numeric < 0.0:
        return 0.0
    return round(numeric, 3)


def _safe_http_status(value: Any) -> int | None:
    """Accept only integer HTTP status codes in 100..599, else None."""
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    if 100 <= value <= 599:
        return value
    return None


def _safe_nonnegative_int(value: Any, *, default: int = 0) -> int:
    """Accept only non-boolean non-negative integers, else default."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return default
    return value


def _sanitize_label(value: Any, allowlist: frozenset[str], *, fallback: str = "unknown") -> str:
    cleaned = str(value or "").strip() if isinstance(value, str) else ""
    return cleaned if cleaned in allowlist else fallback


def _sanitize_error_type(value: Any) -> str | None:
    if not isinstance(value, str) or not value:
        return None
    cleaned = value.strip()
    return cleaned if _SAFE_ERROR_TYPE_RE.fullmatch(cleaned) else "UnknownError"


def validate_token_usage(usage: Any) -> dict[str, int] | None:
    """Validate and copy allowlisted token usage counts safely without raising."""
    try:
        if not isinstance(usage, dict):
            return None

        extracted: dict[str, int] = {}
        for key in _ALLOWED_TOKEN_USAGE_KEYS:
            parsed = _safe_nonnegative_token_int(usage.get(key))
            if parsed is not None:
                extracted[key] = parsed

        details = usage.get("completion_tokens_details")
        if isinstance(details, dict):
            nested_reasoning = _safe_nonnegative_token_int(details.get("reasoning_tokens"))
            if nested_reasoning is not None:
                extracted["reasoning_tokens"] = nested_reasoning

        return extracted or None
    except Exception:
        return None


def extract_safe_token_usage(data: Any) -> dict[str, int] | None:
    """Extract validated nonnegative token counts from an OpenAI-compatible Groq response."""
    try:
        if not isinstance(data, dict):
            return None
        return validate_token_usage(data.get("usage"))
    except Exception:
        return None


def sanitize_recorded_args_meta(args_meta: Any) -> dict[str, Any] | None:
    """
    Strictly validate and copy tool metadata at the recording boundary.
    Rejects the entire metadata object if any key is unknown or any value is invalid.
    """
    if args_meta is None:
        return None
    if not isinstance(args_meta, dict):
        return {"validation": "invalid_meta"}

    cleaned: dict[str, Any] = {}
    for key, value in args_meta.items():
        if not isinstance(key, str):
            return {"validation": "invalid_meta"}
        expected_type = _ALLOWED_TOOL_META_TYPES.get(key)
        if expected_type is None:
            return {"validation": "invalid_meta"}
        if expected_type is bool:
            if not isinstance(value, bool):
                return {"validation": "invalid_meta"}
            cleaned[key] = value
        elif expected_type is int:
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                return {"validation": "invalid_meta"}
            cleaned[key] = value
        elif expected_type is str:
            if not isinstance(value, str) or value not in _ALLOWED_VALIDATION_MARKERS:
                return {"validation": "invalid_meta"}
            cleaned[key] = value
        else:
            return {"validation": "invalid_meta"}

    return cleaned


def sanitize_tool_args_metadata(
    tool_name: str,
    validated_args: BaseModel | None = None,
    raw_args: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Build strictly non-PII, non-secret structural metadata for tool arguments.
    Never includes raw queries, raw argument keys, product/cart/order IDs, customer tokens, or notes.
    """
    if tool_name not in ALL_REGISTERED_TOOLS:
        return {"tool_known": False}

    if validated_args is None:
        return {"validation": "unvalidated" if isinstance(raw_args, dict) else "malformed"}

    if isinstance(validated_args, SearchProductsArgs):
        return {
            "query_len": len(validated_args.query),
            "query_words": len(validated_args.query.split()),
            "has_category": validated_args.category is not None,
            "has_min_price": validated_args.min_price is not None,
            "has_max_price": validated_args.max_price is not None,
            "has_color": validated_args.color is not None,
            "has_size": validated_args.size is not None,
            "in_stock_only": validated_args.in_stock_only,
            "limit": validated_args.limit,
        }

    if isinstance(validated_args, GetFashionRecommendationsArgs):
        return {
            "query_len": len(validated_args.query),
            "has_occasion": validated_args.occasion is not None,
            "has_season": validated_args.season is not None,
            "has_color": validated_args.color is not None,
            "limit": validated_args.limit,
        }

    if isinstance(validated_args, (GetProductDetailsArgs, AddToWishlistArgs, RemoveFromWishlistArgs)):
        return {"has_product_id": bool(validated_args.product_id)}

    if isinstance(validated_args, AddToCartArgs):
        return {
            "quantity": validated_args.quantity,
            "has_size": validated_args.selected_size is not None,
            "has_color": validated_args.selected_color is not None,
        }

    if isinstance(validated_args, UpdateCartArgs):
        return {
            "quantity": validated_args.quantity,
            "has_cart_id": bool(validated_args.cart_id),
        }

    if isinstance(validated_args, RemoveFromCartArgs):
        return {"has_cart_id": bool(validated_args.cart_id)}

    if isinstance(validated_args, GetOrderHistoryArgs):
        return {
            "page": validated_args.page,
            "limit": validated_args.limit,
            "has_status": validated_args.status is not None,
        }

    if isinstance(validated_args, (GetOrderDetailsArgs, GetOrderStatusArgs, TrackOrderArgs)):
        ref = validated_args.order_id_or_number
        return {
            "is_drip_number": bool(ref and ref.strip().upper().startswith("DRIP-")),
        }

    if isinstance(validated_args, RequestCheckoutHandoffArgs):
        return {"has_note": validated_args.note is not None}

    return {"tool_known": True}


@dataclass
class TurnMetrics:
    """Request-scoped monotonic latency and call telemetry for /api/v2/agent/chat."""

    request_id: str = field(default_factory=lambda: request_id_ctx.get("-"))
    started_at: float = field(default_factory=time.perf_counter)
    authenticated: bool = False
    outcome: str = "in_progress"
    error_type: str | None = None

    total_ms: float | None = None
    conversation_action: str = "none"
    conversation_resolution_ms: float = 0.0
    history_count: int = 0

    orchestration_iterations: int = 0
    current_iteration: int = 0

    groq_calls: list[dict[str, Any]] = field(default_factory=list)
    tool_executions: list[dict[str, Any]] = field(default_factory=list)
    dripzoid_calls: list[dict[str, Any]] = field(default_factory=list)
    refinements: list[dict[str, Any]] = field(default_factory=list)
    context_optimization: dict[str, Any] | None = None

    persistence_ms: float = 0.0
    persisted_messages: int = 0
    persistence_outcome: str = "not_attempted"

    def record_groq_call(
        self,
        *,
        duration_ms: float,
        http_status: int | None,
        outcome: str,
        error_type: str | None = None,
        token_usage: dict[str, int] | None = None,
        tool_names: list[str] | None = None,
    ) -> None:
        try:
            validated_usage = validate_token_usage(token_usage) if token_usage is not None else None
            safe_status = _safe_http_status(http_status)
            safe_error = _sanitize_error_type(error_type)
            entry: dict[str, Any] = {
                "iteration": _safe_nonnegative_int(self.current_iteration, default=0),
                "duration_ms": _safe_duration_ms(duration_ms),
                "http_status": safe_status,
                "outcome": _sanitize_label(outcome, ALLOWED_GROQ_OUTCOMES, fallback="unknown"),
            }
            if safe_error:
                entry["error_type"] = safe_error
            if validated_usage:
                entry["token_usage"] = validated_usage
            if isinstance(tool_names, (list, tuple)) and tool_names:
                entry["tool_calls"] = [
                    sanitize_tool_name(name)
                    for name in list(tool_names)[:MAX_LOGGED_TOOL_CALLS]
                ]
            self.groq_calls.append(entry)
        except Exception:
            logger.debug("Ignored Groq telemetry recording error")

    def record_tool_execution(
        self,
        *,
        tool_name: str,
        status: str,
        duration_ms: float,
        args_meta: dict[str, Any] | None = None,
    ) -> None:
        try:
            sanitized_meta = sanitize_recorded_args_meta(args_meta)
            entry: dict[str, Any] = {
                "iteration": _safe_nonnegative_int(self.current_iteration, default=0),
                "tool_name": sanitize_tool_name(tool_name),
                "status": _sanitize_label(status, ALLOWED_TOOL_STATUSES, fallback="unknown"),
                "duration_ms": _safe_duration_ms(duration_ms),
            }
            if sanitized_meta:
                entry["args_meta"] = sanitized_meta
            self.tool_executions.append(entry)
        except Exception:
            logger.debug("Ignored tool telemetry recording error")

    def record_dripzoid_attempt(
        self,
        *,
        context: str,
        method: str,
        attempt: int,
        max_attempts: int,
        attempt_duration_ms: float,
        http_status: int | None,
        outcome: str,
        retry_delay_ms: float = 0.0,
        error_type: str | None = None,
    ) -> None:
        try:
            safe_delay = _safe_duration_ms(retry_delay_ms)
            safe_error = _sanitize_error_type(error_type)
            entry: dict[str, Any] = {
                "context": sanitize_dripzoid_context(context),
                "method": sanitize_http_method(method),
                "attempt": _safe_nonnegative_int(attempt, default=1),
                "max_attempts": _safe_nonnegative_int(max_attempts, default=1),
                "attempt_duration_ms": _safe_duration_ms(attempt_duration_ms),
                "http_status": _safe_http_status(http_status),
                "outcome": _sanitize_label(outcome, ALLOWED_DRIPZOID_OUTCOMES, fallback="unknown"),
            }
            if safe_delay > 0.0:
                entry["retry_delay_ms"] = safe_delay
            if safe_error:
                entry["error_type"] = safe_error
            self.dripzoid_calls.append(entry)
        except Exception:
            logger.debug("Ignored Dripzoid telemetry recording error")

    def record_refinement(
        self,
        *,
        tool_name: str,
        domain: str,
        success: bool,
        raw_bytes: int,
        refined_bytes: int,
        estimated_tokens: int,
        duration_ms: float,
        context_bytes: int = 0,
        included_count: int = 0,
        omitted_count: int = 0,
        truncated_count: int = 0,
    ) -> None:
        try:
            entry: dict[str, Any] = {
                "iteration": _safe_nonnegative_int(self.current_iteration, default=0),
                "tool_name": sanitize_tool_name(tool_name),
                "domain": _sanitize_label(domain, ALLOWED_REFINEMENT_DOMAINS, fallback="other"),
                "success": bool(success),
                "raw_bytes": _safe_nonnegative_int(raw_bytes, default=0),
                "refined_bytes": _safe_nonnegative_int(refined_bytes, default=0),
                "context_bytes": _safe_nonnegative_int(context_bytes, default=0),
                "estimated_tokens": _safe_nonnegative_int(estimated_tokens, default=0),
                "duration_ms": _safe_duration_ms(duration_ms),
                "included_count": _safe_nonnegative_int(included_count, default=0),
                "omitted_count": _safe_nonnegative_int(omitted_count, default=0),
                "truncated_count": _safe_nonnegative_int(truncated_count, default=0),
            }
            self.refinements.append(entry)
        except Exception:
            logger.debug("Ignored refinement telemetry recording error")

    def record_context_optimization(
        self,
        *,
        model_family: str,
        estimation_method: str,
        raw_history_messages: int,
        selected_history_messages: int,
        history_omitted_count: int,
        raw_history_bytes: int,
        selected_history_bytes: int,
        raw_history_estimated_tokens: int,
        selected_history_estimated_tokens: int,
        entity_context_estimated_tokens: int,
        entity_context_omitted_count: int,
        tool_schema_count: int,
        tool_schema_estimated_tokens: int,
        system_prompt_estimated_tokens: int,
        total_estimated_prompt_tokens: int,
        budget_overflow: bool,
        optimization_ms: float,
    ) -> None:
        try:
            self.context_optimization = {
                "model_family": str(model_family or "generic")[:32],
                "estimation_method": str(estimation_method or "heuristic")[:48],
                "is_estimate": True,
                "raw_history_messages": _safe_nonnegative_int(raw_history_messages, default=0),
                "selected_history_messages": _safe_nonnegative_int(selected_history_messages, default=0),
                "history_omitted_count": _safe_nonnegative_int(history_omitted_count, default=0),
                "raw_history_bytes": _safe_nonnegative_int(raw_history_bytes, default=0),
                "selected_history_bytes": _safe_nonnegative_int(selected_history_bytes, default=0),
                "raw_history_estimated_tokens": _safe_nonnegative_int(raw_history_estimated_tokens, default=0),
                "selected_history_estimated_tokens": _safe_nonnegative_int(selected_history_estimated_tokens, default=0),
                "entity_context_estimated_tokens": _safe_nonnegative_int(entity_context_estimated_tokens, default=0),
                "entity_context_omitted_count": _safe_nonnegative_int(entity_context_omitted_count, default=0),
                "tool_schema_count": _safe_nonnegative_int(tool_schema_count, default=0),
                "tool_schema_estimated_tokens": _safe_nonnegative_int(tool_schema_estimated_tokens, default=0),
                "system_prompt_estimated_tokens": _safe_nonnegative_int(system_prompt_estimated_tokens, default=0),
                "total_estimated_prompt_tokens": _safe_nonnegative_int(total_estimated_prompt_tokens, default=0),
                "budget_overflow": bool(budget_overflow),
                "optimization_ms": _safe_duration_ms(optimization_ms),
            }
        except Exception:
            logger.debug("Ignored context optimization telemetry error")

    def finalize(self, *, outcome: str | None = None, error_type: str | None = None) -> None:
        if outcome is not None:
            self.outcome = _sanitize_label(outcome, ALLOWED_TURN_OUTCOMES, fallback="unknown")
        if error_type is not None:
            self.error_type = _sanitize_error_type(error_type)
        if self.total_ms is None:
            self.total_ms = _round_ms(self.started_at)

    def to_log_dict(self) -> dict[str, Any]:
        groq_total_ms = round(sum(_safe_duration_ms(c.get("duration_ms")) for c in self.groq_calls), 3)
        tool_total_ms = round(sum(_safe_duration_ms(t.get("duration_ms")) for t in self.tool_executions), 3)
        dripzoid_total_ms = round(
            sum(_safe_duration_ms(d.get("attempt_duration_ms")) for d in self.dripzoid_calls),
            3,
        )
        dripzoid_retry_delay_ms = round(
            sum(_safe_duration_ms(d.get("retry_delay_ms", 0.0)) for d in self.dripzoid_calls),
            3,
        )
        dripzoid_retry_count = sum(
            1 for d in self.dripzoid_calls if _safe_nonnegative_int(d.get("attempt"), default=1) > 1
        )
        persistence_outcome = _sanitize_label(
            self.persistence_outcome,
            ALLOWED_PERSISTENCE_OUTCOMES,
            fallback="failure",
        )
        safe_outcome = _sanitize_label(self.outcome, ALLOWED_TURN_OUTCOMES, fallback="unknown")
        safe_conv_action = _sanitize_label(
            self.conversation_action,
            ALLOWED_CONVERSATION_ACTIONS,
            fallback="other",
        )
        safe_error = _sanitize_error_type(self.error_type)

        payload: dict[str, Any] = {
            "request_id": self.request_id,
            "authenticated": bool(self.authenticated),
            "outcome": safe_outcome,
            "total_ms": _safe_duration_ms(self.total_ms) if self.total_ms is not None else _round_ms(self.started_at),
            "conversation_action": safe_conv_action,
            "conversation_resolution_ms": _safe_duration_ms(self.conversation_resolution_ms),
            "history_count": _safe_nonnegative_int(self.history_count, default=0),
            "orchestration_iterations": _safe_nonnegative_int(self.orchestration_iterations, default=0),
            "groq_call_count": len(self.groq_calls),
            "groq_total_ms": groq_total_ms,
            "groq_calls": self.groq_calls,
            "tool_execution_count": len(self.tool_executions),
            "tool_total_ms": tool_total_ms,
            "tool_executions": self.tool_executions,
            "dripzoid_attempt_count": len(self.dripzoid_calls),
            "dripzoid_retry_count": dripzoid_retry_count,
            "dripzoid_retry_delay_ms": dripzoid_retry_delay_ms,
            "dripzoid_total_ms": dripzoid_total_ms,
            "dripzoid_calls": self.dripzoid_calls,
            "persistence_outcome": persistence_outcome,
            "persistence_ms": _safe_duration_ms(self.persistence_ms),
            "persisted_messages": _safe_nonnegative_int(self.persisted_messages, default=0),
        }
        if safe_error:
            payload["error_type"] = safe_error
        if self.refinements:
            payload["refinements"] = self.refinements
            payload["refinement_raw_bytes"] = sum(_safe_nonnegative_int(r.get("raw_bytes"), default=0) for r in self.refinements)
            payload["refinement_refined_bytes"] = sum(_safe_nonnegative_int(r.get("refined_bytes"), default=0) for r in self.refinements)
            payload["refinement_context_bytes"] = sum(_safe_nonnegative_int(r.get("context_bytes"), default=0) for r in self.refinements)
            payload["refinement_estimated_tokens"] = sum(_safe_nonnegative_int(r.get("estimated_tokens"), default=0) for r in self.refinements)
            payload["refinement_ms"] = round(sum(_safe_duration_ms(r.get("duration_ms")) for r in self.refinements), 3)
        if self.context_optimization is not None:
            ctx_opt = dict(self.context_optimization)
            ctx_opt["refined_tool_result_estimated_tokens"] = sum(
                _safe_nonnegative_int(r.get("estimated_tokens"), default=0) for r in self.refinements
            )
            prompt_tokens_actual = sum(
                _safe_nonnegative_int((c.get("token_usage") or {}).get("prompt_tokens"), default=0)
                for c in self.groq_calls
                if isinstance(c.get("token_usage"), dict)
            )
            completion_tokens_actual = sum(
                _safe_nonnegative_int((c.get("token_usage") or {}).get("completion_tokens"), default=0)
                for c in self.groq_calls
                if isinstance(c.get("token_usage"), dict)
            )
            if prompt_tokens_actual > 0 or completion_tokens_actual > 0:
                ctx_opt["actual_groq_prompt_tokens"] = prompt_tokens_actual
                ctx_opt["actual_groq_completion_tokens"] = completion_tokens_actual
            payload["context_optimization"] = ctx_opt
        return payload


class RequestMetricsScope:
    """Async/sync context manager scoping one TurnMetrics instance to the current task context."""

    def __init__(self) -> None:
        self._token: contextvars.Token[TurnMetrics | None] | None = None
        self.metrics: TurnMetrics | None = None
        self.owns_scope: bool = False

    def __enter__(self) -> TurnMetrics:
        existing = current_metrics_ctx.get()
        if existing is not None:
            self.metrics = existing
            self.owns_scope = False
            return existing

        metrics = TurnMetrics()
        self._token = current_metrics_ctx.set(metrics)
        self.metrics = metrics
        self.owns_scope = True
        return metrics

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if not self.owns_scope or self.metrics is None:
            return

        try:
            if exc_type is not None:
                self.metrics.finalize(outcome="exception", error_type=exc_type.__name__)
            else:
                final_outcome = "success" if self.metrics.outcome == "in_progress" else self.metrics.outcome
                self.metrics.finalize(outcome=final_outcome)

            logger.info(
                "V2 agent chat metrics: %s",
                json.dumps(self.metrics.to_log_dict(), ensure_ascii=False),
            )
        except Exception:
            logger.debug("Ignored V2 metrics emission error")
        finally:
            if self._token is not None:
                current_metrics_ctx.reset(self._token)
                self._token = None


def record_confirmation_lifecycle_event(
    *,
    action: str,
    outcome: str,
    tool_name: str | None = None,
    reason_code: str | None = None,
    http_status: int | None = None,
    duration_ms: float = 0.0,
) -> None:
    """Emit structured, strictly non-PII telemetry for confirmation lifecycle events."""
    try:
        payload: dict[str, Any] = {
            "request_id": request_id_ctx.get("-"),
            "action": _sanitize_label(action, ALLOWED_CONFIRMATION_ACTIONS, fallback="unknown"),
            "outcome": _sanitize_label(outcome, ALLOWED_CONFIRMATION_OUTCOMES, fallback="error"),
            "tool_name": sanitize_tool_name(tool_name) if tool_name else "unknown_tool",
            "duration_ms": _safe_duration_ms(duration_ms),
        }
        safe_status = _safe_http_status(http_status)
        if safe_status is not None:
            payload["http_status"] = safe_status
        if reason_code is not None:
            payload["reason_code"] = _sanitize_label(
                reason_code,
                ALLOWED_CONFIRMATION_REASONS,
                fallback="confirmation_error",
            )
        logger.info("V2 confirmation metrics: %s", json.dumps(payload, ensure_ascii=False))
    except Exception:
        logger.debug("Ignored confirmation lifecycle telemetry error")
