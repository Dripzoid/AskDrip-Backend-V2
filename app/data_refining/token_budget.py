import copy
import importlib.util
import math
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from app.data_refining.base import RefinementError
from app.data_refining.normalizers import safe_json_dumps

ESTIMATION_METHOD: str = "model_aware_heuristic_v1"
_TIKTOKEN_AVAILABLE: bool = importlib.util.find_spec("tiktoken") is not None


class ModelTokenProfile(BaseModel):
    """Deterministic local token-estimation profile per model family."""

    model_config = ConfigDict(frozen=True)

    family: str
    chars_per_token: float
    json_chars_per_token: float
    message_overhead_tokens: int
    schema_overhead_tokens: int
    strategy: str = "model_aware_heuristic"
    is_estimate: Literal[True] = True
    tiktoken_used: bool = False


_MODEL_PROFILES: dict[str, ModelTokenProfile] = {
    "openai_oss": ModelTokenProfile(
        family="openai_oss",
        chars_per_token=3.6,
        json_chars_per_token=3.2,
        message_overhead_tokens=4,
        schema_overhead_tokens=8,
    ),
    "llama": ModelTokenProfile(
        family="llama",
        chars_per_token=3.4,
        json_chars_per_token=3.0,
        message_overhead_tokens=5,
        schema_overhead_tokens=10,
    ),
    "qwen": ModelTokenProfile(
        family="qwen",
        chars_per_token=3.5,
        json_chars_per_token=3.1,
        message_overhead_tokens=4,
        schema_overhead_tokens=9,
    ),
    "generic": ModelTokenProfile(
        family="generic",
        chars_per_token=3.5,
        json_chars_per_token=3.1,
        message_overhead_tokens=4,
        schema_overhead_tokens=8,
    ),
}


def resolve_model_profile(model: str | None = None) -> ModelTokenProfile:
    """Resolve deterministic estimation profile from model name without network calls."""
    cleaned = (model or "").strip().lower()
    if any(tok in cleaned for tok in ("gpt-oss", "gpt-4", "o1", "o3", "openai/")):
        return _MODEL_PROFILES["openai_oss"]
    if "llama" in cleaned or "mixtral" in cleaned or "gemma" in cleaned:
        return _MODEL_PROFILES["llama"]
    if "qwen" in cleaned:
        return _MODEL_PROFILES["qwen"]
    return _MODEL_PROFILES["generic"]


def get_estimator_metadata(model: str | None = None) -> dict[str, Any]:
    profile = resolve_model_profile(model)
    return {
        "model": model or "default",
        "family": profile.family,
        "strategy": profile.strategy,
        "estimation_method": ESTIMATION_METHOD,
        "is_estimate": True,
        "tiktoken_available": _TIKTOKEN_AVAILABLE,
        "tiktoken_used": profile.tiktoken_used,
    }


def estimate_tokens(
    payload: str | dict[str, Any] | list[Any],
    *,
    model: str | None = None,
) -> int:
    """
    Deterministic, model-aware conservative token estimator.
    NOTE: Produces heuristic *estimated* token counts (`is_estimate=True`), NOT exact provider usage.
    """
    profile = resolve_model_profile(model)
    is_structured = isinstance(payload, (dict, list))

    if isinstance(payload, str):
        text = payload
    elif isinstance(payload, (dict, list)):
        text = safe_json_dumps(payload, field_name="token_estimate_payload")
    else:
        raise RefinementError(
            f"Unsupported payload type '{type(payload).__name__}' for token estimation.",
            error_code="invalid_token_payload",
        )

    if not text:
        return 0
    divisor = profile.json_chars_per_token if is_structured else profile.chars_per_token
    return math.ceil(len(text) / divisor) + profile.message_overhead_tokens


def estimate_messages_tokens(
    messages: list[dict[str, Any]],
    *,
    model: str | None = None,
) -> int:
    """Estimate prompt tokens for a list of OpenAI/Groq chat messages deterministically."""
    if not isinstance(messages, list):
        raise RefinementError("messages must be a list", error_code="invalid_list", field="messages")
    profile = resolve_model_profile(model)
    total = 0
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        content = msg.get("content") or ""
        total += estimate_tokens(str(content), model=model)
        if msg.get("tool_calls"):
            total += estimate_tokens(msg["tool_calls"], model=model)
        total += profile.message_overhead_tokens
    return total


def estimate_schemas_tokens(
    schemas: list[dict[str, Any]],
    *,
    model: str | None = None,
) -> int:
    """Estimate prompt tokens consumed by OpenAI/Groq tool schema definitions."""
    if not isinstance(schemas, list):
        raise RefinementError("schemas must be a list", error_code="invalid_list", field="schemas")
    if not schemas:
        return 0
    profile = resolve_model_profile(model)
    total = 0
    for schema in schemas:
        total += estimate_tokens(schema, model=model) + profile.schema_overhead_tokens
    return total


class TokenBudgetItemDecision(BaseModel):
    model_config = ConfigDict(frozen=True)

    index: int
    record_id: str | None = None
    status: Literal["included", "truncated_optional", "omitted"]
    estimated_tokens: int
    critical: bool = False


class TokenBudgetResult(BaseModel):
    """Structured token-budget output explicitly marking counts as estimates."""

    model_config = ConfigDict(frozen=True)

    is_estimate: Literal[True] = True
    estimation_method: str = ESTIMATION_METHOD
    max_estimated_tokens: int
    estimated_total_tokens: int
    included_records: list[dict[str, Any]] = Field(default_factory=list)
    included_count: int
    omitted_count: int
    truncated_count: int
    omitted_record_ids: list[str] = Field(default_factory=list)
    decisions: list[TokenBudgetItemDecision] = Field(default_factory=list)
    budget_exceeded_by_critical_only: bool = False


class RequestBudgetAllocation(BaseModel):
    """Phase 3 request-level prompt allocation across system, prompt, schemas, history, and context."""

    model_config = ConfigDict(frozen=True)

    is_estimate: Literal[True] = True
    estimation_method: str = ESTIMATION_METHOD
    model_family: str
    max_context_tokens: int
    reserved_completion_tokens: int
    available_prompt_tokens: int
    system_prompt_estimated_tokens: int
    user_prompt_estimated_tokens: int
    security_note_estimated_tokens: int
    tool_schema_estimated_tokens: int
    history_estimated_tokens: int
    entity_context_estimated_tokens: int
    total_estimated_prompt_tokens: int
    selected_history: list[dict[str, Any]] = Field(default_factory=list)
    selected_entity_context: str = ""
    history_omitted_count: int = 0
    entity_omitted_count: int = 0
    budget_overflow: bool = False
    mandatory_overflow: bool = False
    overflow_reason: str | None = None


class TokenBudgetManager:
    """
    Conservative token budget enforcer for pre-LLM refined context records and request assembly.
    Never mutates input records and never truncates designated critical fields or mandatory text.
    """

    def __init__(self, *, max_estimated_tokens: int = 1200, model: str | None = None) -> None:
        if isinstance(max_estimated_tokens, bool) or not isinstance(max_estimated_tokens, int) or max_estimated_tokens < 1:
            raise RefinementError(
                "max_estimated_tokens must be a positive integer.",
                error_code="invalid_token_budget",
                field="max_estimated_tokens",
            )
        self.max_estimated_tokens = max_estimated_tokens
        self.model = model

    @staticmethod
    def _record_identifier(record: dict[str, Any], index: int) -> str:
        for key in ("confirmation_id", "cart_id", "order_id", "orderNumber", "product_id", "id"):
            val = record.get(key)
            if val is not None and str(val).strip():
                return str(val).strip()
        return f"record_{index}"

    @staticmethod
    def _strip_optional_fields(
        record: dict[str, Any],
        *,
        optional_fields: set[str],
        critical_fields: set[str],
    ) -> tuple[dict[str, Any], bool]:
        trimmed: dict[str, Any] = {}
        removed_any = False
        for key, value in record.items():
            if key in optional_fields and key not in critical_fields:
                removed_any = True
                continue
            trimmed[key] = copy.deepcopy(value)
        return trimmed, removed_any

    def apply_budget(
        self,
        records: list[dict[str, Any]],
        *,
        critical_fields: tuple[str, ...] = (),
        optional_fields: tuple[str, ...] = (),
        max_items: int | None = None,
        critical_record_ids: set[str] | None = None,
    ) -> TokenBudgetResult:
        if not isinstance(records, list):
            raise RefinementError(
                f"Expected list of records, got {type(records).__name__}.",
                error_code="invalid_list",
                field="records",
            )

        if max_items is not None and (isinstance(max_items, bool) or not isinstance(max_items, int) or max_items < 1):
            raise RefinementError(
                "max_items must be a positive integer.",
                error_code="invalid_max_items",
                field="max_items",
            )

        critical_set = set(critical_fields)
        optional_set = set(optional_fields) - critical_set
        crit_id_set = set(critical_record_ids or ())

        included_records: list[dict[str, Any]] = []
        omitted_record_ids: list[str] = []
        decisions: list[TokenBudgetItemDecision] = []
        used_tokens = 0
        omitted_count = 0
        truncated_count = 0
        exceeded_critical = False

        for idx, raw_rec in enumerate(records):
            if not isinstance(raw_rec, dict):
                raise RefinementError(
                    f"Record at index {idx} must be a dict.",
                    error_code="invalid_record",
                    field=f"records[{idx}]",
                )

            rec = copy.deepcopy(raw_rec)
            rec_id = self._record_identifier(rec, idx)
            is_critical_record = rec_id in crit_id_set

            if max_items is not None and len(included_records) >= max_items:
                omitted_count += 1
                omitted_record_ids.append(rec_id)
                decisions.append(
                    TokenBudgetItemDecision(
                        index=idx,
                        record_id=rec_id,
                        status="omitted",
                        estimated_tokens=estimate_tokens(rec, model=self.model),
                        critical=is_critical_record,
                    )
                )
                continue

            full_cost = estimate_tokens(rec, model=self.model)
            if used_tokens + full_cost <= self.max_estimated_tokens:
                included_records.append(rec)
                used_tokens += full_cost
                decisions.append(
                    TokenBudgetItemDecision(
                        index=idx,
                        record_id=rec_id,
                        status="included",
                        estimated_tokens=full_cost,
                        critical=is_critical_record,
                    )
                )
                continue

            trimmed_rec, removed_any = self._strip_optional_fields(
                rec,
                optional_fields=optional_set,
                critical_fields=critical_set,
            )
            trimmed_cost = estimate_tokens(trimmed_rec, model=self.model)
            if removed_any and used_tokens + trimmed_cost <= self.max_estimated_tokens:
                included_records.append(trimmed_rec)
                used_tokens += trimmed_cost
                truncated_count += 1
                decisions.append(
                    TokenBudgetItemDecision(
                        index=idx,
                        record_id=rec_id,
                        status="truncated_optional",
                        estimated_tokens=trimmed_cost,
                        critical=is_critical_record,
                    )
                )
                continue

            if is_critical_record:
                critical_only = (
                    {k: copy.deepcopy(v) for k, v in rec.items() if k in critical_set}
                    if critical_set
                    else rec
                )
                crit_cost = estimate_tokens(critical_only, model=self.model)
                included_records.append(critical_only)
                used_tokens += crit_cost
                exceeded_critical = used_tokens > self.max_estimated_tokens
                status_val = "truncated_optional" if len(critical_only) < len(rec) else "included"
                if status_val == "truncated_optional":
                    truncated_count += 1
                decisions.append(
                    TokenBudgetItemDecision(
                        index=idx,
                        record_id=rec_id,
                        status=status_val,
                        estimated_tokens=crit_cost,
                        critical=True,
                    )
                )
                continue

            omitted_count += 1
            omitted_record_ids.append(rec_id)
            decisions.append(
                TokenBudgetItemDecision(
                    index=idx,
                    record_id=rec_id,
                    status="omitted",
                    estimated_tokens=full_cost,
                    critical=False,
                )
            )

        return TokenBudgetResult(
            is_estimate=True,
            estimation_method=ESTIMATION_METHOD,
            max_estimated_tokens=self.max_estimated_tokens,
            estimated_total_tokens=used_tokens,
            included_records=included_records,
            included_count=len(included_records),
            omitted_count=omitted_count,
            truncated_count=truncated_count,
            omitted_record_ids=omitted_record_ids,
            decisions=decisions,
            budget_exceeded_by_critical_only=exceeded_critical,
        )

    def allocate_request_budget(
        self,
        *,
        system_prompt: str,
        current_user_prompt: str,
        tool_schemas: list[dict[str, Any]] | None = None,
        history_messages: list[dict[str, Any]] | None = None,
        entity_context_lines: list[str] | None = None,
        critical_entity_lines: list[str] | None = None,
        security_or_confirmation_note: str | None = None,
        reserved_completion_tokens: int = 512,
        max_history_tokens: int = 1600,
        max_entity_context_tokens: int = 600,
    ) -> RequestBudgetAllocation:
        """
        Allocate request prompt budget strictly in priority order:
        1. Mandatory system instructions
        2. Current user message
        3. Security / HITL note
        4. Necessary tool schemas
        5. Optional entity context / critical entity references
        6. Selected conversation history
        Never truncates mandatory sections or arbitrary JSON. Reports explicit overflow.
        """
        profile = resolve_model_profile(self.model)
        available_prompt = max(0, self.max_estimated_tokens - reserved_completion_tokens)

        sys_tokens = estimate_tokens(system_prompt, model=self.model)
        user_tokens = estimate_tokens(current_user_prompt, model=self.model)
        sec_tokens = estimate_tokens(security_or_confirmation_note, model=self.model) if security_or_confirmation_note else 0
        schema_tokens = estimate_schemas_tokens(tool_schemas or [], model=self.model)

        mandatory_total = sys_tokens + user_tokens + sec_tokens + schema_tokens
        if mandatory_total > available_prompt:
            crit_lines = [line for line in (critical_entity_lines or []) if line and line.strip()]
            crit_text = "\n".join(crit_lines)
            crit_tokens = estimate_tokens(crit_text, model=self.model) if crit_text else 0
            return RequestBudgetAllocation(
                is_estimate=True,
                estimation_method=ESTIMATION_METHOD,
                model_family=profile.family,
                max_context_tokens=self.max_estimated_tokens,
                reserved_completion_tokens=reserved_completion_tokens,
                available_prompt_tokens=available_prompt,
                system_prompt_estimated_tokens=sys_tokens,
                user_prompt_estimated_tokens=user_tokens,
                security_note_estimated_tokens=sec_tokens,
                tool_schema_estimated_tokens=schema_tokens,
                history_estimated_tokens=0,
                entity_context_estimated_tokens=crit_tokens,
                total_estimated_prompt_tokens=mandatory_total + crit_tokens,
                selected_history=[],
                selected_entity_context=crit_text,
                history_omitted_count=len(history_messages or []),
                entity_omitted_count=len(entity_context_lines or []),
                budget_overflow=True,
                mandatory_overflow=True,
                overflow_reason="mandatory_prompt_exceeds_budget",
            )

        remaining = available_prompt - mandatory_total

        # Priority 5: Entity context (critical entity lines always retained ahead of optional lines)
        all_crit_lines = [line for line in (critical_entity_lines or []) if line and line.strip()]
        opt_lines = [line for line in (entity_context_lines or []) if line and line.strip() and line not in all_crit_lines]

        chosen_entity_lines: list[str] = []
        entity_tokens = 0
        entity_omitted = 0
        entity_budget = min(remaining, max_entity_context_tokens)

        for line in all_crit_lines:
            cost = estimate_tokens(line, model=self.model)
            chosen_entity_lines.append(line)
            entity_tokens += cost

        crit_overflow = entity_tokens > entity_budget
        for line in opt_lines:
            cost = estimate_tokens(line, model=self.model)
            if not crit_overflow and entity_tokens + cost <= entity_budget:
                chosen_entity_lines.append(line)
                entity_tokens += cost
            else:
                entity_omitted += 1

        remaining_after_entity = max(0, remaining - entity_tokens)

        # Priority 6: Recent/relevant history messages keeping newest-first priority while restoring chronological order
        history_budget = min(remaining_after_entity, max_history_tokens)
        raw_history = list(history_messages or [])
        chosen_rev: list[dict[str, Any]] = []
        history_tokens = 0
        history_omitted = 0

        # Group history into atomic units (so assistant tool_calls and matching tool messages stay together)
        units = _group_atomic_history_units(raw_history)
        for unit in reversed(units):
            unit_cost = estimate_messages_tokens(unit, model=self.model)
            if history_tokens + unit_cost <= history_budget:
                chosen_rev.append(unit)
                history_tokens += unit_cost
            else:
                history_omitted += len(unit)

        selected_history: list[dict[str, Any]] = []
        for unit in reversed(chosen_rev):
            selected_history.extend(copy.deepcopy(m) for m in unit)

        selected_entity_context = "\n".join(chosen_entity_lines)
        total_prompt_tokens = mandatory_total + entity_tokens + history_tokens
        budget_overflow = total_prompt_tokens > available_prompt

        return RequestBudgetAllocation(
            is_estimate=True,
            estimation_method=ESTIMATION_METHOD,
            model_family=profile.family,
            max_context_tokens=self.max_estimated_tokens,
            reserved_completion_tokens=reserved_completion_tokens,
            available_prompt_tokens=available_prompt,
            system_prompt_estimated_tokens=sys_tokens,
            user_prompt_estimated_tokens=user_tokens,
            security_note_estimated_tokens=sec_tokens,
            tool_schema_estimated_tokens=schema_tokens,
            history_estimated_tokens=history_tokens,
            entity_context_estimated_tokens=entity_tokens,
            total_estimated_prompt_tokens=total_prompt_tokens,
            selected_history=selected_history,
            selected_entity_context=selected_entity_context,
            history_omitted_count=history_omitted,
            entity_omitted_count=entity_omitted,
            budget_overflow=budget_overflow,
            mandatory_overflow=crit_overflow,
            overflow_reason="critical_entity_exceeds_budget" if crit_overflow else None,
        )


def _group_atomic_history_units(messages: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Group assistant tool_calls with matching following role='tool' messages; drop orphaned tools."""
    units: list[list[dict[str, Any]]] = []
    idx = 0
    total = len(messages)
    while idx < total:
        msg = messages[idx]
        role = msg.get("role")
        if role == "tool":
            # Orphaned tool message without a preceding assistant tool_calls -> omit cleanly
            idx += 1
            continue
        if role == "assistant" and msg.get("tool_calls"):
            call_ids = {
                str(tc.get("id"))
                for tc in (msg.get("tool_calls") or [])
                if isinstance(tc, dict) and tc.get("id")
            }
            group = [msg]
            lookahead = idx + 1
            while lookahead < total and messages[lookahead].get("role") == "tool":
                t_msg = messages[lookahead]
                t_id = str(t_msg.get("tool_call_id") or "")
                if not call_ids or t_id in call_ids:
                    group.append(t_msg)
                lookahead += 1
            # Only keep if every referenced call_id has its tool result paired cleanly (or if tool_calls has no IDs)
            matched_ids = {str(m.get("tool_call_id") or "") for m in group[1:]}
            if not call_ids or call_ids.issubset(matched_ids):
                units.append(group)
            idx = lookahead
            continue
        units.append([msg])
        idx += 1
    return units
