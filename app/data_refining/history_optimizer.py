import copy
import json
import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from app.data_refining.base import RefinementError
from app.data_refining.normalizers import safe_json_dumps
from app.data_refining.policies import redact_sensitive_fields
from app.data_refining.projections import project_tool_result
from app.data_refining.token_budget import (
    ESTIMATION_METHOD,
    estimate_messages_tokens,
    resolve_model_profile,
)
from app.services.greeting_service import is_greeting

_WORD_RE = re.compile(r"[a-z0-9\-]+")
_ANAPHORA_WORDS = frozenset({
    "first",
    "second",
    "third",
    "last",
    "latest",
    "that",
    "this",
    "it",
    "them",
    "one",
    "ones",
    "same",
    "another",
    "more",
    "confirm",
    "cancel",
})
_STOPWORDS = frozenset({
    "the", "and", "for", "with", "you", "your", "are", "can", "have", "please",
    "me", "my", "to", "in", "on", "of", "is", "what", "how", "show", "get",
})


class HistorySelectionResult(BaseModel):
    """Deterministic history selection output with byte/token telemetry."""

    model_config = ConfigDict(frozen=True)

    selected_messages: list[dict[str, Any]] = Field(default_factory=list)
    raw_count: int
    selected_count: int
    omitted_count: int
    raw_bytes: int
    selected_bytes: int
    raw_estimated_tokens: int
    selected_estimated_tokens: int
    preserved_pairs: int = 0
    reason_summary: list[str] = Field(default_factory=list)
    estimation_method: str = ESTIMATION_METHOD
    is_estimate: Literal[True] = True


def _serialize_msg_bytes(messages: list[dict[str, Any]]) -> int:
    if not messages:
        return 0
    return len(json.dumps(messages, ensure_ascii=False, separators=(",", ":"), default=str).encode("utf-8"))


def _tokenize_terms(text: str) -> set[str]:
    return {
        tok
        for tok in _WORD_RE.findall((text or "").lower())
        if len(tok) >= 3 and tok not in _STOPWORDS
    }


def _refine_historical_tool_message(
    tool_msg: dict[str, Any],
    *,
    tool_name: str | None,
) -> dict[str, Any]:
    """Ensure historical tool results cannot re-introduce raw payloads or secrets."""
    cleaned_msg = copy.deepcopy(tool_msg)
    content = cleaned_msg.get("content")
    if not isinstance(content, str) or not content.strip():
        return cleaned_msg

    try:
        parsed = json.loads(content)
    except Exception:
        return cleaned_msg

    if not isinstance(parsed, dict):
        return cleaned_msg

    safe_dict, _ = redact_sensitive_fields(parsed)
    if tool_name:
        try:
            proj = project_tool_result(tool_name=tool_name, raw_data=safe_dict, audience="llm")
            cleaned_msg["content"] = safe_json_dumps(proj.data, field_name="history_tool_result")
            return cleaned_msg
        except RefinementError:
            pass

    cleaned_msg["content"] = safe_json_dumps(safe_dict, field_name="history_tool_result")
    return cleaned_msg


def _extract_exchange_groups(history_messages: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[str]]:
    """
    Parse flat history into atomic chronological units:
    - Pair user+assistant turns or assistant(tool_calls)+tool results so Groq tool ordering never breaks.
    - Drop orphaned role='tool' messages and unpaired assistant(tool_calls) messages.
    """
    reasons: list[str] = []
    # Step 1: Build atomic message units (respecting tool_calls -> tool pairs)
    atomic_tool_or_single: list[dict[str, Any]] = []
    idx = 0
    total = len(history_messages)
    while idx < total:
        msg = history_messages[idx]
        if not isinstance(msg, dict):
            idx += 1
            continue
        role = msg.get("role")
        if role == "tool":
            reasons.append("dropped_orphaned_tool")
            idx += 1
            continue

        if role == "assistant" and msg.get("tool_calls") is not None:
            raw_calls = msg.get("tool_calls")
            if not isinstance(raw_calls, list):
                reasons.append("dropped_malformed_tool_calls")
                content_str = str(msg.get("content") or "").strip() if msg.get("content") is not None else ""
                if content_str:
                    atomic_tool_or_single.append({
                        "kind": "assistant",
                        "tool_names": [],
                        "messages": [{"role": "assistant", "content": content_str}],
                        "text": content_str,
                    })
                idx += 1
                continue

            if not raw_calls:
                # Empty tool_calls list -> treat as plain assistant turn if text exists
                content_str = str(msg.get("content") or "").strip() if msg.get("content") is not None else ""
                if content_str:
                    atomic_tool_or_single.append({
                        "kind": "assistant",
                        "tool_names": [],
                        "messages": [{"role": "assistant", "content": content_str}],
                        "text": content_str,
                    })
                else:
                    reasons.append("dropped_empty_assistant")
                idx += 1
                continue

            call_id_to_name: dict[str, str] = {}
            valid_calls: list[dict[str, Any]] = []
            malformed_call = False
            for tc in raw_calls:
                if not isinstance(tc, dict) or not tc.get("id"):
                    malformed_call = True
                    continue
                fn_obj = tc.get("function")
                if fn_obj is not None and not isinstance(fn_obj, dict):
                    malformed_call = True
                    continue
                fn_name = str((fn_obj or {}).get("name") or "")
                call_id_to_name[str(tc["id"])] = fn_name
                valid_calls.append(tc)

            if malformed_call:
                reasons.append("dropped_malformed_tool_calls")

            paired_tools: list[dict[str, Any]] = []
            lookahead = idx + 1
            while lookahead < total and isinstance(history_messages[lookahead], dict) and history_messages[lookahead].get("role") == "tool":
                t_msg = history_messages[lookahead]
                t_id = str(t_msg.get("tool_call_id") or "")
                if call_id_to_name and t_id in call_id_to_name:
                    paired_tools.append(
                        _refine_historical_tool_message(
                            t_msg,
                            tool_name=call_id_to_name.get(t_id),
                        )
                    )
                else:
                    reasons.append("dropped_unmatched_tool")
                lookahead += 1

            matched_ids = {str(m.get("tool_call_id") or "") for m in paired_tools}
            if not call_id_to_name or not set(call_id_to_name.keys()).issubset(matched_ids):
                reasons.append("dropped_incomplete_tool_call_pair")
                idx = lookahead
                continue

            clean_assistant_msg = copy.deepcopy(msg)
            clean_assistant_msg["tool_calls"] = valid_calls
            if clean_assistant_msg.get("content") is None:
                clean_assistant_msg["content"] = ""
            atomic_tool_or_single.append({
                "kind": "tool_exchange",
                "tool_names": [n for n in call_id_to_name.values() if n],
                "messages": [clean_assistant_msg, *paired_tools],
                "text": " ".join(str(m.get("content") or "") for m in [clean_assistant_msg, *paired_tools]),
            })
            idx = lookahead
            continue

        if role not in ("user", "assistant"):
            reasons.append("dropped_unsupported_role")
            idx += 1
            continue

        raw_content = msg.get("content")
        if raw_content is None:
            content_str = ""
        elif isinstance(raw_content, str):
            content_str = raw_content
        else:
            content_str = str(raw_content)

        if not content_str.strip():
            reasons.append("dropped_empty_message")
            idx += 1
            continue

        clean_msg = copy.deepcopy(msg)
        clean_msg["role"] = role
        clean_msg["content"] = content_str
        clean_msg.pop("tool_calls", None)
        atomic_tool_or_single.append({
            "kind": role,
            "tool_names": [],
            "messages": [clean_msg],
            "text": content_str,
        })
        idx += 1

    # Step 2: Group contiguous (user + following assistant/tool_exchange replies) into coherent turn units
    turns: list[dict[str, Any]] = []
    u_idx = 0
    while u_idx < len(atomic_tool_or_single):
        item = atomic_tool_or_single[u_idx]
        if item["kind"] == "user":
            turn_msgs = list(item["messages"])
            turn_tools = list(item["tool_names"])
            u_text = item["text"]
            full_text_parts = [u_text]
            has_tool = False
            look = u_idx + 1
            while look < len(atomic_tool_or_single) and atomic_tool_or_single[look]["kind"] in ("assistant", "tool_exchange"):
                nxt = atomic_tool_or_single[look]
                turn_msgs.extend(nxt["messages"])
                turn_tools.extend(nxt["tool_names"])
                full_text_parts.append(nxt["text"])
                if nxt["kind"] == "tool_exchange":
                    has_tool = True
                look += 1
            turns.append({
                "user_text": u_text,
                "full_text": " ".join(full_text_parts),
                "messages": turn_msgs,
                "tool_names": turn_tools,
                "has_tool": has_tool,
                "is_greeting": is_greeting(u_text) and not has_tool,
                "has_confirmation": "confirm" in " ".join(full_text_parts).lower(),
            })
            u_idx = look
            continue

        turns.append({
            "user_text": "",
            "full_text": item["text"],
            "messages": list(item["messages"]),
            "tool_names": list(item["tool_names"]),
            "has_tool": item["kind"] == "tool_exchange",
            "is_greeting": is_greeting(item["text"]) and item["kind"] != "tool_exchange",
            "has_confirmation": "confirm" in item["text"].lower(),
        })
        u_idx += 1

    return turns, reasons


def optimize_conversation_history(
    history_messages: list[dict[str, Any]],
    *,
    current_prompt: str,
    max_messages: int | None = None,
    max_estimated_tokens: int = 1600,
    active_confirmation_summary: str | None = None,
    model: str | None = None,
) -> HistorySelectionResult:
    """
    Deterministically select relevant conversation turns while preserving:
    - Recent turns
    - Active confirmation exchanges
    - Product/order reference turns and assistant tool_call -> tool pairs
    And removing:
    - Redundant greetings when newer turns exist
    - Duplicate/superseded historical search/product-detail dumps
    - Orphaned tool messages or stale low-relevance chatter
    """
    if not isinstance(history_messages, list):
        raise RefinementError("history_messages must be a list", error_code="invalid_list", field="history_messages")

    raw_count = len(history_messages)
    raw_bytes = _serialize_msg_bytes(history_messages)
    raw_tokens = estimate_messages_tokens(history_messages, model=model)

    if not history_messages:
        return HistorySelectionResult(
            selected_messages=[],
            raw_count=0,
            selected_count=0,
            omitted_count=0,
            raw_bytes=0,
            selected_bytes=0,
            raw_estimated_tokens=0,
            selected_estimated_tokens=0,
            preserved_pairs=0,
            reason_summary=[],
        )

    turns, reasons = _extract_exchange_groups(history_messages)
    prompt_terms = _tokenize_terms(current_prompt)
    has_anaphora = bool(prompt_terms & _ANAPHORA_WORDS)
    conf_terms = _tokenize_terms(active_confirmation_summary or "")

    # Identify superseded search/detail turns (only latest search/details kept unless referenced by prompt)
    latest_search_idx = -1
    latest_order_idx = -1
    for i, turn in enumerate(turns):
        names = set(turn["tool_names"])
        text_low = turn["full_text"].lower()
        if "search_products" in names or "search" in text_low or "hoodie" in text_low or "shirt" in text_low:
            latest_search_idx = i
        if names & {"get_order_history", "get_order_details", "get_order_status", "track_order"} or "drip-" in text_low:
            latest_order_idx = i

    num_turns = len(turns)
    scored: list[tuple[int, float, int]] = []  # (turn_index, score, token_cost)
    dropped_reasons: set[str] = set(reasons)

    for idx, turn in enumerate(turns):
        # Drop old standalone greeting turns when there is any subsequent non-greeting context
        if turn["is_greeting"] and idx < num_turns - 1:
            dropped_reasons.add("omitted_redundant_greeting")
            continue

        # Drop redundant superseded search tool exchanges if a newer search turn exists
        if (
            "search_products" in turn["tool_names"]
            and idx < latest_search_idx
            and not (prompt_terms & _tokenize_terms(turn["user_text"]))
        ):
            dropped_reasons.add("omitted_superseded_search")
            continue

        turn_terms = _tokenize_terms(turn["full_text"])
        overlap = len(prompt_terms & turn_terms)
        conf_overlap = len(conf_terms & turn_terms) if conf_terms else 0

        # Deterministic priority scoring (always favor newest turns + confirmation + reference overlap)
        recency_weight = (idx + 1) * 2.0
        if idx >= max(0, num_turns - 2):
            recency_weight += 50.0  # Strong guarantee for immediate last 2 turns
        if turn["has_confirmation"] or conf_overlap > 0:
            recency_weight += 35.0
        if has_anaphora and idx in (latest_search_idx, latest_order_idx, num_turns - 1):
            recency_weight += 25.0
        if turn["has_tool"] and idx in (latest_search_idx, latest_order_idx):
            recency_weight += 15.0
        score = recency_weight + overlap * 4.0

        cost = estimate_messages_tokens(turn["messages"], model=model)
        scored.append((idx, score, cost))

    # Select highest-scoring turns that fit within token & message caps, preserving chronological order
    selected_indices: set[int] = set()
    used_tokens = 0
    used_messages = 0

    for idx, _score, cost in sorted(scored, key=lambda t: (-t[1], -t[0])):
        msg_len = len(turns[idx]["messages"])
        if max_messages is not None and used_messages + msg_len > max_messages:
            dropped_reasons.add("message_cap_reached")
            continue
        if used_tokens + cost > max_estimated_tokens and selected_indices:
            dropped_reasons.add("token_budget_pruned")
            continue
        # If even the single highest-priority recent turn slightly exceeds budget by itself, include it if small or skip if huge
        if used_tokens + cost > max_estimated_tokens and not selected_indices:
            if cost > max_estimated_tokens:
                dropped_reasons.add("single_turn_exceeds_history_budget")
                continue
        selected_indices.add(idx)
        used_tokens += cost
        used_messages += msg_len

    selected_messages: list[dict[str, Any]] = []
    preserved_pairs = 0
    for idx in sorted(selected_indices):
        msgs = turns[idx]["messages"]
        selected_messages.extend(msgs)
        preserved_pairs += sum(1 for m in msgs if m.get("role") == "assistant" and m.get("tool_calls"))

    resolve_model_profile(model)
    selected_bytes = _serialize_msg_bytes(selected_messages)
    selected_tokens = estimate_messages_tokens(selected_messages, model=model)

    return HistorySelectionResult(
        selected_messages=selected_messages,
        raw_count=raw_count,
        selected_count=len(selected_messages),
        omitted_count=max(0, raw_count - len(selected_messages)),
        raw_bytes=raw_bytes,
        selected_bytes=selected_bytes,
        raw_estimated_tokens=raw_tokens,
        selected_estimated_tokens=selected_tokens,
        preserved_pairs=preserved_pairs,
        reason_summary=sorted(dropped_reasons),
        estimation_method=ESTIMATION_METHOD,
        is_estimate=True,
    )
