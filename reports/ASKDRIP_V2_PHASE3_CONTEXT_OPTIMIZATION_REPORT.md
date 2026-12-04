# AskDrip V2.1 — Phase 3 Context Optimization & Token Efficiency Report

> **Important Measurement Notice:** Every baseline and post-optimization number below was measured deterministically using local Python scripts against **synthetic conversations, schemas, and payloads** using `model_aware_heuristic_v1` (`is_estimate=True`). Live Groq API requests were mocked in automated tests (`actual_groq_prompt_tokens` extraction verified via mocked `httpx` responses), so **real production Groq `prompt_tokens` savings remain to be validated in staging**.

---

## 1. Pre-Phase 3 Pipeline Measurement Findings
Measuring prompt components before implementing Phase 3 showed the largest static prompt cost on every V2 turn came from verbose Pydantic v2 tool schemas (`6,610` compact bytes / `7,116` default `json.dumps` bytes across 15 tools) alongside `_AGENT_SYSTEM_PROMPT` (`3,138` bytes), followed in multi-turn conversations by unpruned greetings, superseded search dumps, and unfiltered entity context blocks.

---

## 2. Phase 3 Optimizations Implemented

1. **Model-Aware Local Token Estimation** ([token_budget.py](file:///C:/MyProjects/AskDrip-Backend-V2-phase1-release/app/data_refining/token_budget.py)):
   - Checked `.venv`: neither `tiktoken` nor `transformers` is installed, so deterministic local `ModelTokenProfile` heuristics (`openai_oss`, `llama`, `qwen`, `generic`) estimate text, message arrays, and tool schemas without network calls or new dependencies (`is_estimate=True`).
2. **Dynamic Request-Level Token Budgeting** ([token_budget.py](file:///C:/MyProjects/AskDrip-Backend-V2-phase1-release/app/data_refining/token_budget.py), [config.py](file:///C:/MyProjects/AskDrip-Backend-V2-phase1-release/app/core/config.py)):
   - Added configurable `MAX_CONTEXT_TOKENS=8192`, `RESERVED_COMPLETION_TOKENS=512`, `MAX_HISTORY_TOKENS=1600`, `MAX_ENTITY_CONTEXT_TOKENS=600`, and `MAX_TOOL_RESULT_TOKENS=1400`.
   - `allocate_request_budget(...)` strictly protects mandatory system prompt, user prompt, security/HITL state, tool schemas, and critical entity IDs, omitting optional context/history cleanly and returning explicit overflow (`mandatory_overflow=True` -> safe error response) rather than truncating JSON or silently exceeding budget.
3. **Deterministic Conversation History Optimization** ([history_optimizer.py](file:///C:/MyProjects/AskDrip-Backend-V2-phase1-release/app/data_refining/history_optimizer.py)):
   - Groups assistant `tool_calls` with their matching `role="tool"` results atomically, drops orphaned tool messages, re-refines any raw historical tool JSON, omits stale standalone greetings and superseded earlier `search_products` dumps, and scores remaining turns by recency, confirmation continuity, and keyword overlap.
4. **Intent-Based Entity Context Prioritization** ([context_builder.py](file:///C:/MyProjects/AskDrip-Backend-V2-phase1-release/app/data_refining/context_builder.py), [memory.py](file:///C:/MyProjects/AskDrip-Backend-V2-phase1-release/app/agent/memory.py)):
   - `classify_request_intent` & `select_relevant_context` prioritize domain-relevant critical entity lines (`product`, `order`, `cart`, `wishlist`, `general_fashion`) and deprioritize unrelated historical domains under tight budgets.
5. **Safe Tool Schema Optimization** ([tools.py](file:///C:/MyProjects/AskDrip-Backend-V2-phase1-release/app/agent/tools.py)):
   - Stripped redundant per-property `"title"`, optional `"default": null`, collapsed verbose Pydantic `"anyOf": [{"type": ...}, {"type": "null"}]` into compact `"type": [..., "null"]`, and tightened `TOOL_DESCRIPTIONS` while preserving all 15 tool names, parameter names, types, constraints, and `required` lists.

---

## 3. Before / After Synthetic Measurements

| Component (Synthetic Benchmark) | Before Optimization | After Optimization | Reduction | Overhead / Notes |
|---|---|---|---|---|
| **Tool Schemas (15 registered tools)** | `6,610` compact bytes (`7,116` default bytes) | `4,663` compact bytes (`5,049` default bytes) | **-29.5% bytes** | `1,639` model-aware schema est. tokens (`openai/gpt-oss-120b`); all 15 schemas intact |
| **Conversation History (10 msgs synthetic)** | `10` msgs, `1,820` bytes, `458` est. tokens | `4` msgs, `616` bytes, `150` est. tokens | **-66.2% bytes / -67.2% est. tokens** | `0.91 ms`; dropped redundant greeting + superseded search while preserving tool-call pairing |
| **Entity Context (`order` tight budget=60)** | `192` unfiltered est. tokens | `38` est. tokens (`retained=1`, `omitted=3`) | **-80.2% est. tokens** | Retained critical `DRIP-20261202-001` / `ord-1`; omitted unrelated products/cart/wishlist |

*(End-to-end mocked `orchestrator.py` test `test_e` measured `optimization_ms` ~`3 ms`, omitted 2 of 4 history messages, preserved complete frontend `images` + `semanticScore`, and verified extraction of mocked `actual_groq_prompt_tokens` = `3750` and `actual_groq_completion_tokens` = `40` separately from `is_estimate=True` heuristic metrics.)*

---

## 4. Security, Frontend & Remaining Limitations
- All 3 data paths from Phase 2.1 remain strictly separated (complete frontend presentation, refined Groq context, compact refined conversation memory).
- Context intent selection is never used for authorization; authentication, customer ownership, conversation binding, TTL, tamper detection, replay protection, and live price/stock revalidation stay server-side.
- Remaining limitations: character-ratio heuristic token counts remain estimates (`is_estimate=True`); live staging Groq `prompt_tokens` comparison has not yet been executed.
