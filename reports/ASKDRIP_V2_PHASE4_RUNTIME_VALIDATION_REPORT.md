# AskDrip V2.1 — Phase 4 End-to-End Runtime Validation, QA & Performance Report

**Date:** 2026-12-03
**Validated Worktree:** `C:\MyProjects\AskDrip-Backend-V2-phase1-release`
**Branch:** `release/phase1-observability`
**Staging Readiness Classification:** **`LOCAL VALIDATION COMPLETE`**

---

## 1. Executive Summary

Phase 4 validated the complete integrated AskDrip V2.1 runtime pipeline (DRL Phase 1 foundation, Phase 2 domain projections, Phase 2.1 three-path data isolation, and Phase 3 history/context/schema/token-budget optimization) inside `C:\MyProjects\AskDrip-Backend-V2-phase1-release`.

All 167 automated repository tests (`107` V2/DRL tests + `60` V1/syntax/service/e2e tests), Python bytecode compilation, and `git diff --check` pass after all Phase 4 fixes. Two genuine malformed-payload edge-case defects in `history_optimizer.py` and `orchestrator.py` were identified during the Phase 4 audit and fixed with minimal patches and regression tests.

---

## 2. Live Local Runtime vs Mocked Validation Scope

| Verification Surface | Status | Scope & Observations |
| :--- | :--- | :--- |
| Read-only local HTTP probe (`http://127.0.0.1:8000`) | **Verified (`200 OK`)** | `GET /` (`AskDrip SDK Running`, `2.0.0`), `GET /api/v1/health` (`healthy`, `product_vectors.count=118`, `knowledge_bases.count=1102`), `GET /api/v2/agent/status` (`groq_configured=true`, `groq_model="openai/gpt-oss-120b"`, 15 registered tools). |
| Live external Groq completions & customer JWT flows | **Unverified locally** | Not executed directly by the automated agent against live external APIs or real customer accounts to avoid touching secrets/`.env`, customer commerce state, or unbudgeted Groq quota. Step-by-step non-mutating Postman checks (`Test A`–`Test G`) are documented in [ASKDRIP_V2_PHASE4_POSTMAN_VALIDATION_PLAN.md](file:///C:/MyProjects/AskDrip-Backend-V2-phase1-release/reports/ASKDRIP_V2_PHASE4_POSTMAN_VALIDATION_PLAN.md). |
| Integrated ASGI + Orchestrator + DRL mocked E2E | **Verified (`167/167`)** | Full ASGI `httpx.ASGITransport` and unit integration tests exercising guest search, blocked auth tools, multi-turn continuity, order retrieval/tracking, HITL confirm/cancel/replay/403, token telemetry separation, cancellation cleanup, and error recovery. |

---

## 3. Defects Discovered & Fixed in Phase 4

1. **Malformed Historical `tool_calls` & Roles in History Optimizer (`app/data_refining/history_optimizer.py`)**
   - **Defect:** `_extract_exchange_groups` assumed `msg.get("tool_calls")` was always a `list` of dicts with dict `function` objects, and passed unvalidated non-`tool_calls` dicts (such as unsupported roles or `content=None`) directly into `selected_messages`.
   - **Fix:** Validated `isinstance(raw_calls, list)`, each `tc` and `tc.get("function")` as dicts, sanitized string `content`, and dropped unsupported roles or empty/corrupt entries cleanly with explicit reason codes (`dropped_malformed_tool_calls`, `dropped_unsupported_role`, `dropped_empty_message`).
2. **Malformed Runtime `tool_calls` from LLM Provider (`app/agent/orchestrator.py`)**
   - **Defect:** `call.get("function") or {}` + `fn.get("name")` executed before entering the per-tool `try:` block; a non-list `tool_calls`, non-dict `call`, or non-dict `function` could raise `AttributeError` and escape as an unhandled HTTP 500 error.
   - **Fix:** Guarded `isinstance(raw_tool_calls, list)` and moved `call`/`function`/`tool_name` shape validation inside the `try:` block so malformed provider tool calls emit a structured `"error"` tool result and telemetry without crashing the turn.

---

## 4. Token Efficiency & Latency Benchmark Measurements

Measured inside `C:\MyProjects\AskDrip-Backend-V2-phase1-release` with deterministic synthetic payloads (note: actual live Groq latency and tokenizer counts depend on external network/Groq API responses).

### 4.1 Token & Payload Byte Reduction

- **Tool Schemas (OpenAI function calling):** `15` registered tools serialized to **`4,663` bytes** (`1,509` estimated tokens via `model_aware_heuristic_v1`, `is_estimate=True`).
- **System Prompt Base:** **`901` estimated tokens**.
- **Domain Projections (30 runs each):**

| Scenario | Raw Bytes | Refined Bytes | Byte Reduction | Compact Context Bytes | Refined Est. Tokens | Avg Latency | P95 Latency |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Product Search (6 items) | 5,929 | 2,725 | **-54.0%** | 1,009 | 783 | 1.401 ms | 2.043 ms |
| Product Details (1 item) | 1,011 | 682 | **-32.5%** | 169 | 199 | 0.223 ms | 0.248 ms |
| Order History (4 orders) | 10,919 | 1,544 | **-85.9%** | 712 | 446 | 1.573 ms | 1.967 ms |
| Shipment Tracking | 3,577 | 887 | **-75.2%** | 164 | 258 | 0.362 ms | 0.469 ms |
| Cart Inspection (3 items) | 1,201 | 611 | **-49.1%** | 454 | 179 | 0.468 ms | 0.755 ms |

- **Long Multi-Turn History Optimization (20 messages with greetings + superseded product search dump, 30 runs):**
  - `20` raw messages -> `12` selected messages (`omitted_count=8`)
  - `6,056` raw bytes -> `985` selected bytes (**`-83.7%`**)
  - `1,612` raw estimated tokens -> `270` selected estimated tokens
  - Latency: **`1.434 ms` avg**, **`2.075 ms` p95**

### 4.2 End-to-End Orchestration & Telemetry Separation

- **Python Orchestration + DRL Overhead (15 mocked multi-step turns):** **`3.171 ms` avg**, **`4.225 ms` p95**, **`4.328 ms` max**.
- **Telemetry Separation Verified:** `TurnMetrics.to_log_dict()` preserves heuristic budgets under `context_optimization` with `is_estimate: true` and `estimation_method: "model_aware_heuristic_v1"`, cleanly separated from provider-reported `groq_calls[*].token_usage` (`actual_groq_prompt_tokens`, `actual_groq_completion_tokens`).

---

## 5. Compatibility, Security & Reliability Checklist

| Verification Area | Evidence | Result |
| :--- | :--- | :--- |
| Frontend payload compatibility (`AgentChatResponse.products`, `tool_results`, `images`, `slug`, `sizeStock`, `rating`, `shipment`, `tracking_summary`) | `test_v2_data_refining_context_isolation.py`, `test_v2_data_refining_runtime_validation.py` | **Pass** |
| Multi-turn anaphora & order continuity | `test_v2_data_refining_projections.py`, `test_v2_data_refining_history_optimizer.py`, `test_v2_data_refining_runtime_validation.py` | **Pass** |
| Guest restriction + JWT auth + cross-user/conversation isolation (`401` / `403` / `404` / `409`) | `test_v2_api_asgi.py`, `test_v2_security_and_auth.py`, `test_v2_cart_wishlist_hitl.py` | **Pass** |
| Server-side HITL (no plain-text mutation execution, single-use `/confirm`, replay `409`, `/cancel`) | `test_v2_cart_wishlist_hitl.py`, `test_v2_data_refining_runtime_validation.py` (`test_08`) | **Pass** |
| Edge cases: empty/long history, malformed `tool_calls`, duplicate/missing IDs, invalid numerics, missing shipment, overflow, Groq/Dripzoid errors, partial persistence failure, context reset, `CancelledError` cleanup | `test_v2_data_refining_runtime_validation.py` (`test_01`–`test_08`), `test_v2_data_refining_foundation.py` (`test_01`–`test_20`) | **Pass** |

---

## 6. Regression Test Runs

- **Targeted V2 & DRL Suites (13 test modules):** `Ran 107 tests in 2.139s — OK`
- **Full Repository Suite (`unittest discover -s tests -v`):** `Ran 167 tests in 6.160s — OK`
- **Bytecode Compile (`compileall -q app tests`) & Whitespace Check (`git diff --check`):** `EXIT 0`
- **Protected Repositories (`AskDrip-Backend-V2`, `Dripzoid-Backend-V2`):** Zero modifications.

---

## 7. Staging Readiness Recommendation

- **Classification:** **`LOCAL VALIDATION COMPLETE`**
- **Rationale:** All automated unit, ASGI integration, security, HITL, DRL projection, history optimization, and failure-mode tests pass locally with zero defects remaining. To promote to **`STAGING CANDIDATE`**, run the non-mutating local Postman checks in [ASKDRIP_V2_PHASE4_POSTMAN_VALIDATION_PLAN.md](file:///C:/MyProjects/AskDrip-Backend-V2-phase1-release/reports/ASKDRIP_V2_PHASE4_POSTMAN_VALIDATION_PLAN.md) (`Test A`–`Test G`, avoiding `/confirm` on real customer accounts) against a running server populated with live `GROQ_API_KEY` + staging Dripzoid credentials and inspect real `actual_groq_prompt_tokens` in server logs.
