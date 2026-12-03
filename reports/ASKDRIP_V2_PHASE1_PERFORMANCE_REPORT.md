# AskDrip V2 — Phase 1, 1.1, 1.2 & 1.3: Performance Observability Report

**Repository:** `C:\MyProjects\AskDrip-Backend-V2` (branch `main`)
**Upstream Commerce Reference (Read-Only, Untouched):** `C:\MyProjects\Dripzoid-Backend-V2-main`
**Scope:** Request-scoped monotonic latency instrumentation (`time.perf_counter()`), strict metadata/token/telemetry validation, CORS `X-Request-ID` support, exception request-ID correlation preservation, and persistence outcome visibility. Zero Phase 2 optimizations, zero prompt/model/search/schema changes, and zero Dripzoid modifications.
**Confirmations:**
- The Dripzoid commerce backend was **not accessed or modified**.
- **No commit, push, or deployment** occurred (and nothing was staged).
- **Live staging telemetry has not yet been collected** (all metrics verification so far used mocked Groq/Dripzoid HTTP calls).

---

## 1. Final Phase 1 Architecture

1. **HTTP Request Correlation & Exception Boundary ([`app/main.py`](file:///c:/MyProjects/AskDrip-Backend-V2/app/main.py)):**
   - `CORSMiddleware` includes `"X-Request-ID"` in `allow_headers` while keeping origins, methods, credentials, and other headers unchanged.
   - `request_context_middleware` validates incoming `X-Request-ID` against `[A-Za-z0-9._-]{1,64}` (falling back to `uuid.uuid4().hex[:12]`), stores the validated ID on `request.state.request_id`, binds `request_id_ctx`, echoes `X-Request-ID` on normal responses, and resets `request_id_ctx` in `finally:`.
   - `global_exception_handler` (registered by Starlette on outermost `ServerErrorMiddleware`) temporarily re-binds `request_id_ctx` from `request.state.request_id` around error logging (resetting in `finally:`) and attaches `X-Request-ID` on 500 JSON responses.
2. **Request-Scoped Telemetry Container ([`app/agent/metrics.py`](file:///c:/MyProjects/AskDrip-Backend-V2/app/agent/metrics.py)):**
   - `RequestMetricsScope` binds a `TurnMetrics` instance to `current_metrics_ctx` (`ContextVar`) at `/api/v2/agent/chat` entry (and reuses it idempotently if nested), finalizes and logs a single JSON line (`V2 agent chat metrics: ...`) on exit, and guarantees `current_metrics_ctx.reset()` in `finally:`.
3. **Orchestrator & Upstream Instrumentation:**
   - [`app/api/v2/routes/agent.py`](file:///c:/MyProjects/AskDrip-Backend-V2/app/api/v2/routes/agent.py): wraps `run_agent_chat(...)` in `RequestMetricsScope()`.
   - [`app/agent/orchestrator.py`](file:///c:/MyProjects/AskDrip-Backend-V2/app/agent/orchestrator.py): records `authenticated`, `conversation_action`, `conversation_resolution_ms`, `history_count`, `orchestration_iterations`, per-tool execution `duration_ms` / `status` / `args_meta`, and `persistence_ms` / `persisted_messages` / `persistence_outcome`.
   - [`app/integrations/groq_client.py`](file:///c:/MyProjects/AskDrip-Backend-V2/app/integrations/groq_client.py): records each Groq completion `duration_ms`, `http_status`, `outcome`, `error_type`, `token_usage`, and allowlisted `tool_calls`.
   - [`app/integrations/dripzoid_client.py`](file:///c:/MyProjects/AskDrip-Backend-V2/app/integrations/dripzoid_client.py): records each HTTP attempt (`attempt_duration_ms`, `http_status`, `outcome`, `error_type`) and backoff sleep (`retry_delay_ms`) separately.

---

## 2. Actual Files Created & Modified

### Created (Untracked in Git)
1. [`app/agent/metrics.py`](file:///c:/MyProjects/AskDrip-Backend-V2/app/agent/metrics.py)
2. [`tests/test_v2_performance_observability.py`](file:///c:/MyProjects/AskDrip-Backend-V2/tests/test_v2_performance_observability.py)
3. [`reports/ASKDRIP_V2_PHASE1_PERFORMANCE_REPORT.md`](file:///c:/MyProjects/AskDrip-Backend-V2/reports/ASKDRIP_V2_PHASE1_PERFORMANCE_REPORT.md)

### Modified (Tracked Phase 1 Observability Changes)
1. [`app/main.py`](file:///c:/MyProjects/AskDrip-Backend-V2/app/main.py)
2. [`app/api/v2/routes/agent.py`](file:///c:/MyProjects/AskDrip-Backend-V2/app/api/v2/routes/agent.py)
3. [`app/integrations/groq_client.py`](file:///c:/MyProjects/AskDrip-Backend-V2/app/integrations/groq_client.py)
4. [`app/integrations/dripzoid_client.py`](file:///c:/MyProjects/AskDrip-Backend-V2/app/integrations/dripzoid_client.py)
5. [`app/agent/orchestrator.py`](file:///c:/MyProjects/AskDrip-Backend-V2/app/agent/orchestrator.py) *(contains both Phase 1 telemetry/timing hooks and pre-existing uncommitted search-control changes vs `HEAD`, left intact)*

### Pre-Existing Uncommitted Changes Outside Phase 1 Scope (Preserved Untouched)
`.gitignore`, `app/agent/tools.py`, `app/services/assistant_service.py`, `app/services/chat_service.py`, `tests/__init__.py`, `tests/e2e/__init__.py`, `tests/e2e/test_chat_e2e.py`, `tests/e2e/test_color_match_e2e.py`, `tests/e2e/test_configuration.py`, `tests/e2e/test_health_e2e.py`, `tests/e2e/test_outfit_e2e.py`, `tests/e2e/test_recommendation_e2e.py`, `tests/test_async_pipeline.py`, `tests/test_syntax_and_call_graph.py`.

---

## 3. Verified Security & Telemetry Corrections (Phases 1.1 – 1.3)

1. **Strict Tool Metadata Validation (`sanitize_recorded_args_meta`):**
   - `None -> None`; non-`dict -> {"validation": "invalid_meta"}`.
   - Rejects the entire metadata object (`{"validation": "invalid_meta"}`) if any key is unknown, nested (`dict`/`list`), or fails exact type checks (`bool` rejected for `int`, non-`bool` rejected for `bool`, negative `int` rejected, invalid `"validation"` string rejected).
   - Valid metadata returns a fresh `dict` copy. No raw argument values, product/cart/order IDs, customer tokens, or notes are logged.
2. **Strict Token-Count Validation (`_safe_nonnegative_token_int`, `validate_token_usage`, `extract_safe_token_usage`):**
   - Accepts non-negative integers in `0..10_000_000` and finite non-negative integral floats; rejects booleans, fractional floats, negatives, `NaN`, `+/-inf`, strings, and oversized counts without raising.
   - Supports both direct `reasoning_tokens` and nested `completion_tokens_details.reasoning_tokens` while using `_ALLOWED_TOKEN_USAGE_KEYS` consistently across direct extraction and `TurnMetrics.record_groq_call()`.
3. **Recording-Boundary Validation & Exception Isolation (`TurnMetrics`, `RequestMetricsScope.__exit__`):**
   - Non-boolean finite non-negative durations (`_safe_duration_ms`), valid HTTP status `100..599` or `None` (`_safe_http_status`), non-bool non-negative integer counts, bounded `error_type` (`[A-Za-z0-9_]{1,64}`), registered-tool allowlist (`sanitize_tool_name`), capped `tool_calls` arrays (`MAX_LOGGED_TOOL_CALLS = 20`), and verified V2 allowlists (`ALLOWED_GROQ_OUTCOMES`, `ALLOWED_DRIPZOID_OUTCOMES`, `ALLOWED_DRIPZOID_CONTEXTS`, `ALLOWED_HTTP_METHODS`, `ALLOWED_TOOL_STATUSES`, `ALLOWED_TURN_OUTCOMES`, `ALLOWED_CONVERSATION_ACTIONS`, `ALLOWED_PERSISTENCE_OUTCOMES`).
   - Phase 1.3 hardening moved `self.metrics.finalize(...)` inside the `try:` block of `RequestMetricsScope.__exit__()` so even an error in `finalize()` cannot escape or skip `current_metrics_ctx.reset(self._token)` in `finally:`.
4. **Dripzoid Attempt Timing & Persistence Visibility:**
   - Per-attempt timing uses `attempt_duration_ms` (excluding backoff sleep) and `retry_delay_ms`.
   - `persistence_outcome` tracks `"not_attempted"`, `"success"`, and `"failure"` (including partial writes where user save succeeds and assistant save fails, preserving `persisted_messages=1` and returning the agent response unchanged).

---

## 4. Exact Validation Results & Exit Codes

All commands executed from `C:\MyProjects\AskDrip-Backend-V2` after all Phase 1.3 code and test edits:

1. **Observability Suite:**
   ```powershell
   .\.venv\Scripts\python.exe -m unittest tests.test_v2_performance_observability -v
   ```
   - **Result:** **Ran 13 tests in 1.008s — `OK`** (exit code **`0`**).

2. **All V2 Suites + Syntax & Call-Graph Suite:**
   ```powershell
   .\.venv\Scripts\python.exe -m unittest tests.test_v2_agent_orchestrator_and_tools tests.test_v2_api_asgi tests.test_v2_integration_validation tests.test_v2_security_and_auth tests.test_v2_performance_observability tests.test_syntax_and_call_graph -v
   ```
   - **Result:** **Ran 51 tests in 1.500s — `OK`** (exit code **`0`**).

3. **Full Repository Test Discovery:**
   ```powershell
   .\.venv\Scripts\python.exe -m unittest discover -s tests -v
   ```
   - **Result:** **Ran 111 tests in 4.764s — `FAILED (failures=6, errors=9)`** (exit code **`1`**).
   - **Classification (0 V2 regressions, 0 newly introduced issues):**
     - **Legacy V1 stale mock/import issue (`4` errors)** — `AttributeError: <module 'app.services.chat_service'> does not have the attribute 'validate_fashion_prompt'`:
       1. `e2e.test_chat_e2e.TestChatE2E.test_chat_ai_timeout_returns_sanitized_fallback`
       2. `e2e.test_chat_e2e.TestChatE2E.test_chat_successful_e2e_flow`
       3. `e2e.test_endpoint_matrix.TestEndpointMatrix.test_chat_endpoint_success`
       4. `test_async_pipeline.TestServicesAsyncPipeline.test_generate_chat_response`
     - **Legacy V1 authentication/configuration issue (`11` total: `5` errors + `6` failures)** — V1 route handlers reject unauthenticated calls with HTTP 401 from `app/api/v1/routes/_shared.py:36` when `JWT_SECRET` is configured in `.env`:
       - Errors (`fastapi.exceptions.HTTPException: 401: Authentication required.`):
         5. `test_async_pipeline.TestRouteHandlers.test_chat_route_error_handling`
         6. `test_async_pipeline.TestRouteHandlers.test_chat_route_success`
         7. `test_async_pipeline.TestRouteHandlers.test_color_match_route_success`
         8. `test_async_pipeline.TestRouteHandlers.test_outfit_route_success`
         9. `test_async_pipeline.TestRouteHandlers.test_recommendation_route_success`
       - Failures (`AssertionError: 401 != 200`):
         10. `e2e.test_color_match_e2e.TestColorMatchE2E.test_color_match_successful_e2e_flow`
         11. `e2e.test_endpoint_matrix.TestEndpointMatrix.test_color_match_endpoint_success`
         12. `e2e.test_endpoint_matrix.TestEndpointMatrix.test_outfit_endpoint_success`
         13. `e2e.test_endpoint_matrix.TestEndpointMatrix.test_recommendation_endpoint_success`
         14. `e2e.test_outfit_e2e.TestOutfitE2E.test_outfit_successful_e2e_flow`
         15. `e2e.test_recommendation_e2e.TestRecommendationE2E.test_recommendation_successful_e2e_flow`

4. **Git Diff Hygiene:**
   ```powershell
   git diff --check
   ```
   - **Result:** Exit code **`0`**.

---

## 5. Known Limitations

- **Live staging telemetry has not yet been collected:** all validation runs mock Groq and Dripzoid HTTP transports.
- **Persistence HTTP 2xx semantics:** AskDrip `save_message()` treats HTTP `< 400` as success; because Dripzoid source cannot be modified/reworked from AskDrip-side tests alone, any application-level failure flag inside an HTTP 2xx body (if one exists) would not be detected unless verified in staging.
- **Attempt timing scope:** `attempt_duration_ms` measures client-side HTTP attempt execution and JSON parsing (excluding retry backoff sleep), not isolated socket-level TCP/TLS latency.
- **Middleware timing boundary:** `RequestMetricsScope` enters inside `agent_chat`, so pre-handler FastAPI middleware, rate limiting, JWT checks, and Pydantic validation occur outside `total_ms`.
- **Pre-existing uncommitted worktree state:** `app/agent/orchestrator.py` and several V1 service/test files retain pre-existing uncommitted changes from before Phase 1.
