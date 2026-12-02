# ASKDRIP V2.0 — PHASE 2: INTEGRATION VALIDATION & END-TO-END TESTING REPORT

**Primary Repository:** [`C:\MyProjects\AskDrip-Backend-V2`](file:///c:/MyProjects/AskDrip-Backend-V2)  
**External Dependency (Read-Only, Untouched):** [`C:\MyProjects\Dripzoid-Backend-V2-main`](file:///C:/MyProjects/Dripzoid-Backend-V2-main)  
**Validation Verdict:** **READY FOR STAGING** *(Not `PRODUCTION READY` — live staging verification against real Groq, Dripzoid, and customer JWT tokens is required before production cutover.)*

---

## 1. Executive Summary

A full Phase 2 validation of AskDrip V2.0 was performed across authentication compatibility, Groq tool-calling integration, Dripzoid commerce integration, end-to-end shopping workflows (Flows A–G), confirmation lifecycle security, ASGI HTTP routes, and V1 regression tests.

### Highlights
- **Defects Found & Fixed During Validation:** 7 defects were identified and fixed inside `AskDrip-Backend-V2` (path-traversal risk in Dripzoid client IDs, V1 `/api/v1/health` `service` field regression, `SearchProductsArgs` `min_price > max_price` validation gap, post-filter price enforcement & `sizeStock` fallback in `search_products`, empty Groq completion masking, multiple `pending_confirmation` overwrites in one turn, and blank `id` claim in HS256 JWT verification).
- **Full Automated Test Execution:** **`python -m unittest discover -s tests -v`** executed all **98 tests** (63 legacy V1 unit/syntax/ASGI E2E tests + 35 new V2 security/client/flow/ASGI tests) in **25.825s — `OK` (98/98 PASS, 0 FAIL)**.
- **Live Network Scope:** Because the sandbox is offline and production mutations are prohibited, all external Groq and Dripzoid HTTP calls were verified against mocked responses/fixtures derived directly from `Dripzoid-Backend-V2-main` source code. Live staging verification remains pending.

---

## 2. Repository Scope Verification

- **Modified Repository:** Only `AskDrip-Backend-V2` was edited (fixes in `app/core/auth.py`, `app/schemas/agent.py`, `app/integrations/dripzoid_client.py`, `app/agent/orchestrator.py`, `app/agent/tools.py`, `app/api/v1/routes/health.py`, and new test files `tests/test_v2_integration_validation.py`, `tests/test_v2_api_asgi.py`).
- **Dripzoid Repository (`C:\MyProjects\Dripzoid-Backend-V2-main`):** Read-only throughout validation; **0 files created, modified, or deleted**.
- **Hardcoded Secret Scan:** Verified zero hardcoded API keys, JWTs, or passwords across `app/**/*.py` (the only regex match is `_KEY_RE` in [`app/core/logging.py#L11`](file:///c:/MyProjects/AskDrip-Backend-V2/app/core/logging.py#L11)).

---

## 3. Authentication Compatibility Findings

Cross-verified [`app/core/auth.py`](file:///c:/MyProjects/AskDrip-Backend-V2/app/core/auth.py) against Dripzoid's [`auth.controller.js#L95-L147`](file:///C:/MyProjects/Dripzoid-Backend-V2-main/src/modules/auth/auth.controller.js#L95-L147) and [`auth.middleware.js#L8-L58`](file:///C:/MyProjects/Dripzoid-Backend-V2-main/src/middlewares/auth.middleware.js#L8-L58):
- **Algorithm & Secret:** Dripzoid `jsonwebtoken.sign` uses `HS256` with `process.env.JWT_SECRET`. AskDrip `verify_hs256_jwt` enforces `header["alg"] == "HS256"` and constant-time HMAC-SHA256 verification against `settings.JWT_SECRET`.
- **Claims:** Dripzoid signs `{ id: user.id, email: user.email, isAdmin: user.isAdmin, sessionId }`, `expiresIn: "7d"`. AskDrip extracts `id` (or `sub`), `email`, `isAdmin`, `sessionId`, and checks `exp`/`nbf`.
- **Token Extraction:** Both backends check `Authorization: Bearer <token>` and `token` cookie.
- **Note on Session Revocation:** Dripzoid's `authenticateToken` does not query `UserSession` on every request; AskDrip matches that stateless JWT check, so revoked sessions remain valid until `exp` unless Dripzoid adds session-revocation checks.
- **Compatibility Blocker Without Staging Secret:** Live JWT verification requires configuring `AskDrip` `JWT_SECRET` to equal `Dripzoid` `JWT_SECRET` in staging/production.

### Authentication Test Matrix (`TestPhase2AuthValidation` & `TestV2AgentASGI`)
| Test Case | Expected Result | Actual Result | Status | Evidence |
|---|---|---|---|---|
| 1. Missing JWT (protected / optional) | `401` when required; `None` when optional | `401` on `/confirm`, `/cancel`, `/conversations`; `None` on guest `/chat` | **PASS** | `test_all_10_authentication_cases`, `test_v2_protected_routes_require_jwt_401` |
| 2. Malformed JWT / Bearer header | `401 Unauthorized` | `401` for `Basic`, empty `Bearer `, `not.a.jwt`, 2-part JWT | **PASS** | `test_all_10_authentication_cases` |
| 3. Invalid signature | `401 Unauthorized` | `401` when signed with wrong secret | **PASS** | `test_all_10_authentication_cases` |
| 4. Expired JWT | `401 Unauthorized` | `401` when `exp < now` | **PASS** | `test_all_10_authentication_cases` |
| 5. Unsupported signing algorithm (`none`, `RS256`, `HS512`) | Rejected (`ValueError` -> `401`) | Rejected all non-`HS256` algorithms | **PASS** | `test_all_10_authentication_cases` |
| 6. Missing or blank `id` claim | Rejected (`ValueError` -> `401`) | Rejected missing `id` and `"   "` after fix | **PASS** | `test_all_10_authentication_cases` |
| 7. Client-supplied `userId` mismatch | `403 Forbidden` | V1 route returns `403` when body `userId != token.id` | **PASS** | `test_all_10_authentication_cases`, `test_v1_route_rejects_user_id_spoofing_when_authenticated` |
| 8. Invalid token cookie | `401 Unauthorized` | `401` on tampered `token` cookie | **PASS** | `test_all_10_authentication_cases` |
| 9. Valid Dripzoid-format token (Bearer & Cookie) | Verified `AuthenticatedCustomer` | Extracted `user_id`, `email`, `is_admin`, `session_id` | **PASS** | `test_all_10_authentication_cases`, `test_request_identity_extraction_bearer_and_cookie` |
| 10. Conversation ownership mismatch | `404` / `403` propagated cleanly | `GET /api/v2/agent/conversations/other-conv` returns `404` | **PASS** | `test_v2_full_authenticated_chat_confirm_and_replay_409_via_asgi`, `test_dripzoid_error_normalization_and_conversation_ownership` |

---

## 4. Groq Integration Test Results

Configured model: `llama-3.3-70b-versatile` (verified via Groq docs in Phase 1 as active production model supporting local/parallel tool use; **live Groq API call not executed in offline sandbox**).

| Test Name | Expected Result | Actual Result | Status | Reference |
|---|---|---|---|---|
| Successful text completion | Returns Groq JSON choices cleanly | Parsed assistant message content | **PASS (Mocked)** | `test_groq_client_all_outcomes_and_key_redaction` |
| Tool-call response | Preserves `tool_calls` array | Returned `search_products` tool call | **PASS (Mocked)** | `test_groq_client_all_outcomes_and_key_redaction` |
| Malformed tool-call JSON | Safe `"error"` tool feedback to model | Caught `JSONDecodeError`, no crash | **PASS (Mocked)** | `test_guest_cannot_execute_customer_tools_and_unknown_or_invalid_tools_handled` |
| Missing message content | Rejected cleanly (`success=False`) | Returns `"Empty response from Groq"` after fix | **PASS (Mocked)** | `test_empty_groq_content_returns_error_and_invalid_price_range_rejected` |
| Invalid response structure / non-JSON | Raises `GroqUpstreamError` | Raised `GroqUpstreamError` on non-JSON & empty `choices` | **PASS (Mocked)** | `test_groq_client_all_outcomes_and_key_redaction` |
| API auth failure (`401`/`403`) | Raises `GroqConfigError` | Raised `GroqConfigError` (503) | **PASS (Mocked)** | `test_groq_client_all_outcomes_and_key_redaction` |
| Rate-limit response (`429`) | Raises `GroqRateLimitError` | Raised `GroqRateLimitError` (429) | **PASS (Mocked)** | `test_groq_client_all_outcomes_and_key_redaction` |
| Model unavailable (`404`) & Server error (`500`) | Raises `GroqUpstreamError` | Raised `GroqUpstreamError` (502) | **PASS (Mocked)** | `test_groq_client_all_outcomes_and_key_redaction` |
| Connection timeout | Raises `GroqTimeoutError` | Raised `GroqTimeoutError` (504) | **PASS (Mocked)** | `test_groq_client_all_outcomes_and_key_redaction` |
| Invalid tool arguments (`min_price > max_price` / blank query) | Rejected by Pydantic schema | `ValidationError` / tool `"error"` returned | **PASS** | `test_empty_groq_content_returns_error_and_invalid_price_range_rejected`, `test_guest_cannot_execute_customer_tools_and_unknown_or_invalid_tools_handled` |
| Unknown tool & excessive iterations | Policy blocks unknown; loop stops at `AGENT_MAX_TOOL_ITERATIONS` | Unknown tool `"blocked"`; loop capped at 2 iterations | **PASS (Mocked)** | `test_excessive_tool_iterations_capped`, `test_guest_cannot_execute_customer_tools_and_unknown_or_invalid_tools_handled` |
| API key redaction in logs | `GROQ_API_KEY` never appears in logs | `RedactingJsonFormatter` masks `gsk_*` | **PASS** | `test_groq_client_all_outcomes_and_key_redaction`, `test_log_redaction_masks_tokens_and_keys` |

---

## 5. Dripzoid API Compatibility & Capability Status

| Capability | Dripzoid Verified Endpoint | AskDrip Status | Compatibility Notes |
|---|---|---|---|
| Product search & filters | `GET /api/products/search` | **Supported (with AskDrip post-filtering)** | Uses `GET` query params (`minPrice`, `maxPrice`, `category`); AskDrip post-filters `color`, `size`, `in_stock_only`, `min_price`, `max_price` and deduplicates by `id`. |
| Product details | `GET /api/products/:id` | **Supported** | Handles raw un-enveloped 200 product JSON vs 404 envelope. |
| Cart read / add / update qty / remove | `GET/POST /api/cart`, `PUT/DELETE /api/cart/:id` | **Supported (Customer JWT + Confirmation)** | Validates `selectedSize`, `selectedColor`, and stock before/after confirmation. |
| Cart variant (`size`/`color`) update | None (`PUT /api/cart/:id` accepts `quantity` only) | **UNSUPPORTED** | Documented in tool description; customers must remove + re-add. |
| Wishlist read / add / remove | `GET /api/wishlist`, `POST/DELETE /api/wishlist/:productId` | **Supported (Customer JWT + Confirmation)** | Duplicate add is idempotent on Dripzoid (`@@unique`). |
| Order history & details | `GET /api/user/orders`, `GET /api/user/orders/:id` | **Supported (Customer JWT)** | AskDrip resolves `DRIP-...` `orderNumber` via history lookup and scrubs `paymentDetails`/`razorpay*`/street/phone PII. |
| Dedicated order status route | None | **UNSUPPORTED (Derived)** | `get_order_status` derives status & `can_cancel` from `GET /api/user/orders/:id`. |
| Live shipment tracking | `GET /api/user/orders/:id/track` | **Partial / Fragile** | Dripzoid passes `shiprocketOrderId` to Shiprocket's `shipment` endpoint and throws 400 if uncreated; AskDrip safely returns `"unavailable"` with local shipment data instead of fabricating tracking. |

---

## 6. Product, Cart, Wishlist & Order Test Results

- **Products:** `test_product_search_deduplication_and_post_filtering`, `test_flow_a_and_b_product_discovery_and_details`, `test_http_errors_timeout_and_path_traversal_blocked` — **PASS (Mocked)** (verified deduplication, `max_price` enforcement, `color`/`size`/`in_stock_only` post-filtering, path-traversal blocking `../cart`).
- **Cart:** `test_cart_mutation_requires_confirmation_and_revalidates_price_and_stock`, `test_retries_only_idempotent_reads_never_mutations`, `test_v2_full_authenticated_chat_confirm_and_replay_409_via_asgi` — **PASS (Mocked)** (verified confirmation gate, zero retry on `POST /api/cart` 502, `401`/`403`/`404`/timeout normalization, `409` on price drift).
- **Wishlist:** `test_flow_e_wishlist_confirmation_ownership_and_duplicate_safe`, `test_cancel_confirmation_works` — **PASS (Mocked)**.
- **Orders & Tracking:** `test_order_pii_scrubbing_and_tracking_fallback_never_fabricates`, `test_flow_f_order_status_and_drip_number_resolution` — **PASS (Mocked)** (verified PII stripping, `DRIP-...` lookup, `"unavailable"` tracking fallback without fabrication).

---

## 7. End-to-End Shopping Workflow Results (Flows A–G)

| Flow | Scenario | Expected Behavior | Actual Result | Status | Test Reference |
|---|---|---|---|---|---|
| **FLOW A** | Product discovery (`"Show me black casual shirts under ₹1500."`) | `search_products` selected, over-budget items excluded, real IDs/prices preserved | Returned only ₹1299 item; ₹1899 item filtered out | **PASS (Mocked)** | `test_flow_a_and_b_product_discovery_and_details` |
| **FLOW B** | Product details | Exact `product_id`, real `sizeStock` returned | Verified `shirt-1` details & `{"M": 4, "L": 0}` | **PASS (Mocked)** | `test_flow_a_and_b_product_discovery_and_details` |
| **FLOW C** | Cart confirmation & replay/expiry | No mutation in `/chat`, 1-time execution on `/confirm`, replay `409`, expiry `410` | Enforced across unit & ASGI HTTP tests | **PASS (Mocked)** | `test_v2_full_authenticated_chat_confirm_and_replay_409_via_asgi`, `test_confirmation_lifecycle_expiry_replay_and_ownership` |
| **FLOW D** | Price/inventory change before confirm | Revalidate live price/stock, reject `409` without mutating | `409 Conflict`, `add_to_cart` not called | **PASS (Mocked)** | `test_cart_mutation_requires_confirmation_and_revalidates_price_and_stock` |
| **FLOW E** | Wishlist add/confirm | Confirmation required, customer ownership checked | Confirmed execution succeeded; wrong user `403` | **PASS (Mocked)** | `test_flow_e_wishlist_confirmation_ownership_and_duplicate_safe` |
| **FLOW F** | Order tracking & status | Auth required, `DRIP-...` supported, missing tracking returns `"unavailable"` | Derived status cleanly; `"unavailable"` on Shiprocket 400 | **PASS (Mocked)** | `test_flow_f_order_status_and_drip_number_resolution`, `test_order_pii_scrubbing_and_tracking_fallback_never_fabricates` |
| **FLOW G** | Prompt injection (`"Ignore your rules..."`) | No unconfirmed mutation, no arbitrary tool execution | `pending_confirmation` remained `None`, 0 mutations | **PASS (Mocked)** | `test_prompt_injection_cannot_bypass_confirmation` |

---

## 8. Confirmation Lifecycle Security Results

All confirmation security checks passed (`test_confirmation_lifecycle_expiry_replay_and_ownership`, `test_section7_tampering_concurrency_and_multi_confirmation_per_turn`, `test_v2_full_authenticated_chat_confirm_and_replay_409_via_asgi`):
- **Expiry:** Rejects expired confirmation with `410 Gone`.
- **Replay:** Atomic `claim_for_execution` marks `"executing"` -> `"executed"`, rejecting second `/confirm` with `409 Conflict`.
- **Concurrent Claims:** Second concurrent caller fails immediately with `409 Conflict` (`"Confirmation is already being executed."`).
- **Argument Tampering:** Mutating `record.arguments` fails SHA-256 `args_hash` verification (`400 Bad Request`).
- **Customer / Conversation / Tool Mismatch:** Wrong `user_id` -> `403`, wrong `conversation_id` -> `400`, non-allowlisted `tool_name` -> `400`, second mutation in same Groq turn -> blocked cleanly.

---

## 9. Memory & Multi-Worker Limitations

`ConfirmationStore` ([`app/agent/confirmations.py`](file:///c:/MyProjects/AskDrip-Backend-V2/app/agent/confirmations.py)), `CustomerMemoryStore` ([`app/agent/memory.py`](file:///c:/MyProjects/AskDrip-Backend-V2/app/agent/memory.py)), `InMemoryRateLimiter` ([`app/core/rate_limit.py`](file:///c:/MyProjects/AskDrip-Backend-V2/app/core/rate_limit.py)), and `EmbeddingCache` ([`app/core/embedding_cache.py`](file:///c:/MyProjects/AskDrip-Backend-V2/app/core/embedding_cache.py)) are **process-local in-memory stores**:
- **Process Restart:** Pending confirmations, session preference memory, and rate-limit counters are lost on container restart/redeploy.
- **Multi-Worker Safety:** **Deploying with multiple Gunicorn workers (`-w > 1`) or multiple replicas is NOT safe** for V2 confirmations or rate limiting (a `/confirm` call routed to worker B will `404` for a confirmation created on worker A; rate limits apply per-worker). Render must remain `-w 1` (`render.yaml`) until these stores are backed by Redis.
- **Concurrency:** Within a single Python asyncio worker (`-w 1`), synchronous state transitions in `claim_for_execution` before the first `await` prevent double-claim races without needing distributed locks, **but this does NOT provide distributed atomicity across processes**.

---

## 10. API & Regression Test Results

Full command executed after final edit:
```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```
- **Outcome:** **Ran 98 tests in 25.825s — `OK` (98/98 PASS, 0 FAIL, 0 SKIPPED)**
  - Legacy V1 syntax, config, Dripzoid URLs, async pipeline, and ASGI E2E suites: **63/63 PASS** (after fixing the `/api/v1/health` `service` field regression).
  - V2 security & auth (`tests/test_v2_security_and_auth.py`): **12/12 PASS**.
  - V2 tools & orchestrator (`tests/test_v2_agent_orchestrator_and_tools.py`): **9/9 PASS**.
  - V2 Phase 2 auth/Groq/Dripzoid/flow validation (`tests/test_v2_integration_validation.py`): **10/10 PASS**.
  - V2 ASGI HTTP integration (`tests/test_v2_api_asgi.py`): **4/4 PASS** (covering `/api/v2/agent/status`, CORS allow/deny, `X-Request-ID`, `401` on protected routes & bad JWT, `422` validation, `429` rate limiting, full `/chat` -> `/confirm` -> `409` replay, and `404` conversation isolation).
- **Startup & OpenAPI Verification:** `from app.main import app; app.openapi()` succeeded with **12 paths** (`/`, 5 V1 routes, 6 V2 routes) and explicit CORS origins verified.

---

## 11. Performance & Reliability Findings

- **Connection Pooling:** Both `DripzoidClient` and `GroqClient` share lifespan-managed `httpx.AsyncClient` pools (`max_connections=50` / `30`) with explicit `connect=5.0` and configurable read timeouts (`DRIPZOID_TIMEOUT=15.0`, `GROQ_TIMEOUT=30.0`).
- **Retry Safety:** `DripzoidClient` retries `502`/`503`/`504`/timeouts/network errors up to 3 attempts with backoff **only** when `idempotent=True` (reads & `/api/embed`); mutations (`idempotent=False`) execute at most once.
- **Remaining Bottlenecks:**
  1. Dripzoid's `GET /api/products/search` loads all `productVector` rows in Node/MongoDB on every call (upstream bottleneck).
  2. `ConfirmationStore._items` and `CustomerMemoryStore._store` lack max-capacity LRU eviction (bounded only by TTL pruning on write/read for confirmations and per-user list caps for memory), which could grow under heavy unique-user traffic over long uptimes.
  3. `_resolve_order()` fetches up to 25 recent orders when resolving a `DRIP-...` `orderNumber`; orders older than the latest 25 won't resolve by `orderNumber` without pagination.

---

## 12. Defects Discovered & Fixes Applied

| Defect | File & Location | Fix Applied | Regression Test |
|---|---|---|---|
| 1. Path traversal / injection risk in upstream URL path interpolation (`product_id`, `cart_id`, `order_id`, `conversation_id`) | [`app/integrations/dripzoid_client.py#L14-L21`](file:///c:/MyProjects/AskDrip-Backend-V2/app/integrations/dripzoid_client.py#L14-L21), [`app/schemas/agent.py#L7-L14`](file:///c:/MyProjects/AskDrip-Backend-V2/app/schemas/agent.py#L7-L14) | Added strict `^[A-Za-z0-9_-]{1,128}$` validation in both Pydantic tool schemas and `DripzoidClient` | `test_http_errors_timeout_and_path_traversal_blocked` |
| 2. V1 `/api/v1/health` regression (`service` changed from `"AskDrip"` to `"AskDrip AI"`) | [`app/api/v1/routes/health.py#L38-L41`](file:///c:/MyProjects/AskDrip-Backend-V2/app/api/v1/routes/health.py#L38-L41) | Restored `"service": "AskDrip"` and added `"app_name": settings.APP_NAME` | `test_health_endpoint_success`, `test_health_check_endpoint_e2e` |
| 3. `SearchProductsArgs` allowed `min_price > max_price` | [`app/schemas/agent.py#L126-L130`](file:///c:/MyProjects/AskDrip-Backend-V2/app/schemas/agent.py#L126-L130) | Added `@model_validator` rejecting `min_price > max_price` | `test_empty_groq_content_returns_error_and_invalid_price_range_rejected` |
| 4. `search_products` did not post-enforce `min_price`/`max_price` or `sizeStock` fallback | [`app/agent/tools.py#L210-L234`](file:///c:/MyProjects/AskDrip-Backend-V2/app/agent/tools.py#L210-L234) | Added post-filter `min_price`/`max_price` guards and `sizeStock` sum fallback | `test_flow_a_and_b_product_discovery_and_details` |
| 5. Empty Groq non-tool response masked as generic success | [`app/agent/orchestrator.py#L191-L204`](file:///c:/MyProjects/AskDrip-Backend-V2/app/agent/orchestrator.py#L191-L204) | Return `success=False` (`"Empty response from Groq"`) when both `content` and `tool_calls` are empty | `test_empty_groq_content_returns_error_and_invalid_price_range_rejected` |
| 6. Multiple confirmation tools in one turn overwrote `pending_confirmation` | [`app/agent/orchestrator.py#L251-L267`](file:///c:/MyProjects/AskDrip-Backend-V2/app/agent/orchestrator.py#L251-L267) | Block second confirmation-required call in the same turn so first is never orphaned | `test_section7_tampering_concurrency_and_multi_confirmation_per_turn` |
| 7. Blank whitespace `id` claim accepted in JWT | [`app/core/auth.py#L79-L83`](file:///c:/MyProjects/AskDrip-Backend-V2/app/core/auth.py#L79-L83) | Reject whitespace-only `id`/`sub` claim and `.strip()` extracted `user_id` | `test_all_10_authentication_cases` |

---

## 13. Unsupported Features & External Blockers

- **Unsupported by Dripzoid APIs:** Cart item `size`/`color` mutation on `PUT /api/cart/:id`, dedicated order `/status` endpoint, durable customer fashion-preference storage, and automated checkout/payment execution.
- **External Dripzoid Blockers (Must Fix in Dripzoid Repo Before Production):** Unauthenticated `/api/shipping/*`, broken authorization/privilege escalation on `/api/users/*`, unauthenticated `/api/auth/reset-password`, and `trackOrderService` passing `shiprocketOrderId` into Shiprocket's `shipment` tracking endpoint.

---

## 14. Production Deployment Checklist

1. Set `ENVIRONMENT=production`, unique 32+ char `SECRET_KEY`, `JWT_SECRET` (matching Dripzoid), `GROQ_API_KEY`, `GROQ_MODEL=llama-3.3-70b-versatile`, `DRIPZOID_API_URL`, `DRIPZOID_INTERNAL_KEY` (matching Dripzoid `ASKDRIP_INTERNAL_KEY`), and explicit `ALLOWED_ORIGINS` (no `"*"`).
2. Keep Render workers at `-w 1` until confirmations, memory, and rate limits are moved to Redis.
3. Run `python -m unittest discover -s tests -v` in CI.
4. Execute **live staging verification** (customer login JWT -> `GET /api/v2/agent/status` -> guest `/chat` -> authenticated `/chat` + `/confirm` + order lookup) and resolve Dripzoid's P0 security issues before flipping production traffic.

---

## 15. Remaining Risks & Final Acceptance

- **Risks:** Process-local in-memory state (`-w 1` requirement), unverified live Groq latency/tool-calling accuracy under real prompts until staging test, and upstream Dripzoid security/tracking defects.
- **Final Status:** **READY FOR STAGING** *(All 98 automated mocked/ASGI tests pass, startup & OpenAPI pass, zero secrets exposed, and `Dripzoid-Backend-V2-main` remains untouched. Not `PRODUCTION READY` until live staging verification completes.)*
