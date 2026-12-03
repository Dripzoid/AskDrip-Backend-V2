# AskDrip V2.1 — Phase 4 Local Postman & Swagger Validation Plan

**Target Repository:** `C:\MyProjects\AskDrip-Backend-V2-phase1-release`
**Local Base URL:** `http://127.0.0.1:8000`
**Swagger / OpenAPI Docs:** `http://127.0.0.1:8000/docs` (`GET /openapi.json`)
**Auth Header Format:** `Authorization: Bearer {{customer_jwt}}`

> [!IMPORTANT]
> - Never use `POST /api/v2/agent/confirm` on a real customer account or live cart/wishlist/order. Use `POST /api/v2/agent/cancel` (or a dedicated isolated QA test account) so no production/customer commerce state is mutated.
> - For guest tests (**Test B**, **Test C**), set Postman **Auth = No Auth** so an existing `Bearer` token does not accidentally leak into guest requests.

---

## Verified FastAPI Endpoints (Exact Routes)

| Method | Exact Path | Auth Requirement | Purpose |
| :--- | :--- | :--- | :--- |
| `GET` | `/` | None | Root SDK banner |
| `GET` | `/api/v1/health` | None | Vector caches, KB routes, service config booleans |
| `GET` | `/api/v2/agent/status` | None | Registered tools, confirmation tools, auth tools, model, limits |
| `POST` | `/api/v2/agent/chat` | Optional Bearer JWT | Guest or authenticated multi-turn agent orchestration |
| `POST` | `/api/v2/agent/confirm` | Required Bearer JWT | Execute a single-use server-side pending confirmation |
| `POST` | `/api/v2/agent/cancel` | Required Bearer JWT | Cancel a server-side pending confirmation |
| `GET` | `/api/v2/agent/conversations` | Required Bearer JWT | List authenticated customer's conversations |
| `GET` | `/api/v2/agent/conversations/{conversation_id}` | Required Bearer JWT | Retrieve persisted messages for one owned conversation |

---

## Test A — Health and V2 Status

### A1. Health Check
- **Method & URL:** `GET http://127.0.0.1:8000/api/v1/health`
- **Headers:** `Accept: application/json`, optional `X-Request-ID: phase4-health-001`
- **Auth:** No Auth
- **Expected Response:** `200 OK`
  - `success: true`
  - `data.status: "healthy"`
  - `data.product_vectors.loaded: true` (verify `count > 0`)
  - `data.knowledge_bases.loaded: true`
  - `data.capabilities.groq_configured: true`
  - Response header `X-Request-ID` echoed if valid `[A-Za-z0-9._-]{1,64}`.

### A2. Agent V2 Status
- **Method & URL:** `GET http://127.0.0.1:8000/api/v2/agent/status`
- **Auth:** No Auth
- **Expected Response:** `200 OK`
  - `success: true`
  - `groq_model: "openai/gpt-oss-120b"`
  - `registered_tools` contains all 15 tools (`add_to_cart`, `add_to_wishlist`, `get_fashion_recommendations`, `get_order_details`, `get_order_history`, `get_order_status`, `get_product_details`, `remove_from_cart`, `remove_from_wishlist`, `request_checkout_handoff`, `search_products`, `track_order`, `update_cart`, `view_cart`, `view_wishlist`)
  - `confirmation_required_tools` contains all 6 mutation/handoff tools (`add_to_cart`, `update_cart`, `remove_from_cart`, `add_to_wishlist`, `remove_from_wishlist`, `request_checkout_handoff`)
  - `max_tool_iterations: 5`, `confirmation_ttl_seconds: 300`.

---

## Test B — Guest Product Search

- **Method & URL:** `POST http://127.0.0.1:8000/api/v2/agent/chat`
- **Headers:** `Content-Type: application/json`, optional `X-Request-ID: phase4-guest-search`
- **Auth:** **No Auth** (explicitly clear Postman inherited Bearer token)
- **Request Body:**
```json
{
  "prompt": "Find black oversized hoodies under 3000"
}
```
- **Expected Response:** `200 OK`
  - `success: true`
  - `authenticated: false`
  - `conversation_id: null` (guest chats never create or persist DB conversations)
  - `pending_confirmation: null`
  - `products` and/or `tool_results` contain full frontend catalog card fields (`id`, `name`, `price`, `images`, `sizes`, `colors`, `stock` / `sizeStock`) without any internal keys or PII
  - **Server Log Check:** Look for `"V2 agent chat metrics"` matching `request_id` (`phase4-guest-search`):
    - Verify `refinements[0]` shows `raw_bytes > refined_bytes`
    - Verify `context_optimization` contains `model_family`, `estimation_method: "model_aware_heuristic_v1"`, `is_estimate: true`, `total_estimated_prompt_tokens`
    - Verify `groq_calls[*].token_usage` reports actual `prompt_tokens`, `completion_tokens`, `total_tokens`, and `context_optimization.actual_groq_prompt_tokens` / `actual_groq_completion_tokens`.

---

## Test C — Guest Security Boundary (Blocked Auth Tools)

- **Method & URL:** `POST http://127.0.0.1:8000/api/v2/agent/chat`
- **Headers:** `Content-Type: application/json`, `X-Request-ID: phase4-guest-block`
- **Auth:** **No Auth**
- **Request Body:**
```json
{
  "prompt": "Show my cart and track my latest order"
}
```
- **Expected Response:** `200 OK`
  - `success: true`, `authenticated: false`, `conversation_id: null`
  - `response` clearly tells the customer to sign in to view cart or order details
  - Any attempted restricted tool in `tool_results` (if called by the LLM) must have `status: "blocked"` — zero cart, wishlist, or order records exposed
  - Also verify protected routes directly reject unauthenticated calls (`401 Unauthorized`):
    - `GET /api/v2/agent/conversations` (No Auth) -> `401`
    - `POST /api/v2/agent/confirm` (No Auth) -> `401`
    - `POST /api/v2/agent/cancel` (No Auth) -> `401`.

---

## Test D — Authenticated Multi-Turn Product Continuity

### D1. Turn 1 — Initial Product Discovery
- **Method & URL:** `POST http://127.0.0.1:8000/api/v2/agent/chat`
- **Auth:** `Bearer {{customer_jwt}}`
- **Request Body:**
```json
{
  "prompt": "Show me streetwear jackets or hoodies under 3500",
  "title": "Phase 4 Jacket Search"
}
```
- **Expected Response:** `200 OK`
  - `success: true`, `authenticated: true`
  - `conversation_id` returned (save as Postman variable `{{conv_id}}`)
  - `products` populated with complete frontend card fields (`id`, `name`, `price`, `images`, `sizes`, `colors`).

### D2. Turn 2 — Anaphoric Reference Continuity
- **Method & URL:** `POST http://127.0.0.1:8000/api/v2/agent/chat`
- **Auth:** `Bearer {{customer_jwt}}`
- **Request Body:**
```json
{
  "conversation_id": "{{conv_id}}",
  "prompt": "What sizes and colors are available for the first one?"
}
```
- **Expected Response:** `200 OK`
  - `conversation_id == "{{conv_id}}"`
  - `tool_results` shows `get_product_details` executed for the exact verified `id` of the first product from Turn 1 (or grounded answer matching its verified sizes/colors without asking which item)
  - Verify `GET /api/v2/agent/conversations/{{conv_id}}` (`200 OK`) shows persisted `user` and `assistant` messages.

---

## Test E — Authenticated Read-Only Order Retrieval & Tracking

### E1. Order History Lookup
- **Method & URL:** `POST http://127.0.0.1:8000/api/v2/agent/chat`
- **Auth:** `Bearer {{customer_jwt}}`
- **Request Body:**
```json
{
  "conversation_id": "{{conv_id}}",
  "prompt": "Show my recent orders"
}
```
- **Expected Response:** `200 OK`
  - `authenticated: true`
  - If customer has orders, `tool_results` includes `get_order_history` with sanitized order summaries (`id`, `orderNumber`, `orderStatus`, `totalAmount`) and zero leaked PII (`customer_email`, `phone`, `address` absent)
  - If customer has zero orders, assistant clearly explains no orders were found (never fabricating an order ID).

### E2. Follow-Up Shipment Tracking
- **Method & URL:** `POST http://127.0.0.1:8000/api/v2/agent/chat`
- **Auth:** `Bearer {{customer_jwt}}`
- **Request Body:**
```json
{
  "conversation_id": "{{conv_id}}",
  "prompt": "Track my latest order and share courier and current delivery status"
}
```
- **Expected Response:** `200 OK`
  - `tool_results` contains `track_order` (or `get_order_status`)
  - Assistant separates `order_status` vs `shipment_status` cleanly and states honestly if shipment/AWB tracking is unavailable (`tracking_available: false`), never inventing courier names, AWB numbers, or ETA dates.

---

## Test F — Cart / Wishlist HITL Proposal (Non-Mutating)

- **Method & URL:** `POST http://127.0.0.1:8000/api/v2/agent/chat`
- **Auth:** `Bearer {{customer_jwt}}`
- **Request Body:**
```json
{
  "conversation_id": "{{conv_id}}",
  "prompt": "Add the first hoodie from earlier in size M and color Black to my cart"
}
```
- **Expected Response:** `200 OK`
  - `pending_confirmation` is non-null:
    - `status: "pending"`
    - `tool_name: "add_to_cart"`
    - `confirmation_id` present (`len >= 8`, save as `{{confirmation_id}}`)
    - `conversation_id == "{{conv_id}}"`
    - `expected_price` and `available_stock` verified live from Dripzoid
    - `action_summary` matches verified product/size/color/quantity
  - `intent: "confirm_add_to_cart"`
  - Response **never** claims the item is already added.

### Optional Safe Cleanup (`Cancel`, No Mutation)
- **Method & URL:** `POST http://127.0.0.1:8000/api/v2/agent/cancel`
- **Auth:** `Bearer {{customer_jwt}}`
- **Request Body:**
```json
{
  "confirmation_id": "{{confirmation_id}}",
  "conversation_id": "{{conv_id}}"
}
```
- **Expected Response:** `200 OK` with `status: "cancelled"`, zero cart mutation performed.

> [!CAUTION]
> Do **not** call `POST /api/v2/agent/confirm` against a real customer account. Only execute `/confirm` on an isolated synthetic QA test customer or inside automated mocked tests.

---

## Test G — Auth & Conversation Ownership Rejection

### G1. Invalid / Expired JWT Rejection
- **Method & URL:** `POST http://127.0.0.1:8000/api/v2/agent/confirm` (and `GET /api/v2/agent/conversations`)
- **Headers:** `Authorization: Bearer invalid.jwt.token`
- **Request Body (for `/confirm`):**
```json
{
  "confirmation_id": "nonexistent_conf_1234",
  "conversation_id": "conv-unauthorized"
}
```
- **Expected Response:** `401 Unauthorized`.

### G2. Cross-User / Invalid Confirmation Rejection (With Secondary Account or Mismatched Conversation)
- **Method & URL:** `POST http://127.0.0.1:8000/api/v2/agent/confirm`
- **Auth:** `Bearer {{customer_jwt_user_b}}` (or mismatched `conversation_id` on `{{customer_jwt}}`)
- **Expected Response:**
  - Mismatched `confirmation_id` + `conversation_id` -> `404` or `409 Conflict`
  - Different authenticated customer attempting to confirm `user_a`'s `confirmation_id` -> `403 Forbidden`
  - Replaying an already cancelled confirmation -> `409 Conflict`.
