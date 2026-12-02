# AskDrip V2.0 — Phase 3 Staging Deployment & Live Integration Validation Report

**Date:** 2026-12-02  
**Repository:** `C:\MyProjects\AskDrip-Backend-V2` (branch `main`)  
**External Commerce Dependency (Read-Only, Unmodified):** `C:\MyProjects\Dripzoid-Backend-V2-main` (`https://drz.yuvatejasainadh.me`)  
**Overall Staging Status:** **READY FOR USER DEPLOYMENT ON RENDER — LIVE STAGING CHECKS BLOCKED (NO RENDER CLI / CREDENTIALS / GROQ_API_KEY / JWT_SECRET IN LOCAL ENV)**

---

## 1. Executive Summary

AskDrip V2.0 passed all local automated verification checks (**98/98 unit and ASGI integration tests passing**, **12 OpenAPI routes loading cleanly**, **zero hardcoded secrets**, and **verified live read-only Dripzoid catalog integration**). During Phase 3 pre-deployment verification, two staging-critical configuration fixes were identified and applied inside `AskDrip-Backend-V2`:

1. **Deprecated Groq Model Replaced (`app/core/config.py`, `.env.example`):** Groq retired `llama-3.3-70b-versatile` (and `llama-3.1-8b-instant`) on August 16, 2026. The default `GROQ_MODEL` was updated from `llama-3.3-70b-versatile` to **`openai/gpt-oss-120b`**, an active Groq Production Model (`131,072` context window, client-side function calling via `tools`/`tool_choice="auto"`).
2. **Existing Render Service Name Preserved (`render.yaml`):** Restored `name: askdrip-v1` (matching `HEAD:render.yaml`) instead of `askdrip-v2`, while keeping `healthCheckPath: /api/v1/health`, `-w 1`, and `--timeout 300`.

Live Render staging deployment, authenticated Groq inference, and authenticated Dripzoid JWT validation remain **`BLOCKED`** because this workspace has no Render CLI/API credentials, `https://askdrip-v1.onrender.com/` returned HTTP `404`, and local `.env` lacks `GROQ_API_KEY`, `JWT_SECRET`, and V2 configuration keys.

---

## 2. Repository Boundary & Git Hygiene Verification

| Check | Result | Details |
| :--- | :--- | :--- |
| AskDrip workspace clean scope | **PASS** | All Phase 3 edits restricted to `app/core/config.py`, `.env.example`, `render.yaml`, and this report. |
| `.env` ignored by Git | **PASS** | `git check-ignore -v .env` -> `.gitignore:2:.env`. Not tracked or staged. |
| Dripzoid backend untouched | **PASS** | Zero files created, modified, or deleted in `C:\MyProjects\Dripzoid-Backend-V2-main`. |
| Hardcoded secret scan (`app/**/*.py`) | **PASS** | Zero matches for `gsk_*`, `sk_live_*`, or hardcoded `Bearer` tokens. Production/staging guard in `app/core/config.py:88-94` rejects default `SECRET_KEY`. |
| Git auto-commit | **NOT EXECUTED** | Working tree changes remain uncommitted for review/push by maintainer before Render deploy. |

---

## 3. Groq Model Compatibility Verification & Fix

- **Finding:** Verification against `console.groq.com/docs/deprecations` confirmed that both `llama-3.3-70b-versatile` and `llama-3.1-8b-instant` reached shutdown on **August 16, 2026**, with Groq recommending migration to `openai/gpt-oss-120b` or `openai/gpt-oss-20b`.
- **Verification of Replacement:** `console.groq.com/docs/models` lists **`openai/gpt-oss-120b`** under **Production Models** (`~500 tps`, `131,072` context window, `65,536` max completion tokens, native client-side tool use and JSON mode).
- **Changes Applied:**
  - `app/core/config.py:34`: `GROQ_MODEL: str = "openai/gpt-oss-120b"`
  - `.env.example:23`: `GROQ_MODEL="openai/gpt-oss-120b"`
- **Runtime Configurability:** `GROQ_MODEL` remains fully overridable via Render environment variables without code edits (for example, `openai/gpt-oss-20b` for lower latency/cost).

---

## 4. Render Configuration Audit (`render.yaml`)

Current `render.yaml` (`C:\MyProjects\AskDrip-Backend-V2\render.yaml`):

```yaml
services:
  - type: web
    name: askdrip-v1
    runtime: python
    healthCheckPath: /api/v1/health

    buildCommand: |
      pip install -r requirements.txt

    startCommand: |
      gunicorn app.main:app \
      -k uvicorn.workers.UvicornWorker \
      -w 1 \
      --timeout 300 \
      -b 0.0.0.0:$PORT
```

### Audit Findings
- **Service Name (`askdrip-v1`):** Preserved existing Render service identifier to avoid accidentally provisioning an orphaned duplicate service unless a separate staging service is explicitly desired in Render Blueprint settings.
- **Worker Count (`-w 1`):** **Required for V2 safety.** `app/agent/confirmations.py`, `app/core/rate_limit.py`, and `app/core/embedding_cache.py` maintain in-memory per-process state. Scaling above `-w 1` without external Redis/DB backing would cause confirmation IDs (`404`) and rate-limit buckets to split across workers.
- **Health Check (`healthCheckPath: /api/v1/health`):** Matches `app/api/v1/routes/health.py` (`GET /api/v1/health`), which returns HTTP `200` with embedding readiness and V2 capability flags (`groq_configured`, `groq_model`, `jwt_auth_configured`, `dripzoid_internal_key_configured`).
- **Startup & Dependency Audit:** `requirements.txt` pins Python 3.12 runtime dependencies (`fastapi==0.135.3`, `uvicorn==0.43.0`, `gunicorn==23.0.0`, `httpx==0.28.1`, `pydantic==2.12.5`, `pydantic-settings==2.14.1`). `app/main.py` initializes `dripzoid_client`, `groq_client`, and embeddings inside ASGI `lifespan`, registers `CORSMiddleware` via `settings.effective_allowed_origins()`, attaches `X-Request-ID` tracing, and exposes a sanitized global `500` handler without debug stack leaks.

---

## 5. Required Staging Environment Variables (Render Dashboard)

Configure the following environment variables on the Render staging web service (**never commit secret values to Git**):

### Required Variables
| Variable | Purpose | Staging Recommendation |
| :--- | :--- | :--- |
| `ENVIRONMENT` | Enables strict startup guards & disables CORS wildcard fallback | `staging` (or `production`) |
| `SECRET_KEY` | AskDrip app secret (startup raises `ValueError` if left default in `staging`/`production`) | High-entropy 32+ char random secret |
| `JWT_SECRET` | HS256 secret shared with Dripzoid backend for verifying customer JWTs | Must match Dripzoid `JWT_SECRET` |
| `GROQ_API_KEY` | Bearer credential for Groq Chat Completions API | Valid Groq API key (`gsk_...`) |
| `GROQ_MODEL` | Active Groq model supporting client-side tool calls | `openai/gpt-oss-120b` |
| `DRIPZOID_API_URL` | Base URL for Dripzoid Commerce API | `https://drz.yuvatejasainadh.me` |
| `ALLOWED_ORIGINS` | JSON array of browser origins permitted with `allow_credentials=True` | Include exact staging + production frontend origins (never `["*"]`) |

### Recommended Operational & V2 Tuning Variables
| Variable | Purpose | Staging Value / Default |
| :--- | :--- | :--- |
| `APP_NAME` | Service display name & OpenAPI title | `AskDrip AI` |
| `APP_VERSION` | API version string (note: local `.env` had legacy `1.0.0` override) | `2.0.0` |
| `GROQ_BASE_URL` | OpenAI-compatible Groq endpoint | `https://api.groq.com/openai/v1` |
| `GROQ_TIMEOUT` | Seconds before Groq request times out | `30.0` |
| `DRIPZOID_TIMEOUT` | Seconds before Dripzoid upstream request times out | `15.0` (or `20.0` if Dripzoid cold-starts are slow) |
| `DRIPZOID_INTERNAL_KEY` | Optional shared internal service key (`X-Internal-Key`) | Leave blank unless Dripzoid V2 internal route fix is deployed |
| `AGENT_MAX_TOOL_ITERATIONS` | Max Groq tool-call turns per chat request (`1..15`) | `5` |
| `AGENT_CONFIRMATION_TTL_SECONDS` | Expiration TTL for write confirmation tokens | `300` |
| `MAX_CONVERSATION_HISTORY` | Stored turn history window fed to Groq | `12` |
| `RATE_LIMIT_REQUESTS` | Max V2 requests per IP window | `60` |
| `RATE_LIMIT_WINDOW_SECONDS` | Sliding rate limit window in seconds | `60` |
| `MAX_PROMPT_LENGTH` | Max user prompt length | `2000` |
| `AWS_AI_BASE_URL` / `AWS_AI_API_KEY` | Legacy V1 `/api/v1/chat` inference upstream | Preserve existing V1 settings if V1 traffic remains active |

---

## 6. Local Automated & Live Read-Only Verification Results

All automated checks below were executed **after the final Phase 3 code edits**:

| Check | Status | Observed Evidence |
| :--- | :--- | :--- |
| Full automated test suite | **PASS** | `.\.venv\Scripts\python.exe -m unittest discover -s tests -v` -> **Ran 98 tests in 18.368s — OK** (`0` failures, `0` skipped) |
| FastAPI OpenAPI schema load | **PASS** | `12` routes loaded (`/`, `/api/v1/chat`, `/api/v1/color-match`, `/api/v1/health`, `/api/v1/outfit`, `/api/v1/recommendation`, `/api/v2/agent/status`, `/api/v2/agent/chat`, `/api/v2/agent/confirm`, `/api/v2/agent/cancel`, `/api/v2/agent/conversations`, `/api/v2/agent/conversations/{conversation_id}`) |
| Hardcoded secret scan | **PASS** | Zero credential leaks in `app/**/*.py` |
| Groq endpoint reachability | **PASS** | `GET https://api.groq.com/openai/v1/models` (no auth) returned **HTTP `401`** — host reachable over HTTPS |
| Dripzoid public catalog connectivity | **PASS** | Initial `6.0s` probe hit `ReadTimeout` (cold start); `25.0s` probe of `GET https://drz.yuvatejasainadh.me/api/products?limit=1` returned **HTTP `200`** (`1476` bytes). Live `DripzoidClient.search_products` + tool `_run_search_products(query="shirt", limit=2)` returned `status: "success"`, `count: 2`, and parsed live catalog fields (`id`, `name`, `category`, `price`, `stock`, `totalStock`). |
| Render staging deployment | **BLOCKED** | `render` CLI not installed; no Render dashboard credentials; `https://askdrip-v1.onrender.com/` returned HTTP `404`. |
| Live Groq tool-calling inference | **BLOCKED** | Missing `GROQ_API_KEY` in local `.env` and staging environment not deployed. |
| Live customer JWT auth validation | **BLOCKED** | Missing `JWT_SECRET` matching Dripzoid and no live customer JWT supplied. |
| Live authenticated cart/wishlist/order & confirmation flows | **NOT TESTED** | Blocked pending live staging deployment + valid customer JWT (and zero mutations performed against production Dripzoid data). |

### Cold-Start / Timeout Note Observed Live
The first HTTP GET probe to `https://drz.yuvatejasainadh.me/api/products?limit=1` with a `6.0s` timeout raised `ReadTimeout`, whereas retrying with `25.0s` (and subsequent `15.0s` `DripzoidClient` search calls) succeeded with HTTP `200`. Keep `DRIPZOID_TIMEOUT` at `15.0` or raise to `20.0` in staging if Dripzoid sleeps on idle.

---

## 7. Upstream Dripzoid Dependencies & Known Integration Caveats

Per `DRIPZOID_ASKDRIP_INTEGRATION_AUDIT.md` (read-only audit; `C:\MyProjects\Dripzoid-Backend-V2-main` was NOT modified):
- **Internal key mismatch in legacy Dripzoid routes:** AskDrip routes customer cart, wishlist, and order operations primarily using the verified **customer JWT (`Authorization: Bearer <token>`)** forwarded directly to Dripzoid, rather than relying on unpatched Dripzoid internal-key endpoints.
- **Upstream `GET /api/cart` behavior:** Upstream Dripzoid `getCart` invokes `validateUserCart()`, which can mutate stale cart entries during reads. AskDrip surfaces normalized cart items without altering Dripzoid code.
- **No direct checkout/payment mutation:** AskDrip prepares `checkout_handoff_url` after user confirmation via `POST /api/v2/agent/confirm`; actual checkout and Razorpay payment remain strictly inside Dripzoid frontend/backend.

---

## 8. Step-by-Step Staging Deployment Procedure (For Render Dashboard)

1. **Commit & Push AskDrip V2 Repository:**
   - Review `git status` and diff in `C:\MyProjects\AskDrip-Backend-V2` (ensure `.env` is NOT staged).
   - Commit V2 code + Phase 3 config updates and push to the Render-connected Git branch.
2. **Configure Render Service (`askdrip-v1` or dedicated staging service):**
   - Verify Build Command: `pip install -r requirements.txt`
   - Verify Start Command: `gunicorn app.main:app -k uvicorn.workers.UvicornWorker -w 1 --timeout 300 -b 0.0.0.0:$PORT`
   - Verify Health Check Path: `/api/v1/health`
   - Set all Environment Variables listed in Section 5 (`ENVIRONMENT`, `SECRET_KEY`, `JWT_SECRET`, `GROQ_API_KEY`, `GROQ_MODEL=openai/gpt-oss-120b`, `DRIPZOID_API_URL`, `ALLOWED_ORIGINS`, `APP_VERSION=2.0.0`).
3. **Trigger Manual Deploy & Verify Post-Deploy Smoke Checks:**
   - `GET https://<staging-host>/api/v1/health` -> verify `version: "2.0.0"`, `capabilities.groq_configured: true`, `capabilities.groq_model: "openai/gpt-oss-120b"`, `capabilities.jwt_auth_configured: true`.
   - `GET https://<staging-host>/api/v2/agent/status` -> verify all `15` registered tools and `6` confirmation-required tools.
   - Anonymous `POST https://<staging-host>/api/v2/agent/chat` with `{"prompt": "Show me black oversized hoodies under 2000"}` -> verify live Groq tool call (`search_products`) + real catalog response (`authenticated: false`).
   - Authenticated `POST /api/v2/agent/chat` with a staging/test customer Bearer JWT -> verify protected reads (`view_cart`, `view_wishlist`, `get_order_history`) and write proposal (`pending_confirmation`), followed by `POST /api/v2/agent/cancel` (and optional test-account `POST /api/v2/agent/confirm`).

---

## 9. Frontend Integration Readiness Guide (AskDrip V2 APIs)

All V2 endpoints are mounted under `/api/v2/agent`. Send customer authentication as `Authorization: Bearer <dripzoid_jwt>` (or Dripzoid auth cookie) and include `Content-Type: application/json`.

### 9.1 Endpoint Summary

| Endpoint | Method | Auth | Purpose |
| :--- | :--- | :--- | :--- |
| `/api/v1/health` | `GET` | Public | Health + capability flags |
| `/api/v2/agent/status` | `GET` | Public | Agent config, active `groq_model`, tool lists, limits |
| `/api/v2/agent/chat` | `POST` | Optional | Conversational shopping turn (guest search or authenticated account tools) |
| `/api/v2/agent/confirm` | `POST` | **Required** | Execute a staged mutating action from `pending_confirmation` |
| `/api/v2/agent/cancel` | `POST` | **Required** | Cancel a staged `pending_confirmation` |
| `/api/v2/agent/conversations` | `GET` | **Required** | List customer conversations |
| `/api/v2/agent/conversations/{conversation_id}` | `GET` | **Required** | Load conversation message history |

### 9.2 Chat Turn (`POST /api/v2/agent/chat`)

**Request (`AgentChatRequest`):**
```json
{
  "prompt": "Find black oversized hoodies under 2000",
  "conversation_id": "conv_example_123",
  "title": "Hoodie Search"
}
```
- `prompt` (required): `1..MAX_PROMPT_LENGTH` (default `2000`), whitespace-trimmed, non-blank.
- `conversation_id` (optional): reuse value returned in `AgentChatResponse.conversation_id` for multi-turn memory.

**Response (`AgentChatResponse`):**
```json
{
  "success": true,
  "conversation_id": "conv_example_123",
  "response": "Here are 2 black hoodies under ₹2000 from Dripzoid...",
  "intent": "product_search",
  "authenticated": false,
  "products": [
    {
      "id": "prod-example-uuid",
      "name": "Example Oversized Hoodie",
      "price": 1499,
      "category": "hoodies",
      "colors": ["black"],
      "sizes": ["S", "M", "L"],
      "image": "https://cdn.example.com/hoodie.jpg"
    }
  ],
  "tool_results": [
    {
      "tool_name": "search_products",
      "status": "success",
      "summary": "Returned 2 matching products",
      "data": null
    }
  ],
  "pending_confirmation": null,
  "checkout_handoff_url": null,
  "error": null
}
```

### 9.3 Two-Step Confirmation Flow (Cart, Wishlist, Checkout Handoff)

Write operations (`add_to_cart`, `update_cart`, `remove_from_cart`, `add_to_wishlist`, `remove_from_wishlist`, `request_checkout_handoff`) **never execute directly inside `/chat`**. When requested by an authenticated user, `/chat` returns a non-null `pending_confirmation`:

```json
{
  "confirmation_id": "conf_example_token",
  "conversation_id": "conv_example_123",
  "tool_name": "add_to_cart",
  "action_summary": "Add 1x Example Oversized Hoodie (Size L, black) to cart",
  "arguments": {
    "product_id": "prod-example-uuid",
    "quantity": 1,
    "selected_size": "L",
    "selected_color": "black"
  },
  "expected_price": 1499,
  "available_stock": 4,
  "expires_at": 1796191500.0,
  "status": "pending"
}
```

**Frontend UI Action Required:**
1. Render a confirmation card showing `action_summary`, `expected_price`, `available_stock`, and a countdown based on `expires_at`.
2. On user **Confirm**, call `POST /api/v2/agent/confirm`:
   ```json
   {
     "confirmation_id": "conf_example_token",
     "conversation_id": "conv_example_123"
   }
   ```
3. On user **Cancel**, call `POST /api/v2/agent/cancel` with the same body.
4. On `AgentActionResponse`, check `status == "executed"`; if `checkout_handoff_url` is present, open Dripzoid's official checkout route in the app/webview.

### 9.4 Client Error Handling & CORS Notes
- `401 Unauthorized`: Missing, malformed, or expired customer JWT -> refresh Dripzoid login session.
- `409 Conflict` / `410 Gone`: Confirmation already consumed/cancelled (`409`) or expired (`410`) -> ask user to re-trigger the action.
- `422 Unprocessable Entity`: Invalid request body / oversized prompt -> show inline input error.
- `429 Too Many Requests`: AskDrip rate limit or Groq rate limit -> back off cleanly before retry.
- `502` / `503` / `504`: Upstream Dripzoid/Groq outage or missing service configuration -> surface graceful retry message.
- **CORS / Cookies:** Configure `ALLOWED_ORIGINS` with exact client origins; browser clients using cookie auth must send `credentials: 'include'`.

---

## 10. Rollback & Recovery Plan

| Trigger | Action | Recovery Time |
| :--- | :--- | :--- |
| Groq model error after deploy | Override `GROQ_MODEL` env var in Render (e.g., `openai/gpt-oss-20b`) and redeploy | ~2 minutes (no code change) |
| Staging V2 startup / runtime regression | Roll back to previous working deploy in Render Dashboard **Events -> Rollback**, or `git revert` V2 commits | ~2 minutes |
| V1 regression needed while keeping V2 off | Remove V2 router mount in `app/main.py:93` or point clients solely to `/api/v1/*` | ~5 minutes |
