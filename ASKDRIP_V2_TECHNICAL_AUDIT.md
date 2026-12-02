# ASKDRIP V2.0 — COMPREHENSIVE CODEBASE AUDIT & ARCHITECTURE REVIEW

**Project:** AskDrip – AI-Powered Fashion Assistant  
**Organization:** SAI Labs – Sainadh Advanced Intelligence Labs  
**Audit Phase:** Pre-Implementation Technical Audit  
**Repository Audited:** `c:\MyProjects\AskDrip-Backend-V2`  
**Audit Status:** Complete (Read-Only Baseline Established; Zero Source Files Modified)

---

## 1. Executive Summary

### Audit Verdict
AskDrip Backend (`AskDrip-Backend-V2`, internally identifying as `AskDrip AI` `1.0.0`) is a lightweight **FastAPI microservice** acting as an orchestration layer between clients (and/or the Dripzoid frontend), the external **Dripzoid Node/Core backend** (`DRIPZOID_API_URL`, default `https://drz.yuvatejasainadh.me`), and an external **AWS-hosted OpenAI-compatible LLM inference server** (`AWS_AI_BASE_URL`, default `https://ask-ai.yuvatejasainadh.me`).

While the repository has a clean modular directory layout and passes offline syntax/configuration tests, **it is NOT production-ready for AskDrip V2.0** and exhibits significant security, architectural, performance, and fashion-intelligence gaps that contradict the readiness claim in [`reports/ASKDRIP_API_TEST_REPORT.md`](file:///c:/MyProjects/AskDrip-Backend-V2/reports/ASKDRIP_API_TEST_REPORT.md#L211).

### Key Takeaways
1. **Repository Scope Gap (No Frontend Code):** This repository contains **only the Python FastAPI backend**. No frontend codebase (React/Next.js/etc.) exists here; therefore, UI modules could not be directly audited and are documented from the backend API/CORS contract perspective.
2. **Critical Security Exposure:** All 4 AI POST endpoints (`/api/v1/chat`, `/api/v1/outfit`, `/api/v1/color-match`, `/api/v1/recommendation`) are **completely unauthenticated**. Any caller can spoof any `userId` and `conversationId`, injecting messages into arbitrary users' conversations on the Dripzoid backend via AskDrip's privileged `X-Internal-Key`, and abuse upstream LLM/embedding compute without rate limiting.
3. **Blocking Synchronous I/O in Async Routes:** Despite a "Phase C" async migration, `validate_fashion_prompt()`, `retrieve_context()`, and `retrieve_products()` call synchronous `requests.post()` to `/api/embed` inside `async def` FastAPI routes—and `search_products_from_keywords()` uses a blocking `ThreadPoolExecutor`—stalling the single Uvicorn worker (`-w 1`) event loop on every request.
4. **Stateless & Ungrounded AI Pipeline:** `conversationId` is accepted and saved, yet **conversation history is never fetched or passed to the LLM** (`DripzoidService.get_messages()` is unused). Furthermore, **catalog products are never passed into the LLM prompt** (`build_product_context()` and `SYSTEM_PROMPT` are dead code), and `MAX_NEW_TOKENS` defaults to `60`, severely truncating responses.
5. **High-Impact Functional Bugs:** Substring matching in `is_greeting()` causes legitimate 1–3 word fashion prompts containing `"hi"`, `"yo"`, or `"sup"` (e.g., `"white shirt"`, `"black chinos"`) to return a random greeting instead of fashion advice. Duplicate product entries are returned when multiple keywords match the same item, and `/api/v1/health` always reports `knowledge_bases.loaded = true` and `count = 4` even when KB loading fails.

---

## 2. Repository Structure

Every directory and file in `c:\MyProjects\AskDrip-Backend-V2` (excluding `.git/`, `.venv/`, and `__pycache__/`) is documented below:

```text
AskDrip-Backend-V2/
├── .env                          # Local environment file (contains secrets; excluded from report)
├── .env.example                  # Documented environment variable template
├── .gitignore                    # Git exclusions (.env, .venv, caches, logs)
├── render.yaml                   # Render.com web service deployment manifest
├── requirements.txt              # Pinned Python dependencies
├── app/
│   ├── main.py                   # FastAPI app factory, lifespan, CORS, router mounting, GET /
│   ├── api/
│   │   └── v1/
│   │       └── routes/
│   │           ├── chat.py       # POST /api/v1/chat
│   │           ├── color.py      # POST /api/v1/color-match
│   │           ├── health.py     # GET /api/v1/health
│   │           ├── outfit.py     # POST /api/v1/outfit
│   │           └── recommendation.py # POST /api/v1/recommendation
│   ├── core/
│   │   ├── config.py             # Pydantic BaseSettings & environment validator
│   │   ├── embedding_cache.py    # Process-local in-memory vector & product cache singleton
│   │   └── prompts.py            # Unused SYSTEM_PROMPT definition
│   ├── data/
│   │   ├── color_rag.txt         # Static source corpus for color pairing rules (59 lines)
│   │   ├── fashion_knowledge.txt # Static source corpus for general fashion facts (426 lines)
│   │   ├── outfit_rag.txt        # Static source corpus for outfit pairings (252 lines)
│   │   └── recommendation_rag.txt# Static source corpus for Dripzoid styling rules (277 lines)
│   ├── schemas/
│   │   ├── chat.py               # ChatRequest & unused ChatResponse Pydantic models
│   │   └── common.py             # PromptRequest & unused ApiResponse / HealthResponse models
│   ├── services/
│   │   ├── ai_service.py         # OpenAI-compatible /v1/chat/completions HTTP client + redundant guard
│   │   ├── assistant_service.py  # Post-LLM keyword extraction & concurrent product search
│   │   ├── chat_service.py       # /chat RAG orchestration
│   │   ├── color_service.py      # /color-match RAG orchestration
│   │   ├── dripzoid_service.py   # Async httpx client for Dripzoid conversation/message APIs
│   │   ├── embedding_service.py  # Sync requests client for Dripzoid POST /api/embed
│   │   ├── greeting_service.py   # Greeting detector & randomized response list
│   │   ├── guard_service.py      # Embedding similarity threshold domain guard
│   │   ├── kb_embedding_service.py # Startup fetcher for GET /api/vectors/kb
│   │   ├── message_service.py    # Thin wrapper delegating to DripzoidService.save_message
│   │   ├── outfit_service.py     # /outfit RAG orchestration
│   │   ├── product_embedding_service.py # Startup fetcher for GET /api/vectors/products
│   │   ├── product_service.py    # retrieve_products() + unused build_product_context()
│   │   ├── rag_service.py        # KB vector similarity retrieval
│   │   ├── recommendation_service.py # /recommendation RAG orchestration
│   │   └── semantic_search_service.py # NumPy matrix dot-product search over cached vectors
│   ├── startup/
│   │   └── load_embeddings.py    # Lifespan startup initializer calling KB + product loaders
│   └── utils/
│       └── response.py           # success_response() & error_response() dict envelope helpers
├── reports/                      # Untracked V1 test report & Postman collection
│   ├── ASKDRIP_API_TEST_REPORT.md
│   └── ASKDRIP_Postman_Collection.json
└── tests/                        # Offline mocked unit, syntax, config, and ASGI E2E tests
    ├── __init__.py
    ├── test_async_pipeline.py
    ├── test_dripzoid_services.py
    ├── test_syntax_and_call_graph.py
    └── e2e/
        ├── __init__.py
        ├── test_chat_e2e.py
        ├── test_color_match_e2e.py
        ├── test_configuration.py
        ├── test_endpoint_matrix.py
        ├── test_health_e2e.py
        ├── test_outfit_e2e.py
        └── test_recommendation_e2e.py
```

### Key Architectural Roles
- **Entry Point:** [`app/main.py`](file:///c:/MyProjects/AskDrip-Backend-V2/app/main.py) (`app` FastAPI instance; started in production via `gunicorn app.main:app -k uvicorn.workers.UvicornWorker` per [`render.yaml`](file:///c:/MyProjects/AskDrip-Backend-V2/render.yaml#L9-L14)).
- **Core Modules:** [`app/core/config.py`](file:///c:/MyProjects/AskDrip-Backend-V2/app/core/config.py), [`app/core/embedding_cache.py`](file:///c:/MyProjects/AskDrip-Backend-V2/app/core/embedding_cache.py), [`app/startup/load_embeddings.py`](file:///c:/MyProjects/AskDrip-Backend-V2/app/startup/load_embeddings.py).
- **API Routes:** [`app/api/v1/routes/`](file:///c:/MyProjects/AskDrip-Backend-V2/app/api/v1/routes/chat.py) (5 routers mounted under `/api/v1`).
- **Business & AI Services:** [`app/services/`](file:///c:/MyProjects/AskDrip-Backend-V2/app/services/assistant_service.py) (16 modules handling guards, RAG, LLM HTTP calls, product keyword extraction, and Dripzoid persistence).
- **Static Data Files:** [`app/data/*.txt`](file:///c:/MyProjects/AskDrip-Backend-V2/app/data/fashion_knowledge.txt) — **Note:** These `.txt` files are **never read at runtime** by any Python module; they appear to be source corpora pre-embedded externally into the Dripzoid vector store (`/api/vectors/kb`).

---

## 3. Technology Stack

| Layer | Technology / Package | Version (from `requirements.txt` / `.venv`) | Usage Status in Codebase |
|---|---|---|---|
| **Language** | Python | `3.12.0` (observed in `.venv` paths/tracebacks) | Active (not pinned in `render.yaml`) |
| **Web Framework** | FastAPI / Starlette | `0.135.3` / `1.7.0` | Active |
| **ASGI Server** | Uvicorn + Gunicorn | `0.43.0` + `23.0.0` | Active (Render single-worker) |
| **Validation / Settings** | Pydantic + `pydantic-settings` | `2.12.5` + `2.14.1` | Active |
| **Config Loading** | `python-dotenv` | `1.2.2` | Active (`load_dotenv()` in `app/main.py`) |
| **Async HTTP Client** | `httpx` | `0.28.1` | Active (LLM inference & Dripzoid messages) |
| **Sync HTTP Client** | `requests` | `2.32.4` | Active (startup vector fetch & runtime `/api/embed`) |
| **Vector Math** | `numpy` | `2.3.1` | Active (`@` dot-product similarity) |
| **ML Library** | `scikit-learn` | `1.8.0` | **Unused** (listed in `requirements.txt`, never imported) |
| **Form Parsing** | `python-multipart` | `0.0.22` | **Unused** (listed in `requirements.txt`, no form/upload routes) |
| **Database** | None locally (`DATABASE_URL` unused) | N/A | Delegated via HTTP to Dripzoid backend |
| **Authentication** | None on inbound routes | N/A | Outbound headers only (`X-Internal-Key`, `Bearer`) |
| **AI Inference** | External OpenAI-compatible server (`llama.cpp`) | `local-model` (`Qwen2.5-0.5B-Instruct-Q4_K_M.gguf` / `SmolLM-135M-Instruct` in config) | Cloud HTTP (`https://ask-ai.yuvatejasainadh.me/v1/chat/completions`) |
| **Testing** | Python stdlib `unittest` + `httpx.ASGITransport` | Stdlib | Active (63 mocked tests; no `pytest`/`coverage`/`ruff`/`mypy`) |

---

## 4. Frontend Audit

### Repository Gap Statement
Per Strict Rule 8 & 9, **no frontend source code exists in `c:\MyProjects\AskDrip-Backend-V2`**. The production frontend referenced (`https://dripzoid.yuvatejasainadh.me`) is maintained outside this repository. Consequently, UI component trees, client-side routing, state management, form validation, image rendering, chat/recommendation/color/outfit UI components, and client-side accessibility cannot be directly inspected here.

### Backend-to-Frontend Integration Contract Assessment
Inspecting the backend API surface reveals several critical integration defects that directly break or degrade any consuming frontend:

1. **Invalid / Insecure CORS Configuration ([`app/main.py#L57-L64`](file:///c:/MyProjects/AskDrip-Backend-V2/app/main.py#L57-L64)):**
   `CORSMiddleware` configures `allow_origins=settings.ALLOWED_ORIGINS` (default `["*"]` in [`config.py#L46`](file:///c:/MyProjects/AskDrip-Backend-V2/app/core/config.py#L46), `.env.example`, and `.env`) alongside `allow_credentials=True`. Under the Fetch/CORS specification, browsers block credentialed responses when `Access-Control-Allow-Origin: *` is returned, while wildcard `*` permits arbitrary third-party origins to invoke all endpoints.
2. **Route Path Discrepancy (`color-match` vs `color`):**
   Color intelligence is mounted at `POST /api/v1/color-match` ([`app/api/v1/routes/color.py#L24-L31`](file:///c:/MyProjects/AskDrip-Backend-V2/app/api/v1/routes/color.py#L24-L31)), whereas internal KB routing uses `"/color"` ([`embedding_cache.py#L14`](file:///c:/MyProjects/AskDrip-Backend-V2/app/core/embedding_cache.py#L14), [`color_service.py#L57`](file:///c:/MyProjects/AskDrip-Backend-V2/app/services/color_service.py#L57)). Frontend clients expecting `/api/v1/color` will receive `404 Not Found`.
3. **Envelope `route` Field Trailing-Slash Mismatch:**
   Routes are registered without trailing slashes (`prefix="/chat"` + `@router.post("")` -> `/api/v1/chat`), yet `success_response()` and `error_response()` return `"route": "/api/v1/chat/"` (with trailing slash). If a frontend constructs links/retries from `data.route`, FastAPI issues `307 Temporary Redirect` (which can drop POST bodies or fail CORS preflight on some clients).
4. **Misleading HTTP `200 OK` on Errors & AI Failures:**
   - Route `except Exception` blocks return `error_response(...)` with **HTTP `200 OK`** and `"success": false` ([`chat.py#L111-L114`](file:///c:/MyProjects/AskDrip-Backend-V2/app/api/v1/routes/chat.py#L111-L114)).
   - Upstream AI timeouts (`httpx.TimeoutException`), HTTP 500/401 errors, and connection errors are swallowed in [`ai_service.py#L112-L127`](file:///c:/MyProjects/AskDrip-Backend-V2/app/services/ai_service.py#L112-L127) and returned as plain strings inside `"success": true` HTTP `200 OK` responses—and **saved to conversation history as valid assistant messages**!
5. **No Streaming (SSE / WebSocket) or Rich UI Payloads:**
   All endpoints block until full LLM generation + keyword product search + 2 DB message saves complete, returning unstructured plain-text `response` strings and raw cached product dicts. There is no markdown/structured outfit schema, no color hex/swatch structure, and no image upload/vision support.

---

## 5. Backend Audit

### Endpoint Inventory

| Endpoint | Method | Purpose | Request Schema | Response Schema | Auth | Dependencies | Status |
|---|---|---|---|---|---|---|---|
| `/` | `GET` | Root liveness banner | None | `{"message": "AskDrip SDK Running"}` | None | None | **Working** |
| `/api/v1/health` | `GET` | Service & vector cache status | None | `ApiResponse`-like dict (`status`, `service`, `version`, `product_vectors`, `knowledge_bases`) | None | `EmbeddingCache` | **Partial (Buggy)** |
| `/api/v1/chat` | `POST` | General fashion chat + product search | `ChatRequest` (`userId`, `conversationId`, `prompt`) | `ApiResponse`-like dict (`conversationId`, `prompt`, `response`, `products`) | None | `DripzoidService`, `guard_service`, `rag_service`, `ai_service`, `assistant_service` | **Partial / Degraded** |
| `/api/v1/outfit` | `POST` | Outfit recommendation + product search | `PromptRequest` (`userId`, `conversationId`, `prompt`) | Same as above | None | Same as above (`/outfit` KB) | **Partial / Degraded** |
| `/api/v1/color-match` | `POST` | Color pairing advice + product search | `PromptRequest` (`userId`, `conversationId`, `prompt`) | Same as above | None | Same as above (`/color` KB) | **Partial / Degraded** |
| `/api/v1/recommendation` | `POST` | Product styling recommendations | `PromptRequest` (`userId`, `conversationId`, `prompt`) | Same as above | None | Same as above (`/recommendation` KB) | **Partial / Degraded** |

### Architecture & Implementation Evaluation
- **App Initialization ([`app/main.py`](file:///c:/MyProjects/AskDrip-Backend-V2/app/main.py)):** Uses FastAPI `lifespan` to synchronously call `initialize_embeddings()`. Hardcodes `title="AskDrip AI"`, `version="1.0.0"`, and `prefix="/api/v1"` instead of reading `settings.APP_NAME`, `settings.APP_VERSION`, and `settings.API_V1_PREFIX`.
- **Schemas & Validation ([`app/schemas/`](file:///c:/MyProjects/AskDrip-Backend-V2/app/schemas/common.py)):**
  - `ChatRequest` and `PromptRequest` have identical fields (`userId: str`, `conversationId: str`, `prompt: str`) with **zero `Field(...)` constraints** (`min_length`, `max_length`, whitespace stripping). Empty `""` or multi-megabyte prompts pass validation.
  - `ChatResponse`, `ApiResponse`, and `HealthResponse` are defined in schemas but **never referenced** in any route (`response_model` is omitted everywhere).
- **Route Duplication:** [`chat.py`](file:///c:/MyProjects/AskDrip-Backend-V2/app/api/v1/routes/chat.py), [`outfit.py`](file:///c:/MyProjects/AskDrip-Backend-V2/app/api/v1/routes/outfit.py), [`color.py`](file:///c:/MyProjects/AskDrip-Backend-V2/app/api/v1/routes/color.py), and [`recommendation.py`](file:///c:/MyProjects/AskDrip-Backend-V2/app/api/v1/routes/recommendation.py) duplicate the exact same 70-line `save_message(user) -> generate_*_response -> save_message(assistant) -> success_response / error_response` flow.
- **Service Duplication:** [`chat_service.py`](file:///c:/MyProjects/AskDrip-Backend-V2/app/services/chat_service.py), [`outfit_service.py`](file:///c:/MyProjects/AskDrip-Backend-V2/app/services/outfit_service.py), [`color_service.py`](file:///c:/MyProjects/AskDrip-Backend-V2/app/services/color_service.py), and [`recommendation_service.py`](file:///c:/MyProjects/AskDrip-Backend-V2/app/services/recommendation_service.py) duplicate the exact same greeting -> guard -> RAG -> `generate_assistant_response` flow, differing only in KB route key and prompt template.
- **Exception Handling & Logging:**
  - `color.py` prints `traceback.print_exc()` and returns `message=repr(e)` to clients; other routes return `message=str(e)`.
  - `print()` statements are scattered across 8+ modules (`main.py`, routes, `assistant_service.py`, `guard_service.py`, `rag_service.py`, `recommendation_service.py`, `kb_embedding_service.py`, `product_embedding_service.py`) instead of structured `logging`.
- **Rate Limiting & Middleware:** No rate limiting, request ID correlation, security headers, or timeout middleware exist.

---

## 6. AI Engine Audit

### Inference Architecture Classification
- **Deployment Model:** **Cloud-based** external HTTP inference (`POST {AWS_AI_BASE_URL}/v1/chat/completions`, commented in [`ai_service.py#L20-L21`](file:///c:/MyProjects/AskDrip-Backend-V2/app/services/ai_service.py#L20-L21) as an AWS-hosted `llama.cpp` server).
- **Execution Mode:** **Asynchronous** HTTP call via `httpx.AsyncClient` for LLM inference, **but preceded and followed by synchronous blocking `requests.post()` HTTP calls** for embeddings (`guard_service`, `rag_service`, `assistant_service` -> `product_service` -> `embedding_service`).
- **Statefulness:** **Completely stateless.** Only a 2-message list (`system` + current `user`) is sent per completion (`ai_service.py#L60-L69`).
- **Initialization:** Shared configuration via `settings` singleton; however, `httpx.AsyncClient` is instantiated fresh on every call rather than shared across requests.

### Deep Technical Evaluation
1. **Redundant Double Guard & Triple Embedding Bug:**
   - Each feature service (`chat_service`, `outfit_service`, `color_service`, `recommendation_service`) runs `is_greeting(prompt)` and `validate_fashion_prompt(prompt)` (HTTP call #1 to `/api/embed`).
   - Then `retrieve_context(query=prompt, ...)` embeds the exact same `prompt` again (HTTP call #2 to `/api/embed`).
   - Then `generate_assistant_response` passes `enhanced_prompt` (a multi-line template containing RAG knowledge + user question) into `generate_ai_response(prompt_for_ai)`.
   - Inside [`ai_service.py#L28-L34`](file:///c:/MyProjects/AskDrip-Backend-V2/app/services/ai_service.py#L28-L34), `is_greeting(enhanced_prompt)` and `validate_fashion_prompt(enhanced_prompt)` are executed **a second time**—triggering HTTP call #3 to `/api/embed` on the entire RAG prompt template!
2. **Broken Guard Fallback on Empty KB Cache ([`guard_service.py#L35-L69`](file:///c:/MyProjects/AskDrip-Backend-V2/app/services/guard_service.py#L35-L69)):**
   `validate_fashion_prompt` accesses `cache.kb_vectors["/chat"]["matrix"]`. Because `EmbeddingCache` initializes `"/chat": []` (a `list`), if `load_kb_vectors()` failed or was skipped (e.g., during tests or partial startup), indexing `route_data["matrix"]` raises `TypeError`, caught by `except Exception`, returning `False`—blocking all prompts.
3. **Unused Prompt Assets & Product Grounding Failure:**
   - [`app/core/prompts.py`](file:///c:/MyProjects/AskDrip-Backend-V2/app/core/prompts.py) defines a 42-line `SYSTEM_PROMPT` instructing the model to *"Recommend only products from the provided catalog"* and *"Never invent products"*. It is **never imported**.
   - [`ai_service.py#L63`](file:///c:/MyProjects/AskDrip-Backend-V2/app/services/ai_service.py#L63) replaces it with a single sentence: `"You are AskDrip, the official AI fashion assistant of Dripzoid."`.
   - [`product_service.py#L27-L61`](file:///c:/MyProjects/AskDrip-Backend-V2/app/services/product_service.py#L27-L61) defines `build_product_context(products)` to format products for an LLM prompt, but it is **never called**. As a result, the LLM generates advice **blind to the Dripzoid catalog**, and `assistant_service.py` only searches products *after* the LLM has already answered!
4. **Severe Token Budget Constraint:**
   `MAX_NEW_TOKENS` defaults to `60` ([`config.py#L34`](file:///c:/MyProjects/AskDrip-Backend-V2/app/core/config.py#L34), `.env.example#L31`), and `.env` configures a 2-digit value (`< 100`). For multi-piece outfits or explanations, 60 tokens causes premature mid-sentence truncation.
5. **Retry, Fallback, and Timeout Behavior:**
   - `AWS_AI_TIMEOUT=30.0`, `connect=10.0`.
   - **Zero retries** or exponential backoff on transient 502/503/network errors; **zero circuit breaker**; **zero fallback provider** (`OLLAMA_BASE_URL`, `HF_TOKEN`, and `MODEL_NAME` are dead legacy config fields).
6. **Future Model Replacement Readiness:**
   Because `ai_service.py` speaks standard OpenAI `/v1/chat/completions`, swapping the remote LLM endpoint/model via `AWS_AI_BASE_URL`, `AWS_AI_MODEL_NAME`, and `AWS_AI_API_KEY` is straightforward. However, **clean replacement without code changes is hindered** because: (a) prompt templates are completion-style (`"Answer:"`, `"Outfit Recommendation:"`) tuned for tiny `0.135B–0.5B` models and crammed into the `user` message; (b) `ai_service.py` couples transport with greeting/guard business logic; and (c) embedding generation is hard-coupled to Dripzoid's `/api/embed` endpoint rather than a pluggable `EmbeddingProvider` interface.

---

## 7. Fashion Intelligence Audit

| Capability | Classification | What Actually Happens in Code | Key Gaps vs Production Requirements |
|---|---|---|---|
| **A. AI Fashion Chat** (`/api/v1/chat`) | **Partially Implemented** | Greeting check -> `/chat` KB domain guard -> top-3 KB retrieval -> OpenAI completion -> keyword regex extraction -> post-hoc product vector search -> save messages | Zero conversation history/multi-turn memory; `"hi"`/`"yo"`/`"sup"` substring bug breaks short queries like `"white shirt"`; `MAX_NEW_TOKENS=60`; LLM unaware of catalog products |
| **B. Fashion Recommendations** (`/api/v1/recommendation`) | **Partially Implemented** | Same pipeline using `/recommendation` KB (`recommendation_rag.txt`) | Ignores `userId` (no user profile, gender, size, purchase history, or style preferences); drops price/color/brand filters during keyword search; **duplicate products** returned across keywords; no ranking beyond raw dot product |
| **C. Color Intelligence** (`/api/v1/color-match`) | **Partially / Minimally Implemented** | Same pipeline using `/color` KB (`color_rag.txt`: static `"<Color> pairs well with ..."` sentences) | Route is `/api/v1/color-match` (not `/color`); **zero skin-tone/undertone logic**; **zero hex/palette structured output**; **product search ignores color attributes** (e.g., `"olive cargos"` searches `"cargo"` and returns any color); no image/color-picker input |
| **D. Outfit Intelligence** (`/api/v1/outfit`) | **Partially Implemented** | Same pipeline using `/outfit` KB (`outfit_rag.txt`) | No structured outfit slots (top + bottom + footwear + outerwear); no cross-item color/gender/occasion/season compatibility validation; `KEYWORD_MAP` omits key categories (skirts, caps, bags, belts, sunglasses, loafers, sandals); `build_product_context` unused |

### Critical Fashion Logic Defects
- **Greeting Substring False Positive ([`greeting_service.py#L60-L63`](file:///c:/MyProjects/AskDrip-Backend-V2/app/services/greeting_service.py#L60-L63)):**
  ```python
  if len(prompt.split()) <= 3:
      for greeting in GREETINGS:
          if greeting in prompt:
              return True
  ```
  Because `"hi"`, `"yo"`, and `"sup"` are in `GREETINGS`, prompts such as `"white shirt"`, `"black chinos"`, `"which hoodie"`, `"high waist jeans"`, or `"rayon kurti"` (`<= 3` words containing `"hi"` or `"yo"`) bypass AI completely and return `"👋 Hey! I'm AskDrip..."`.
- **Static Keyword Bottleneck ([`assistant_service.py#L19-L209`](file:///c:/MyProjects/AskDrip-Backend-V2/app/services/assistant_service.py#L19-L209)):**
  Product search does **not** embed the user's descriptive query (e.g., `"oversized black hoodie under 1500 for winter"`). It maps regex matches to ~30 canonical words (e.g., `"oversized tshirt"`, `"cargo"`, `"hoodie"`), discarding color, price, occasion, fabric, and gender modifiers.
- **Duplicate Product Results ([`assistant_service.py#L223-L271`](file:///c:/MyProjects/AskDrip-Backend-V2/app/services/assistant_service.py#L223-L271)):**
  Results from multiple keyword searches are extended into `all_products` without deduplication by `product_id` or `name`.
- **Unnormalized Embedding Assumption ([`semantic_search_service.py#L15-L43`](file:///c:/MyProjects/AskDrip-Backend-V2/app/services/semantic_search_service.py#L15-L43)):**
  Similarity uses raw dot product (`matrix @ query_embedding`) and computes `semanticDistance = 1.0 - score`. If upstream embeddings from `/api/embed` are not L2-normalized unit vectors, scores are distorted and `MIN_SCORE = 0.35` / `FASHION_THRESHOLD = 0.50` behave unpredictably.

---

## 8. Database & Data Flow Audit

### Storage Architecture
- **No Local Database Driver:** Although `DATABASE_URL` exists in [`config.py#L26`](file:///c:/MyProjects/AskDrip-Backend-V2/app/core/config.py#L26) and is populated in `.env`, **no database client (`psycopg`, `asyncpg`, `sqlalchemy`, `pymongo`, `pgvector`) is installed in `requirements.txt` or used in `app/`**.
- **Externalized Persistence (Dripzoid Backend):**
  - **Vector Ingestion (Startup):** `GET {DRIPZOID_API_URL}/api/vectors/kb` and `GET {DRIPZOID_API_URL}/api/vectors/products` (`timeout=120s`, unauthenticated).
  - **Runtime Embeddings:** `POST {DRIPZOID_API_URL}/api/embed` (`timeout=30s`, unauthenticated).
  - **Chat Persistence:** `POST {DRIPZOID_API_URL}/api/v1/askdrip/messages` (`headers: X-Internal-Key, X-User-Id`).
  - **Implemented but Unused Dripzoid Endpoints:** `POST /api/v1/askdrip/conversations` and `GET /api/v1/askdrip/conversations/{id}/messages`.

### Data Flow Issues & Risks
1. **Stale In-Memory Catalog & KB Cache:** Loaded once at startup in `lifespan`. Any product additions, price changes, or stock updates in Dripzoid remain invisible until the server restarts.
2. **Startup Crash on Empty/Malformed Vectors:**
   - If `/api/vectors/products` returns `[]`, `cache.product_matrix` becomes a 1D empty NumPy array (`shape=(0,)`), causing `cache.product_matrix @ query_embedding` in [`semantic_search_service.py#L40-L43`](file:///c:/MyProjects/AskDrip-Backend-V2/app/services/semantic_search_service.py#L40-L43) to crash with `ValueError`.
   - If `/api/vectors/kb` returns any `route` not in `{"/chat", "/recommendation", "/color", "/outfit"}`, [`kb_embedding_service.py#L29`](file:///c:/MyProjects/AskDrip-Backend-V2/app/services/kb_embedding_service.py#L29) raises `KeyError` and aborts application startup.
3. **Orphaned & Polluted Conversation Records:**
   Because `save_message(role="user")` commits before AI inference, if AI fails with an exception or `save_message(role="assistant")` fails, the conversation has an unanswered user message. Worse, if AI times out or returns HTTP 500, `ai_service.py` returns an error string (`"Sorry, AskDrip AI is currently unavailable..."`), and the route **persists that error string as an assistant message** in the user's Dripzoid chat history!
4. **No Query Embedding Cache:** Static keywords (`"hoodie"`, `"cargo"`, `"jeans"`, `"sneakers"`) are re-embedded over HTTP on every single request.

---

## 9. Security Audit

| Severity | Finding | Location | Details |
|---|---|---|---|
| **CRITICAL** | **Zero Authentication on Public APIs + User/Conversation Spoofing (IDOR)** | [`chat.py#L31-L52`](file:///c:/MyProjects/AskDrip-Backend-V2/app/api/v1/routes/chat.py#L31-L52), [`outfit.py`](file:///c:/MyProjects/AskDrip-Backend-V2/app/api/v1/routes/outfit.py), [`color.py`](file:///c:/MyProjects/AskDrip-Backend-V2/app/api/v1/routes/color.py), [`recommendation.py`](file:///c:/MyProjects/AskDrip-Backend-V2/app/api/v1/routes/recommendation.py) | Endpoints accept arbitrary `userId` and `conversationId` without JWT/session/HMAC verification and forward `X-User-Id: data.userId` alongside the privileged `X-Internal-Key` to Dripzoid. Any attacker can write messages into arbitrary users' chats. |
| **CRITICAL** | **Wildcard CORS with Credentials Enabled** | [`app/main.py#L57-L64`](file:///c:/MyProjects/AskDrip-Backend-V2/app/main.py#L57-L64), [`config.py#L46`](file:///c:/MyProjects/AskDrip-Backend-V2/app/core/config.py#L46) | `ALLOWED_ORIGINS=["*"]` with `allow_credentials=True` allows cross-origin requests from any site and breaks CORS credential rules. |
| **HIGH** | **Unbounded Compute Abuse / Missing Rate Limiting & Input Caps** | All POST routes & [`schemas/`](file:///c:/MyProjects/AskDrip-Backend-V2/app/schemas/common.py) | No rate limiting, no `max_length` on `prompt`/`userId`/`conversationId`. Attackers can flood `/api/embed` and `ask-ai` LLM endpoints. |
| **HIGH** | **Prompt Injection via Unescaped User Input** | [`chat_service.py#L68-L88`](file:///c:/MyProjects/AskDrip-Backend-V2/app/services/chat_service.py#L68-L88), `outfit_service.py`, `color_service.py`, `recommendation_service.py`, [`ai_service.py#L60-L69`](file:///c:/MyProjects/AskDrip-Backend-V2/app/services/ai_service.py#L60-L69) | Raw `{prompt}` is interpolated directly into the `user` prompt template after a weak 1-line `system` prompt, enabling instruction override. |
| **HIGH** | **Error & Exception Information Leakage** | [`color.py#L97-L103`](file:///c:/MyProjects/AskDrip-Backend-V2/app/api/v1/routes/color.py#L97-L103), `chat.py`, `outfit.py`, `recommendation.py` | Unhandled exceptions return `repr(e)` / `str(e)` directly in JSON responses (exposing internal Dripzoid URLs and exception types). `color.py` also dumps full stack traces. |
| **MEDIUM** | **Unused `SECRET_KEY` + Unvalidated Internal/AI Keys in Production** | [`config.py#L57-L71`](file:///c:/MyProjects/AskDrip-Backend-V2/app/core/config.py#L57-L71), [`dripzoid_service.py#L16-L21`](file:///c:/MyProjects/AskDrip-Backend-V2/app/services/dripzoid_service.py#L16-L21) | `validate_environment_settings()` checks `SECRET_KEY` (which is never used), yet allows `DRIPZOID_INTERNAL_KEY=None` (causing `httpx` `TypeError` on `X-Internal-Key: None`) and `AWS_AI_API_KEY=None` in `production`. |
| **MEDIUM** | **Unauthenticated Outbound Vector/Embed Requests & PII Console Logging** | [`embedding_service.py`](file:///c:/MyProjects/AskDrip-Backend-V2/app/services/embedding_service.py), [`assistant_service.py#L347-L351`](file:///c:/MyProjects/AskDrip-Backend-V2/app/services/assistant_service.py#L347-L351), [`guard_service.py#L53-L55`](file:///c:/MyProjects/AskDrip-Backend-V2/app/services/guard_service.py#L53-L55) | No auth headers sent to `/api/embed` or `/api/vectors/*`; raw user prompts and AI outputs are printed to stdout. |
| **LOW** | **Stale Legacy Credentials in `.env`** | `.env` / [`config.py#L26-L49`](file:///c:/MyProjects/AskDrip-Backend-V2/app/core/config.py#L26-L49) | Unused `DATABASE_URL` and `HF_TOKEN` remain configured in `.env`, widening secret-leakage blast radius. |

*(Note: Per Strict Rule 7, no secret values or credential contents from `.env` are exposed in this report.)*

---

## 10. Performance & Scalability Audit

1. **Event Loop Blocking in Async Handlers (`requests` + `ThreadPoolExecutor`):**
   - `chat`, `outfit`, `color_match`, and `recommendation` are `async def` routes, yet `validate_fashion_prompt()`, `retrieve_context()`, and `retrieve_products()` call **blocking synchronous `requests.post()`** ([`embedding_service.py#L10-L16`](file:///c:/MyProjects/AskDrip-Backend-V2/app/services/embedding_service.py#L10-L16)).
   - [`assistant_service.py#L225-L256`](file:///c:/MyProjects/AskDrip-Backend-V2/app/services/assistant_service.py#L225-L256) creates a new `ThreadPoolExecutor` per request and blocks the event loop iterating `as_completed(future_map)`. Under concurrent load on Render's single worker (`-w 1`), one slow `/api/embed` call stalls **all** incoming requests.
2. **Excessive Serial Network Round-Trips per Request (7+ HTTP Calls):**
   A single `/chat` request currently executes:
   1. `POST /api/v1/askdrip/messages` (save user msg) — new `httpx.AsyncClient`
   2. `POST /api/embed` (guard check) — new `requests` TCP+TLS session
   3. `POST /api/embed` (RAG context) — new `requests` TCP+TLS session
   4. `POST /api/embed` (duplicate guard in `ai_service.py`) — new `requests` TCP+TLS session
   5. `POST /v1/chat/completions` (LLM) — new `httpx.AsyncClient`
   6. `K x POST /api/embed` (one per extracted keyword) — new `requests` TCP+TLS sessions
   7. `POST /api/v1/askdrip/messages` (save assistant msg) — new `httpx.AsyncClient`
3. **Zero HTTP Connection Pooling:**
   Every `httpx.AsyncClient()` instantiation reloads the TLS CA store and opens a new TCP/TLS socket; every `requests.post()` opens a new connection without a shared `requests.Session` or `httpx.AsyncClient`.
4. **Zero Embedding Caching:**
   Neither user prompts nor the ~40 static canonical keywords in `KEYWORD_MAP` are cached (`functools.lru_cache` / TTL cache / Redis).
5. **Horizontal Scaling Limitation:**
   `EmbeddingCache` is process-local RAM. Increasing `-w` > 1 in Gunicorn or scaling out across instances duplicates vector memory per process and leads to cache skew across instances.

---

## 11. Deployment & Infrastructure Audit

### Deployment Topology (Verified from Repository Config)
- **AskDrip Backend:** Deployed on Render as web service `askdrip-v1` ([`render.yaml`](file:///c:/MyProjects/AskDrip-Backend-V2/render.yaml)) — reference URL `https://askdrip-backend.onrender.com`.
  - Build: `pip install -r requirements.txt`
  - Start: `gunicorn app.main:app -k uvicorn.workers.UvicornWorker -w 1 --timeout 300 -b 0.0.0.0:$PORT`
- **Dripzoid Core Backend:** External service configured via `DRIPZOID_API_URL="https://drz.yuvatejasainadh.me"`.
- **AI Inference Service:** External OpenAI-compatible server configured via `AWS_AI_BASE_URL="https://ask-ai.yuvatejasainadh.me"`.
- **Frontend:** External deployment (`https://dripzoid.yuvatejasainadh.me`, not present in this repository).

### Infrastructure Gaps & Reliability Risks
1. **No Render `healthCheckPath`:** `render.yaml` does not declare `healthCheckPath: /api/v1/health`.
2. **Broken Health Check Semantics ([`health.py#L35-L47`](file:///c:/MyProjects/AskDrip-Backend-V2/app/api/v1/routes/health.py#L35-L47)):**
   - `knowledge_bases.loaded` evaluates `len(cache.kb_vectors) > 0`, which is **always `True`** (`count: 4`) due to initial empty lists in `EmbeddingCache`, even if KB vector loading failed!
   - Health check never checks whether `AWS_AI_BASE_URL` or `DRIPZOID_API_URL` are reachable.
3. **Brittle Startup Failure Mode:** `initialize_embeddings()` in `lifespan` has no retry/backoff or graceful degradation; a brief blip on `drz.yuvatejasainadh.me` during deploy crashes the Render boot process.
4. **Overly Long Worker Timeout (`--timeout 300`) & Single Worker (`-w 1`):** Masks hung synchronous HTTP calls while providing zero multi-worker redundancy.
5. **Unpinned Python Runtime & No CI/CD:** No `runtime.txt` / `.python-version`, no Dockerfile, and no `.github/workflows` CI checks.
6. **Local `.env` vs `.env.example` Drift:** `.env` sets `ENVIRONMENT=development` and `MODEL_NAME=HuggingFaceTB/SmolLM-135M-Instruct` (unused legacy field), while `.env.example` lists `MODEL_NAME="Qwen2.5-0.5B-Instruct-Q4_K_M.gguf"`.

---

## 12. Testing & Code Quality Audit

### Existing Test Inventory (63 Total Test Methods)

| Test File | Test Count | Test Type | Mocking / Scope | Execution Result in Audit |
|---|---|---|---|---|
| [`tests/test_syntax_and_call_graph.py`](file:///c:/MyProjects/AskDrip-Backend-V2/tests/test_syntax_and_call_graph.py) | 3 | Static AST & syntax | Real source files | **PASS (3/3)** |
| [`tests/e2e/test_configuration.py`](file:///c:/MyProjects/AskDrip-Backend-V2/tests/e2e/test_configuration.py) | 6 | Unit (Pydantic Settings) | Pure in-memory `Settings(...)` | **PASS (6/6)** |
| [`tests/test_dripzoid_services.py`](file:///c:/MyProjects/AskDrip-Backend-V2/tests/test_dripzoid_services.py) | 7 | Unit (URL/header wiring) | Mocked `requests` & `httpx` (`IsolatedAsyncioTestCase`) | **Blocked by sandbox** *(see below)* |
| [`tests/test_async_pipeline.py`](file:///c:/MyProjects/AskDrip-Backend-V2/tests/test_async_pipeline.py) | 21 | Unit / Route handlers | All guards, RAG, search, LLM, DB mocked | **Blocked by sandbox** |
| [`tests/e2e/test_health_e2e.py`](file:///c:/MyProjects/AskDrip-Backend-V2/tests/e2e/test_health_e2e.py) | 2 | ASGI dispatch | `httpx.ASGITransport(app=app)` | **Blocked by sandbox** |
| [`tests/e2e/test_chat_e2e.py`](file:///c:/MyProjects/AskDrip-Backend-V2/tests/e2e/test_chat_e2e.py) | 3 | ASGI mocked E2E | Guards, RAG, product search, DB, LLM mocked | **Blocked by sandbox** |
| [`tests/e2e/test_color_match_e2e.py`](file:///c:/MyProjects/AskDrip-Backend-V2/tests/e2e/test_color_match_e2e.py) | 1 | ASGI mocked E2E | Same as above | **Blocked by sandbox** |
| [`tests/e2e/test_outfit_e2e.py`](file:///c:/MyProjects/AskDrip-Backend-V2/tests/e2e/test_outfit_e2e.py) | 1 | ASGI mocked E2E | Same as above | **Blocked by sandbox** |
| [`tests/e2e/test_recommendation_e2e.py`](file:///c:/MyProjects/AskDrip-Backend-V2/tests/e2e/test_recommendation_e2e.py) | 1 | ASGI mocked E2E | Same as above | **Blocked by sandbox** |
| [`tests/e2e/test_endpoint_matrix.py`](file:///c:/MyProjects/AskDrip-Backend-V2/tests/e2e/test_endpoint_matrix.py) | 18 | ASGI mocked matrix | Same as above + 422/405/404 checks | **Blocked by sandbox** |

### Execution Evidence & Sandbox Constraint
- **Executed & Passed:** `.\.venv\Scripts\python.exe -m unittest tests/test_syntax_and_call_graph.py tests/e2e/test_configuration.py -v` -> **Ran 9 tests in 0.073s — OK**.
- **Blocked Async Tests (54 tests):** All 8 files using `unittest.IsolatedAsyncioTestCase` hung in `asyncio.proactor_events._make_self_pipe` -> `socket._fallback_socketpair` -> `accept()` (verified via Python `-X faulthandler`), because the Windows sandbox blocks loopback socket creation required by Python 3.12's `ProactorEventLoop` self-pipe.
- **Live Integration Tests:** **Not executed** (offline sandbox & strict non-mutating audit rules).

### Critical Coverage & Quality Gaps
- **False Confidence from Over-Mocking:** Because every E2E test mocks `validate_fashion_prompt`, `retrieve_context`, `search_products_from_keywords`, and `save_message`, there are **zero tests** covering:
  - `greeting_service.is_greeting()` (missed `"white shirt"` bug)
  - `guard_service.validate_fashion_prompt()` (missed empty-cache `TypeError` bug)
  - `assistant_service.extract_product_keywords()` and `search_products_from_keywords()` (missed duplicate products bug)
  - `semantic_search_service.search_kb()` / `search_products()` (missed empty 1D matrix crash)
  - `rag_service.retrieve_context()`
  - `startup/load_embeddings.py` and FastAPI `lifespan`
  - `health.py` `kb_vectors` loaded check
- **No Tooling:** No linter (`ruff`/`flake8`), formatter (`black`), static type checker (`mypy`/`pyright`), or coverage (`pytest-cov`/`coverage`) installed or configured.
- **Dirty Working Tree:** `git status` shows CRLF/LF line-ending modifications across 24 tracked files plus untracked `reports/` and `tests/e2e/test_endpoint_matrix.py`.

---

## 13. Architecture Diagrams

### 13.1 Current System & Deployment Architecture
```mermaid
flowchart LR
    Client["Client / Dripzoid Frontend\n(External Repo: dripzoid.yuvatejasainadh.me)"]
    Render["AskDrip Backend (FastAPI)\nRender: askdrip-backend.onrender.com\nGunicorn -w 1 UvicornWorker"]
    Cache["In-Memory EmbeddingCache\n(Process RAM Singleton)"]
    Dripzoid["Dripzoid Core Backend\ndrz.yuvatejasainadh.me"]
    AWSAI["AWS AI Inference (llama.cpp)\nask-ai.yuvatejasainadh.me\n/v1/chat/completions"]

    Client -->|"Unauthenticated HTTPS\nPOST /api/v1/{chat,outfit,color-match,recommendation}\nCORS: ['*'] + credentials"| Render
    Render <-->|"RAM Read (Startup Write)"| Cache
    Render -->|"Startup: GET /api/vectors/kb, /products\nRuntime Sync: POST /api/embed\nRuntime Async: POST /api/v1/askdrip/messages"| Dripzoid
    Render -->|"Runtime Async: POST /v1/chat/completions\nBearer AWS_AI_API_KEY"| AWSAI
```

### 13.2 Actual Backend Request & AI Inference Lifecycle (Observed Code Flow)
```mermaid
sequenceDiagram
    autonumber
    participant C as Client
    participant R as FastAPI Route (async def)
    participant D as Dripzoid API (drz.yuvatejasainadh.me)
    participant FS as Feature Service (chat/outfit/color/rec)
    participant A as assistant_service + ai_service
    participant AI as AWS AI (/v1/chat/completions)

    C->>R: POST /api/v1/chat {userId, conversationId, prompt}
    R->>D: Async POST /api/v1/askdrip/messages (role=user) [new httpx client]
    R->>FS: await generate_*_response(prompt)
    FS->>FS: is_greeting(prompt) [substring bug if <=3 words]
    FS->>D: SYNC requests.post(/api/embed) [BLOCKS EVENT LOOP]
    FS->>FS: validate_fashion_prompt() vs /chat KB
    FS->>D: SYNC requests.post(/api/embed) [BLOCKS EVENT LOOP]
    FS->>FS: retrieve_context(route KB, top_k=3)
    FS->>A: await generate_assistant_response(prompt, enhanced_prompt)
    A->>A: await generate_ai_response(enhanced_prompt)
    A->>A: is_greeting(enhanced_prompt) [DUPLICATE]
    A->>D: SYNC requests.post(/api/embed) [DUPLICATE GUARD ON TEMPLATE!]
    A->>AI: Async POST /v1/chat/completions (stateless, max_tokens=60, no catalog)
    AI-->>A: text response (or swallowed timeout/error string)
    A->>A: extract_product_keywords(user_prompt + ai_response)
    loop For each keyword (ThreadPoolExecutor, BLOCKING)
        A->>D: SYNC requests.post(/api/embed)
        A->>A: search_products(top 2, no dedup)
    end
    A-->>FS: {response, products[:8]}
    FS-->>R: result
    R->>D: Async POST /api/v1/askdrip/messages (role=assistant) [new httpx client]
    R-->>C: HTTP 200 {success, message, route, response_time, data}
```

### 13.3 Startup Vector Hydration Flow
```mermaid
flowchart TD
    Boot["FastAPI lifespan() startup"] --> KB["requests.get(DRIPZOID_API_URL/api/vectors/kb, timeout=120)"]
    KB --> ParseKB["Group by 4 hardcoded routes -> NumPy float32 matrices"]
    ParseKB --> Prod["requests.get(DRIPZOID_API_URL/api/vectors/products, timeout=120)"]
    Prod --> ParseProd["Build product_ids, product_matrix, products dict"]
    ParseProd --> Ready["Store in global EmbeddingCache (RAM) — never refreshed"]
```

---

## 14. Identified Bugs & Findings

### CRITICAL Findings

#### `F-CRIT-01` — Unauthenticated Public Endpoints & Cross-User Message Injection (IDOR)
- **Severity:** `CRITICAL`
- **Affected Files:** [`app/api/v1/routes/chat.py#L31-L52`](file:///c:/MyProjects/AskDrip-Backend-V2/app/api/v1/routes/chat.py#L31-L52), [`app/api/v1/routes/outfit.py#L28-L47`](file:///c:/MyProjects/AskDrip-Backend-V2/app/api/v1/routes/outfit.py#L28-L47), [`app/api/v1/routes/color.py#L30-L49`](file:///c:/MyProjects/AskDrip-Backend-V2/app/api/v1/routes/color.py#L30-L49), [`app/api/v1/routes/recommendation.py#L29-L48`](file:///c:/MyProjects/AskDrip-Backend-V2/app/api/v1/routes/recommendation.py#L29-L48), [`app/services/dripzoid_service.py#L13-L21`](file:///c:/MyProjects/AskDrip-Backend-V2/app/services/dripzoid_service.py#L13-L21)
- **Technical Explanation:** None of the API routes perform authentication (JWT, session cookie, or API key). The request body's untrusted `userId` and `conversationId` are trusted blindly and forwarded to Dripzoid with AskDrip's privileged `X-Internal-Key` header.
- **Reproduction Steps:** Send `POST /api/v1/chat` with any victim's `userId` and `conversationId` and no `Authorization` header; `save_message()` immediately writes both the user prompt and AI reply into the victim's conversation in Dripzoid.
- **Actual Evidence:** `ChatRequest` / `PromptRequest` take `userId: str` and `conversationId: str`; `chat.py#L47-L52` calls `await save_message(user_id=data.userId, ...)` with zero FastAPI `Depends(...)` auth checks.
- **Recommended Solution:** Enforce JWT/HMAC/gateway authentication via a FastAPI dependency, derive `user_id` exclusively from the verified token claims (never from the request body), and verify conversation ownership on Dripzoid.
- **Dependencies/Risks:** Requires coordinating JWT secret/JWKS or signed proxy headers with the Dripzoid backend and frontend.

#### `F-CRIT-02` — Blocking Synchronous HTTP I/O Inside `async def` Routes
- **Severity:** `CRITICAL`
- **Affected Files:** [`app/services/embedding_service.py#L6-L22`](file:///c:/MyProjects/AskDrip-Backend-V2/app/services/embedding_service.py#L6-L22), [`app/services/guard_service.py#L29-L33`](file:///c:/MyProjects/AskDrip-Backend-V2/app/services/guard_service.py#L29-L33), [`app/services/rag_service.py#L18-L22`](file:///c:/MyProjects/AskDrip-Backend-V2/app/services/rag_service.py#L18-L22), [`app/services/product_service.py#L15-L19`](file:///c:/MyProjects/AskDrip-Backend-V2/app/services/product_service.py#L15-L19), [`app/services/assistant_service.py#L225-L256`](file:///c:/MyProjects/AskDrip-Backend-V2/app/services/assistant_service.py#L225-L256)
- **Technical Explanation:** `generate_embedding()` uses synchronous `requests.post(..., timeout=30)` and is called directly inside `async def` request handlers without `asyncio.to_thread` or `httpx.AsyncClient`. `search_products_from_keywords()` further runs a synchronous `ThreadPoolExecutor` + `as_completed()` on the event loop thread.
- **Actual Evidence:** `chat_service.py#L39` (`async def generate_chat_response`) calls `validate_fashion_prompt(prompt)` synchronously -> `generate_embedding(prompt)` -> `requests.post(...)`. `render.yaml#L12` runs `-w 1`.
- **Recommended Solution:** Convert `generate_embedding()` to `async def` using a shared `httpx.AsyncClient` and replace `ThreadPoolExecutor` with `asyncio.gather()` over keyword embedding tasks.
- **Dependencies/Risks:** Requires updating synchronous callers and async tests.

#### `F-CRIT-03` — Wildcard CORS (`["*"]`) Combined with `allow_credentials=True`
- **Severity:** `CRITICAL`
- **Affected Files:** [`app/main.py#L57-L64`](file:///c:/MyProjects/AskDrip-Backend-V2/app/main.py#L57-L64), [`app/core/config.py#L46`](file:///c:/MyProjects/AskDrip-Backend-V2/app/core/config.py#L46), [`.env.example#L40`](file:///c:/MyProjects/AskDrip-Backend-V2/.env.example#L40)
- **Technical Explanation:** `CORSMiddleware` allows `allow_origins=["*"]` with `allow_credentials=True`. Browsers reject credentialed responses with `*`, and wildcard origins allow any malicious website to invoke the unauthenticated API.
- **Recommended Solution:** Restrict `ALLOWED_ORIGINS` to explicit production domains (e.g., `["https://dripzoid.yuvatejasainadh.me"]`) and reject `["*"]` in `validate_environment_settings()` when `ENVIRONMENT` is `production` or `staging`.

---

### HIGH Findings

#### `F-HIGH-01` — Greeting Substring False Positive Breaks Short Fashion Queries
- **Severity:** `HIGH`
- **Affected File:** [`app/services/greeting_service.py#L53-L65`](file:///c:/MyProjects/AskDrip-Backend-V2/app/services/greeting_service.py#L53-L65)
- **Technical Explanation:** For any prompt with `<= 3` whitespace-separated words, `is_greeting()` checks `if greeting in prompt`. Because `"hi"`, `"yo"`, and `"sup"` are in `GREETINGS`, legitimate fashion words containing those substrings trigger a random greeting and skip AI/RAG/product search entirely.
- **Reproduction Steps:** Call `POST /api/v1/chat` with `"prompt": "white shirt"` or `"prompt": "black chinos"`. `"hi" in "white shirt"` evaluates to `True`, returning `"👋 Hey! I'm AskDrip..."` with `products: []`.
- **Recommended Solution:** Use whole-word regex matching (`re.fullmatch` or `\b...\b` anchored on greeting phrases) rather than `greeting in prompt`.

#### `F-HIGH-02` — Redundant Double Guard/Greeting & Triple `/api/embed` Calls per Request
- **Severity:** `HIGH`
- **Affected Files:** [`app/services/ai_service.py#L28-L41`](file:///c:/MyProjects/AskDrip-Backend-V2/app/services/ai_service.py#L28-L41), [`app/services/chat_service.py#L27-L62`](file:///c:/MyProjects/AskDrip-Backend-V2/app/services/chat_service.py#L27-L62), [`app/services/outfit_service.py#L27-L60`](file:///c:/MyProjects/AskDrip-Backend-V2/app/services/outfit_service.py#L27-L60), [`app/services/color_service.py#L26-L59`](file:///c:/MyProjects/AskDrip-Backend-V2/app/services/color_service.py#L26-L59), [`app/services/recommendation_service.py#L26-L61`](file:///c:/MyProjects/AskDrip-Backend-V2/app/services/recommendation_service.py#L26-L61)
- **Technical Explanation:** Feature services validate & embed `prompt` twice (guard + RAG), then pass `enhanced_prompt` to `generate_assistant_response()` -> `generate_ai_response()`, which runs `is_greeting()` and `validate_fashion_prompt()` **again** on the multi-line `enhanced_prompt`, incurring a 3rd remote `/api/embed` call and risking rejecting valid RAG prompts.
- **Recommended Solution:** Separate transport (`LLMClient.chat_completions`) from domain guarding; compute the prompt embedding **once** per request and reuse the vector across guard, RAG, and direct semantic search.

#### `F-HIGH-03` — Stateless LLM with Zero Conversation History & Zero Product Grounding
- **Severity:** `HIGH`
- **Affected Files:** [`app/services/ai_service.py#L60-L69`](file:///c:/MyProjects/AskDrip-Backend-V2/app/services/ai_service.py#L60-L69), [`app/services/dripzoid_service.py#L87-L106`](file:///c:/MyProjects/AskDrip-Backend-V2/app/services/dripzoid_service.py#L87-L106), [`app/services/product_service.py#L27-L61`](file:///c:/MyProjects/AskDrip-Backend-V2/app/services/product_service.py#L27-L61), [`app/core/prompts.py`](file:///c:/MyProjects/AskDrip-Backend-V2/app/core/prompts.py)
- **Technical Explanation:** `DripzoidService.get_messages()` and `build_product_context()` and `SYSTEM_PROMPT` are all unused. The LLM never receives prior messages in `conversationId` and never receives Dripzoid product metadata before generating its text response, causing multi-turn failures and catalog hallucinations.
- **Recommended Solution:** Fetch recent conversation history (windowed by token budget), retrieve candidate catalog products *before* LLM generation, inject `build_product_context()` into context, and use `SYSTEM_PROMPT` (or structured V2 system instructions) in the `system` role.

#### `F-HIGH-04` — Duplicate Products & Attribute Loss in `assistant_service`
- **Severity:** `HIGH`
- **Affected File:** [`app/services/assistant_service.py#L211-L271`](file:///c:/MyProjects/AskDrip-Backend-V2/app/services/assistant_service.py#L211-L271)
- **Technical Explanation:** `search_products_from_keywords()` runs separate searches per static keyword (dropping color, price, gender, and season terms) and executes `all_products.extend(products)` without deduplicating by `product_id`, returning duplicate product cards when keywords overlap.
- **Recommended Solution:** Deduplicate merged products by `product_id` (keeping max `semanticScore`), search with full semantic query + extracted structured filters (color, category, price), and fall back cleanly when no keywords match `KEYWORD_MAP`.

#### `F-HIGH-05` — Error Information Leakage & Persistence of Error Strings as Chat Replies
- **Severity:** `HIGH`
- **Affected Files:** [`app/api/v1/routes/color.py#L97-L104`](file:///c:/MyProjects/AskDrip-Backend-V2/app/api/v1/routes/color.py#L97-L104), [`app/api/v1/routes/chat.py#L68-L114`](file:///c:/MyProjects/AskDrip-Backend-V2/app/api/v1/routes/chat.py#L68-L114), [`app/services/ai_service.py#L112-L127`](file:///c:/MyProjects/AskDrip-Backend-V2/app/services/ai_service.py#L112-L127)
- **Technical Explanation:** Uncaught route exceptions return `repr(e)` / `str(e)` to clients (exposing internal URLs/types), while upstream AI timeouts/500s return HTTP `200 OK` with `"success": true` and get saved via `save_message(role="assistant")` into the user's persistent chat history.
- **Recommended Solution:** Raise typed domain/upstream exceptions caught by a global FastAPI exception handler returning proper HTTP status codes (`502`/`504`/`500`) and sanitized error messages; never persist error fallback strings as assistant messages.

#### `F-HIGH-06` — Missing Rate Limiting & Request Input Bounds
- **Severity:** `HIGH`
- **Affected Files:** [`app/schemas/chat.py#L4-L8`](file:///c:/MyProjects/AskDrip-Backend-V2/app/schemas/chat.py#L4-L8), [`app/schemas/common.py#L19-L23`](file:///c:/MyProjects/AskDrip-Backend-V2/app/schemas/common.py#L19-L23)
- **Technical Explanation:** `prompt`, `userId`, and `conversationId` have no `min_length`/`max_length` validation, and there is no rate-limiting middleware. Empty strings or huge payloads hit external embedding and LLM APIs unchecked.
- **Recommended Solution:** Add Pydantic `Field(min_length=1, max_length=...)` validators (plus whitespace stripping) and enforce per-user/IP rate limits.

#### `F-HIGH-07` — Direct Prompt Injection Vulnerability
- **Severity:** `HIGH`
- **Affected Files:** [`app/services/chat_service.py#L68-L88`](file:///c:/MyProjects/AskDrip-Backend-V2/app/services/chat_service.py#L68-L88), `outfit_service.py`, `color_service.py`, `recommendation_service.py`, [`ai_service.py#L60-L69`](file:///c:/MyProjects/AskDrip-Backend-V2/app/services/ai_service.py#L60-L69)
- **Technical Explanation:** Raw `{prompt}` is interpolated into `enhanced_prompt` inside the `user` message alongside RAG instructions without delimiters or role separation, enabling prompt override.
- **Recommended Solution:** Place system instructions and RAG rules in the `system` message, isolate user input cleanly in the `user` turn, and validate/sanitize outputs against catalog grounding.

---

### MEDIUM Findings

#### `F-MED-01` — `/api/v1/health` Always Reports `knowledge_bases.loaded = True` & `count = 4`
- **Severity:** `MEDIUM`
- **Affected Files:** [`app/api/v1/routes/health.py#L41-L46`](file:///c:/MyProjects/AskDrip-Backend-V2/app/api/v1/routes/health.py#L41-L46), [`app/core/embedding_cache.py#L11-L16`](file:///c:/MyProjects/AskDrip-Backend-V2/app/core/embedding_cache.py#L11-L16)
- **Technical Explanation:** `cache.kb_vectors` is pre-populated with 4 keys (`"/chat"`, `"/recommendation"`, `"/color"`, `"/outfit"`) mapped to `[]`. Checking `len(cache.kb_vectors) > 0` always returns `True` and `count: 4` even when no KB vectors were loaded.
- **Recommended Solution:** Check that each route entry is a populated dict with non-empty `"texts"`/`"matrix"`, report total vector count per route, and return `503` readiness failure if caches are uninitialized.

#### `F-MED-02` — Empty Vector Cache Causes `ValueError` Crash; Unknown KB Route Causes `KeyError`
- **Severity:** `MEDIUM`
- **Affected Files:** [`app/services/semantic_search_service.py#L15-L43`](file:///c:/MyProjects/AskDrip-Backend-V2/app/services/semantic_search_service.py#L15-L43), [`app/services/kb_embedding_service.py#L28-L52`](file:///c:/MyProjects/AskDrip-Backend-V2/app/services/kb_embedding_service.py#L28-L52), [`app/services/guard_service.py#L35-L42`](file:///c:/MyProjects/AskDrip-Backend-V2/app/services/guard_service.py#L35-L42)
- **Technical Explanation:** Empty product vectors create a 1D `np.array([])` that crashes `@ query_embedding` with `ValueError`. Unrecognized `item["route"]` in `/api/vectors/kb` crashes startup with `KeyError`.
- **Recommended Solution:** Guard empty/uninitialized matrices explicitly, normalize embeddings if needed, and safely handle unknown KB routes.

#### `F-MED-03` — `MAX_NEW_TOKENS=60` Severely Truncates Fashion & Outfit Responses
- **Severity:** `MEDIUM`
- **Affected Files:** [`app/core/config.py#L34`](file:///c:/MyProjects/AskDrip-Backend-V2/app/core/config.py#L34), [`.env.example#L31`](file:///c:/MyProjects/AskDrip-Backend-V2/.env.example#L31)
- **Technical Explanation:** 60 tokens (~45 words) is insufficient for multi-piece outfits, color explanations, and styling rationale.
- **Recommended Solution:** Raise default `MAX_NEW_TOKENS` (e.g., `250–400` depending on endpoint) and enforce endpoint-specific response formatting.

#### `F-MED-04` — No HTTP Connection Pooling, Retries, or Timeouts on Dripzoid Client
- **Severity:** `MEDIUM`
- **Affected Files:** [`app/services/ai_service.py#L81`](file:///c:/MyProjects/AskDrip-Backend-V2/app/services/ai_service.py#L81), [`app/services/dripzoid_service.py#L29-L95`](file:///c:/MyProjects/AskDrip-Backend-V2/app/services/dripzoid_service.py#L29-L95)
- **Technical Explanation:** Each request creates 3 separate `httpx.AsyncClient` instances (no pooling, no retries), and `DripzoidService` sets no explicit timeout. Moreover, if `DRIPZOID_INTERNAL_KEY` is `None`, `DripzoidService._headers()` passes `None` as a header value, crashing `httpx`.
- **Recommended Solution:** Manage shared `httpx.AsyncClient` instances in FastAPI `lifespan`, configure explicit timeouts + retries, and validate `DRIPZOID_INTERNAL_KEY` in production config.

#### `F-MED-05` — Stale In-Memory Product Cache with No Refresh Mechanism
- **Severity:** `MEDIUM`
- **Affected Files:** [`app/startup/load_embeddings.py`](file:///c:/MyProjects/AskDrip-Backend-V2/app/startup/load_embeddings.py), [`app/main.py#L41`](file:///c:/MyProjects/AskDrip-Backend-V2/app/main.py#L41)
- **Technical Explanation:** Product and KB vectors are loaded once on process boot and never updated; a transient failure on `drz.yuvatejasainadh.me` crashes boot.
- **Recommended Solution:** Add startup retry/backoff, background periodic refresh or authenticated webhook invalidation, or move vector search to PostgreSQL `pgvector` / Redis.

#### `F-MED-06` — `stdout` `print()` Debugging & Unconfigured Logging + PII Exposure
- **Severity:** `MEDIUM`
- **Affected Files:** [`app/services/assistant_service.py#L242-L358`](file:///c:/MyProjects/AskDrip-Backend-V2/app/services/assistant_service.py#L242-L358), [`app/services/guard_service.py#L48-L67`](file:///c:/MyProjects/AskDrip-Backend-V2/app/services/guard_service.py#L48-L67), [`app/services/recommendation_service.py#L62`](file:///c:/MyProjects/AskDrip-Backend-V2/app/services/recommendation_service.py#L62)
- **Technical Explanation:** Raw user prompts, AI responses, and retrieved KB context are printed directly to stdout without log levels, redaction, or structured JSON formatting.
- **Recommended Solution:** Replace all `print()` calls with structured `logging`, redact user prompt bodies in production logs, and add request correlation IDs.

#### `F-MED-07` — Unauthenticated Outbound Vector/Embed Requests & Over-Mocked Tests
- **Severity:** `MEDIUM`
- **Affected Files:** [`app/services/embedding_service.py`](file:///c:/MyProjects/AskDrip-Backend-V2/app/services/embedding_service.py), [`app/services/kb_embedding_service.py`](file:///c:/MyProjects/AskDrip-Backend-V2/app/services/kb_embedding_service.py), [`app/services/product_embedding_service.py`](file:///c:/MyProjects/AskDrip-Backend-V2/app/services/product_embedding_service.py), `tests/`
- **Technical Explanation:** Vector/embed endpoints on Dripzoid are called without `X-Internal-Key`, and tests mock away all retrieval/guard/search logic.

---

### LOW & INFORMATIONAL Findings

- **`F-LOW-01` — Unused Dead Code & Dependencies:** [`app/core/prompts.py`](file:///c:/MyProjects/AskDrip-Backend-V2/app/core/prompts.py) (`SYSTEM_PROMPT`), [`product_service.build_product_context`](file:///c:/MyProjects/AskDrip-Backend-V2/app/services/product_service.py#L27), [`DripzoidService.create_conversation`](file:///c:/MyProjects/AskDrip-Backend-V2/app/services/dripzoid_service.py#L24), [`DripzoidService.get_messages`](file:///c:/MyProjects/AskDrip-Backend-V2/app/services/dripzoid_service.py#L87), [`ChatResponse`](file:///c:/MyProjects/AskDrip-Backend-V2/app/schemas/chat.py#L10), [`ApiResponse`](file:///c:/MyProjects/AskDrip-Backend-V2/app/schemas/common.py#L6), [`HealthResponse`](file:///c:/MyProjects/AskDrip-Backend-V2/app/schemas/common.py#L27), `assistant_service.py` unused `limit=15` param & `from re import sub`, `config.py` unused fields (`SECRET_KEY`, `DATABASE_URL`, `MODEL_NAME`, `TOP_K_RESULTS`, `HF_TOKEN`, `OLLAMA_BASE_URL`, `API_V1_PREFIX`), and unused `requirements.txt` packages (`scikit-learn`, `python-multipart`).
- **`F-LOW-02` — Config Hardcoding Mismatches:** [`app/main.py#L50-L90`](file:///c:/MyProjects/AskDrip-Backend-V2/app/main.py#L50-L90) and [`health.py#L33`](file:///c:/MyProjects/AskDrip-Backend-V2/app/api/v1/routes/health.py#L33) hardcode `"AskDrip AI"`, `"1.0.0"`, and `"/api/v1"` instead of reading `settings`. Envelope `"route"` strings include trailing slashes not matching FastAPI route paths.
- **`F-LOW-03` — Render Deployment Gaps:** [`render.yaml`](file:///c:/MyProjects/AskDrip-Backend-V2/render.yaml) lacks `healthCheckPath`, Python version pinning, and multi-worker readiness; `--timeout 300` is excessive.
- **`F-INFO-01` — Git Working Tree & V1 Report Discrepancies:** 24 files show CRLF/LF modifications in `git status`; `reports/ASKDRIP_API_TEST_REPORT.md` references old repo name `AskDrip-Backend-V1-main` and declares production readiness without testing unmocked services or security controls.

---

## 15. Technical Debt Summary

1. **Duplicate Route & Service Boilerplate:** 4 routes and 4 feature services copy-paste identical orchestration logic (~600 lines of near-duplicate code).
2. **Orphaned V1 Legacy Artifacts:** `DATABASE_URL`, `HF_TOKEN`, `OLLAMA_BASE_URL`, `MODEL_NAME`, `SYSTEM_PROMPT`, `build_product_context`, `scikit-learn`, and local `app/data/*.txt` files remain in the repo without runtime integration.
3. **Zero Static Quality Gates:** Absence of `ruff`, `mypy`, `pytest`, `pre-commit`, and CI workflows.
4. **Hardcoded Domain Heuristics:** Static 60-entry `KEYWORD_MAP` and hardcoded `MIN_SCORE = 0.35` / `FASHION_THRESHOLD = 0.50` / `DEFAULT_LIMIT = 2` scattered across files instead of centralized tunable configuration.

---

## 16. Missing Features (Required for AskDrip V2.0)

1. **Inbound Authentication & User Authorization** (JWT / session verification + conversation ownership checks).
2. **Multi-Turn Conversation Memory** (fetching/windowing `DripzoidService.get_messages()` into LLM `messages`).
3. **Catalog-Grounded RAG Generation** (retrieving candidate products *before* LLM generation and validating product mentions).
4. **User Preference & Personalization Engine** (gender, sizes, budget, style tags, purchase/browse history).
5. **Structured Fashion Outputs:**
   - Outfit Builder (top, bottom, footwear, layering, accessories with compatibility rules).
   - Color Intelligence (color theory rules, hex palettes, skin-tone/undertone support, color-filtered product matching).
6. **Streaming Responses (SSE)** for responsive chat UX.
7. **Rate Limiting, Observability & Metrics** (structured logging, latency/token tracking, Prometheus/OpenTelemetry).
8. **Frontend Codebase Integration Audit** (frontend lives outside this repository and requires its own audit).

---

## 17. Risk Assessment

| Risk Category | Likelihood | Impact | Overall Risk | Primary Driver |
|---|---|---|---|---|
| **Unauthorized Data Manipulation / Abuse** | High | Critical | **CRITICAL** | Unauthenticated POST endpoints + trusted `userId` + wildcard CORS |
| **Worker Exhaustion Under Concurrency** | High | High | **HIGH** | Sync `requests.post()` + `ThreadPoolExecutor` inside `-w 1` async loop |
| **Hallucinated / Truncated Fashion Advice** | High | High | **HIGH** | No catalog in LLM prompt, no history, `MAX_NEW_TOKENS=60`, greeting substring bug |
| **Silent Production Outages** | Medium | High | **HIGH** | Health endpoint always reports KB loaded; startup crashes if Dripzoid blips |
| **Regression Blindness** | High | Medium | **MEDIUM** | All E2E tests mock out guards, RAG, product search, and persistence |

---

## 18. Recommended Improvements (Top Architectural & Code Recommendations)

1. **Enforce Auth & Strict CORS:** Verify user identity via JWT/gateway auth dependency; bind `userId` from token; restrict `ALLOWED_ORIGINS` to `https://dripzoid.yuvatejasainadh.me` (no `"*"` with credentials).
2. **Make the Entire Pipeline Truly Async + Pooled:** Replace `requests` with a lifespan-managed `httpx.AsyncClient`, replace `ThreadPoolExecutor` with `asyncio.gather()`, and eliminate the duplicate guard/embedding calls.
3. **Implement Catalog-First RAG + Conversation Memory:** Retrieve conversation history (`get_messages`) and hybrid-filtered candidate products *before* calling the LLM, inject formatted product context (`build_product_context`), and raise `MAX_NEW_TOKENS` to `256–400`.
4. **Fix Functional Bugs Immediately:** Anchor `is_greeting()` on word boundaries, deduplicate `products` by `product_id`, guard empty NumPy matrices, fix `/api/v1/health` KB count, and stop saving error fallback strings as assistant messages.
5. **Refactor Duplicate Routes/Services & Clean Dead Code:** Extract a unified `FashionAssistantPipeline` / base handler parameterized by intent/KB route, clean up unused schemas/dependencies, and enforce proper HTTP status codes (`4xx`/`5xx`) via global exception handlers.
6. **Add Rate Limiting, Input Constraints & Structured Logging:** Add `Field(min_length=1, max_length=...)`, per-user/IP rate limits, `logging` with correlation IDs, and redacted error responses.
7. **Upgrade Fashion Intelligence:** Add attribute extraction (color, category, price, gender, occasion, season), structured JSON/card responses for outfits & color palettes, and skin-tone/undertone support.
8. **Harden Deployment & Caching:** Add `healthCheckPath` to `render.yaml`, startup retries + periodic cache refresh (or Redis/`pgvector`), and an `EmbeddingProvider` / `LLMProvider` interface for clean model swapping.

---

## 19. Prioritized Implementation Roadmap

### P0 — Critical Fixes (Immediate Pre-V2 Security & Correctness)
- Add authentication/authorization middleware and derive `userId` from verified credentials (`F-CRIT-01`).
- Lock down `ALLOWED_ORIGINS` in production and reject `["*"]` when `allow_credentials=True` (`F-CRIT-03`).
- Add Pydantic `Field` length/non-empty validation and rate limiting (`F-HIGH-06`).
- Fix `is_greeting()` substring bug (`"white shirt"` -> greeting) (`F-HIGH-01`).
- Stop returning `repr(e)`/`str(e)` stack/URL details and stop persisting error strings as assistant messages (`F-HIGH-05`).

### P1 — Stability & Reliability
- Replace blocking `requests.post` + `ThreadPoolExecutor` with shared async `httpx.AsyncClient` and `asyncio.gather()` (`F-CRIT-02`, `F-MED-04`).
- Remove duplicate greeting/guard execution in `ai_service.py` (`F-HIGH-02`).
- Fix `/api/v1/health` KB check (`F-MED-01`), guard empty NumPy matrices & unknown KB routes (`F-MED-02`), and add startup retry + `render.yaml` `healthCheckPath` (`F-MED-05`, `F-LOW-03`).
- Return proper HTTP status codes (`502`/`504`) instead of HTTP `200` on failures (`F-HIGH-05`).

### P2 — Architecture Improvements
- Consolidate the 4 duplicated route handlers and 4 duplicated feature services into a unified configurable pipeline.
- Introduce clean `LLMProvider`, `EmbeddingProvider`, and `VectorStore` interfaces; manage pooled HTTP clients via FastAPI `lifespan`.
- Enforce `ApiResponse` / typed response models on all routes; remove dead code (`prompts.py` or wire it in, unused schemas, `scikit-learn`, `python-multipart`).
- Add structured JSON logging with request IDs (`F-MED-06`) and unmocked unit/integration tests + `ruff`/`mypy` CI checks.

### P3 — AI Intelligence Improvements
- Wire `DripzoidService.get_messages()` for multi-turn conversation memory (`F-HIGH-03`).
- Switch to Catalog-First RAG (hybrid attribute + semantic search *before* LLM generation, deduplicated by `product_id`) (`F-HIGH-03`, `F-HIGH-04`).
- Increase `MAX_NEW_TOKENS` (`256–400`), separate `system` vs `user` prompt roles against prompt injection (`F-HIGH-07`), and add query/keyword embedding caching.
- Upgrade Color Intelligence (hex palettes, skin-tone/undertone logic, color-aware product search) and Outfit Intelligence (slot-based compatibility validation across gender/occasion/season).

### P4 — UI/UX & Contract Enhancements
- Audit the separate Frontend repository (`dripzoid.yuvatejasainadh.me`) to verify auth token attachment, error handling, loading states, and responsive/a11y compliance.
- Align route naming (`/api/v1/color` vs `/api/v1/color-match`) and remove trailing-slash discrepancies in `route` metadata.
- Add SSE token streaming and structured product/outfit/palette JSON payloads for rich frontend rendering.

### P5 — Scalability & Future Capabilities
- Migrate in-memory `EmbeddingCache` to shared `pgvector` (using `DATABASE_URL`) or Redis vector/cache store to support multi-worker (`-w > 1`) and horizontal autoscaling.
- Add cache invalidation webhooks from Dripzoid when product catalog changes.
- Add circuit breakers, fallback LLM routing, evaluation benchmarks, and multimodal image-based outfit/color analysis.
