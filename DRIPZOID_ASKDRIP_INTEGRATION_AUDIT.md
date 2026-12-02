# DRIPZOID COMMERCE BACKEND — ASKDRIP V2.0 INTEGRATION AUDIT

**Repositories Audited:**
1. AskDrip AI Backend: [`C:\MyProjects\AskDrip-Backend-V2`](file:///c:/MyProjects/AskDrip-Backend-V2)
2. Dripzoid Commerce Backend: [`C:\MyProjects\Dripzoid-Backend-V2-main`](file:///C:/MyProjects/Dripzoid-Backend-V2-main)

**Audit Mode:** Read-Only Architecture & API Contract Audit (Zero source, schema, or database modifications; zero production mutations or probing).

---

## 1. Executive Summary

The Dripzoid commerce backend (`Dripzoid-Backend-V2-main`) is an **Express.js (ESM) + Prisma ORM + MongoDB** monolith serving authentication, product catalog, semantic search (local MiniLM embeddings via `@xenova/transformers`), cart, wishlist, orders, Razorpay payments, Shiprocket fulfillment/tracking, and AskDrip persistence (`/api/v1/askdrip/*`, `/api/embed`, `/api/vectors/*`).

While the underlying commerce entities (`Product`, `ProductSize`, `Category`, `CartItem`, `WishlistItem`, `Order`, `OrderItem`, `Shipment`, `ShipmentTracking`, `Conversation`, `Message`, `UserPreference`) and core CRUD services already exist, **AskDrip V2.0 cannot safely or functionally integrate with Dripzoid in its current state** due to an authentication paradigm mismatch, critical authorization vulnerabilities in Dripzoid, and missing/inconsistent endpoint contracts.

### Key Findings at a Glance
1. **Authentication Paradigm Mismatch (Integration Blocker):**
   - Dripzoid commerce endpoints (`/api/cart`, `/api/wishlist`, `/api/user/orders`) enforce **customer JWT auth** (`authenticateToken`), whereas `AskDrip-Backend-V2` does not accept/forward customer JWTs and instead uses **`X-Internal-Key` + untrusted `X-User-Id`** (`verifyInternalApi`), which Dripzoid **only** accepts on `POST /api/v1/askdrip/messages`.
   - Even `DripzoidService.create_conversation` (`POST /api/v1/askdrip/conversations`) and `DripzoidService.get_messages` (`GET /api/v1/askdrip/conversations/:id/messages`) in `AskDrip-Backend-V2` fail against Dripzoid with `401 No token provided` because those Dripzoid routes require `authenticateToken`, not `verifyInternalApi`.
2. **Critical Security Vulnerabilities in Dripzoid:**
   - All `/api/shipping/*` routes (cancel shipment, returns, exchanges, assign AWB, Shiprocket order listing, tracking, invoices) have **no authentication middleware**.
   - `/api/users/*` lacks admin/self checks and allows any logged-in user to escalate `is_admin: true` via `PUT /api/users/:id`.
   - `POST /api/auth/reset-password` resets any user's password by email alone without OTP/token verification.
3. **Commerce Contract Gaps for Single-Agent Shopping:**
   - **Cart:** `GET /api/cart` silently mutates/deletes items via `validateUserCart()`, returns no cart totals, `addToCartService` never validates `selectedColor` against `product.colors`, `updateCartItemService` cannot change `size`/`color`, and `GET /api/cart/:id` is broken (`Number(req.params.id)` on UUIDs).
   - **Orders & Tracking:** No dedicated `/status` endpoint; `GET /api/user/orders/:id` only accepts UUIDs (not `DRIP-...` `orderNumber`); `GET /api/user/orders` returns inaccurate pagination `meta` and raw `paymentDetails`; `trackOrderService` passes `shiprocketOrderId` into Shiprocket's `/courier/track/shipment/:id` endpoint; `GET /api/user/orders/verify` is shadowed by `GET /api/user/orders/:id`.
   - **Products & Search:** `POST /api/products/search` ignores `minPrice`/`maxPrice`/`category` if sent in JSON body (reads `req.query` only), lacks `color`/`size`/`inStock` filters, and loads every `productVector` row into memory per search.

**Verdict:** **READY AFTER REQUIRED FIXES** *(Must not go to production until P0 blockers are resolved.)*

---

## 2. Repository Structure & Architecture

### Dripzoid Commerce Backend (`C:\MyProjects\Dripzoid-Backend-V2-main`)
- **Runtime & Stack:** Node.js ESM (`"type": "module"` in [`package.json`](file:///C:/MyProjects/Dripzoid-Backend-V2-main/package.json#L5)), Express `4.18.2`, Prisma `6.19.3` (MongoDB provider in [`prisma/schema.prisma`](file:///C:/MyProjects/Dripzoid-Backend-V2-main/prisma/schema.prisma#L5-L8)), Passport Google OAuth2, `jsonwebtoken`, `@xenova/transformers` (`Xenova/all-MiniLM-L6-v2`), Razorpay, Shiprocket, Cloudinary, `node-cron`.
- **Entry Points:**
  - [`src/server.js`](file:///C:/MyProjects/Dripzoid-Backend-V2-main/src/server.js): Connects Prisma to MongoDB and starts Express on `PORT || 5000`.
  - [`src/app.js`](file:///C:/MyProjects/Dripzoid-Backend-V2-main/src/app.js): Configures `trust proxy`, CORS, JSON/urlencoded/cookie parsers, Passport Google OAuth, `startPendingOrderExpiryCron()`, `GET /`, mounts `/api` via [`src/routes/index.js`](file:///C:/MyProjects/Dripzoid-Backend-V2-main/src/routes/index.js), 404 handler, and `errorHandler`.
- **Relevant Modules:**
  - `src/middlewares/`: `auth.middleware.js`, `internalApi.middleware.js`, `admin.middleware.js`.
  - `src/modules/auth/`: Registration, login, Google OAuth web/mobile, `/me`, logout, password reset.
  - `src/modules/products/` & `src/modules/semantic-search/` & `src/modules/vectors/`: Catalog CRUD, MiniLM embedding generation (`/api/embed`), semantic+keyword search (`/api/products/search`), vector export (`/api/vectors/*`).
  - `src/modules/cart/`, `src/modules/wishlist/`, `src/modules/orders/`, `src/integrations/shiprocket/`: Core commerce operations.
  - `src/modules/askdrip/`: Conversation & message persistence for AskDrip (`/api/v1/askdrip/*`).

### Cross-Service Relationship (`AskDrip-Backend-V2` ↔ `Dripzoid-Backend-V2-main`)
- `AskDrip-Backend-V2` (`app/services/dripzoid_service.py`, `embedding_service.py`, `kb_embedding_service.py`, `product_embedding_service.py`) calls Dripzoid via `settings.DRIPZOID_API_URL` (`https://drz.yuvatejasainadh.me`).
- **Observed Cross-Repo Env Var Drift:** AskDrip sends `DRIPZOID_INTERNAL_KEY` in header `X-Internal-Key`, which Dripzoid compares against `process.env.ASKDRIP_INTERNAL_KEY` ([`internalApi.middleware.js#L11-L13`](file:///C:/MyProjects/Dripzoid-Backend-V2-main/src/middlewares/internalApi.middleware.js#L11-L13)). Both services must keep those differently named env vars synchronized.

---

## 3. Authentication & Security Architecture

### 3.1 Customer Authentication (`auth.controller.js`, `auth.middleware.js`)
- **JWT Issuance ([`auth.controller.js#L95-L117`](file:///C:/MyProjects/Dripzoid-Backend-V2-main/src/modules/auth/auth.controller.js#L95-L117)):** Signed with `process.env.JWT_SECRET`, `expiresIn: "7d"`, payload `{ id, email, isAdmin, sessionId }`.
- **Cookie Configuration ([`auth.controller.js#L123-L147`](file:///C:/MyProjects/Dripzoid-Backend-V2-main/src/modules/auth/auth.controller.js#L123-L147)):** Cookie name `token`, `httpOnly: true`, `secure: NODE_ENV === "production"`, `sameSite: NODE_ENV === "production" ? "None" : "Lax"`, `maxAge: 7 days`.
  - Note: Web `register` and `login` set the `token` cookie and **omit `token` from the JSON response body** ([`auth.controller.js#L234-L243`](file:///C:/MyProjects/Dripzoid-Backend-V2-main/src/modules/auth/auth.controller.js#L234-L243), [`#L335-L344`](file:///C:/MyProjects/Dripzoid-Backend-V2-main/src/modules/auth/auth.controller.js#L335-L344)), whereas `googleMobile` returns `token` in JSON ([`#L733-L745`](file:///C:/MyProjects/Dripzoid-Backend-V2-main/src/modules/auth/auth.controller.js#L733-L745)) and `googleCallback` appends `?token=<jwt>` to the redirect URL ([`#L533-L541`](file:///C:/MyProjects/Dripzoid-Backend-V2-main/src/modules/auth/auth.controller.js#L533-L541)).
- **Middleware Variants ([`auth.middleware.js`](file:///C:/MyProjects/Dripzoid-Backend-V2-main/src/middlewares/auth.middleware.js)):**
  - `authenticateToken` (`#L8-L58`): Reads `Authorization: Bearer <token>` first, then `req.cookies?.token`; verifies JWT and sets `req.user = payload` (does **not** check if `UserSession` is still active or if user still exists in DB).
  - `protect` (`#L64-L157`): Reads cookie first, then `Bearer`; verifies JWT and loads full `User` row from Prisma (including `password` hash!). Used only on `GET /api/auth/me`.
  - `adminAuth` ([`admin.middleware.js#L29-L32`](file:///C:/MyProjects/Dripzoid-Backend-V2-main/src/middlewares/admin.middleware.js#L29-L32)): `[authenticateToken, requireAdmin]`.

### 3.2 Internal Service Authentication (`internalApi.middleware.js`)
- `verifyInternalApi` ([`internalApi.middleware.js#L1-L39`](file:///C:/MyProjects/Dripzoid-Backend-V2-main/src/middlewares/internalApi.middleware.js#L1-L39)) checks:
  1. `req.headers["x-internal-key"] === process.env.ASKDRIP_INTERNAL_KEY` (`401` on mismatch/missing).
  2. `req.headers["x-user-id"]` is truthy (`400` on missing) and sets `req.internalUserId = userId`.
- **Critical Limitation:** `verifyInternalApi` is **only** mounted on `POST /api/v1/askdrip/messages` ([`askdrip.routes.js#L53-L57`](file:///C:/MyProjects/Dripzoid-Backend-V2-main/src/modules/askdrip/askdrip.routes.js#L53-L57)). If `process.env.ASKDRIP_INTERNAL_KEY` is undefined, `!apiKey` blocks empty headers, and `verifyInternalApi` does **not** verify that `X-User-Id` corresponds to an authenticated customer session on the caller side.

### 3.3 CORS Configuration (`src/app.js#L23-L62`)
- Whitelists `dripzoid-frontend.onrender.com`, `dripzoid.com`, `www.dripzoid.com`, `askdrip-frontend.onrender.com`, `ask.dripzoid.com`, `localhost:{3000,5173}`, `127.0.0.1:{3000,5173}`, plus a single `process.env.CLIENT_URL`.
- **Notice:** `https://dripzoid.yuvatejasainadh.me` (referenced in AskDrip audit) is **not** in `defaultAllowedOrigins` unless configured as `CLIENT_URL`. `allowedHeaders` only allows `Content-Type`, `Authorization`, `X-Requested-With`, `Accept` (not `X-Internal-Key` / `X-User-Id`, which should stay server-to-server only).

---

## 4. Verified API Inventory

### 4.1 AskDrip Persistence & Vector APIs
| Endpoint | Method | Auth | Controller / Service | Notes |
|---|---|---|---|---|
| `/api/v1/askdrip/conversations` | `POST` | `authenticateToken` | `createConversation` ([`askdrip.controller.js#L13`](file:///C:/MyProjects/Dripzoid-Backend-V2-main/src/modules/askdrip/askdrip.controller.js#L13)) | Creates `Conversation` for `req.user.id`. Fails with `401` when called by AskDrip using `X-Internal-Key`. |
| `/api/v1/askdrip/conversations` | `GET` | `authenticateToken` | `getConversations` ([`#L41`](file:///C:/MyProjects/Dripzoid-Backend-V2-main/src/modules/askdrip/askdrip.controller.js#L41)) | Lists user's conversations (`updatedAt desc`). |
| `/api/v1/askdrip/conversations/:conversationId` | `DELETE` | `authenticateToken` | `deleteConversation` ([`#L137`](file:///C:/MyProjects/Dripzoid-Backend-V2-main/src/modules/askdrip/askdrip.controller.js#L137)) | Ownership checked (`{ id, userId }`). |
| `/api/v1/askdrip/conversations/:conversationId/messages` | `GET` | `authenticateToken` | `getMessages` ([`#L68`](file:///C:/MyProjects/Dripzoid-Backend-V2-main/src/modules/askdrip/askdrip.controller.js#L68)) | Ownership checked. Fails with `401` when called by AskDrip using `X-Internal-Key`. |
| `/api/v1/askdrip/messages` | `POST` | `verifyInternalApi` | `createMessage` ([`#L95`](file:///C:/MyProjects/Dripzoid-Backend-V2-main/src/modules/askdrip/askdrip.controller.js#L95)) | Verifies conversation belongs to `req.internalUserId` (`X-User-Id`) before inserting `Message`. |
| `/api/embed` | `POST` | **None** | `embedText` ([`semantic.controller.js#L11`](file:///C:/MyProjects/Dripzoid-Backend-V2-main/src/modules/semantic-search/semantic.controller.js#L11)) | Generates 384-d MiniLM embedding (`Xenova/all-MiniLM-L6-v2`). |
| `/api/vectors/products` | `GET` | **None** | `fetchProductVectors` ([`vector.controller.js#L6`](file:///C:/MyProjects/Dripzoid-Backend-V2-main/src/modules/vectors/vector.controller.js#L6)) | Returns all `productVector` rows + product fields (omits `sizes`/`category` relation!). |
| `/api/vectors/kb` | `GET` | **None** | `fetchKBVectors` ([`vector.controller.js#L35`](file:///C:/MyProjects/Dripzoid-Backend-V2-main/src/modules/vectors/vector.controller.js#L35)) | Returns all `kBVector` rows (`id, route, fact_text, embedding`). |

### 4.2 Product Catalog APIs
| Endpoint | Method | Auth | Controller / Service | Request / Response Notes |
|---|---|---|---|---|
| `/api/products` | `GET` | None | `getProducts` / `getProductsService` | Query: `category`, `subcategory` (CSV), `slug`, `search`, `minPrice`, `maxPrice`, `limit`, `sort` (`price_asc`, `price_desc`, `newest`). Returns `{ success, count, products }`. |
| `/api/products/search` & `/api/embed/search` | `GET` / `POST` | None | `searchProducts` / `searchProductsSemantic` | Semantic search (4s timeout) + keyword fallback (3s timeout). Query: `query`/`q`/`search`, `limit`, `minPrice`, `maxPrice`, `category`, `format=array`. Returns `{ success, count, products, data }`. |
| `/api/products/categories` | `GET` | None | `getCategories` / `getCategoriesService` | Optional `?category=`. Returns `{ success, categories: [{ category, subcategories: [...] }] }`. |
| `/api/products/:id` | `GET` | None | `getProductById` / `getProductByIdService` | Returns **raw** `formatProduct` object directly (no `{ success }` wrapper on 200!). |
| `/api/products/:id/related` | `GET` | None | `getRelatedProducts` | Returns `{ success, count, products }` (max 12). |
| `/api/featured` & `/api/trending` | `GET` | None | `getFeaturedProducts` / `getTrendingProducts` | Returns `{ success, count, products }`. |

### 4.3 Cart APIs (`/api/cart/*`, all require `authenticateToken`)
| Endpoint | Method | Controller / Service | Request / Response |
|---|---|---|---|
| `/api/cart` | `GET` | `getUserCart` / `getUserCartService` | Runs `validateUserCart(userId)` (mutating!), returns array `[{ cart_id, product_id, quantity, selectedSize, selectedColor, name, price, images, stock }]`. |
| `/api/cart/:id` | `GET` | `getCartByUserId` | **BROKEN:** casts `Number(req.params.id)` ([`cart.controller.js#L39`](file:///C:/MyProjects/Dripzoid-Backend-V2-main/src/modules/cart/cart.controller.js#L39)) against UUID `User.id`. |
| `/api/cart` | `POST` | `addToCart` / `addToCartService` | Body: `{ product_id, quantity=1, selectedSize, selectedColor }`. Returns `{ id, created: true }` or `{ id, updated: true }`. |
| `/api/cart/:id` | `PUT` | `updateCartItem` / `updateCartItemService` | Body: `{ quantity }`. Returns `{ updated: true, item }`. |
| `/api/cart/:id` | `DELETE` | `deleteCartItem` / `deleteCartItemService` | Deletes `CartItem` by `cart_id` + `userId`. Returns `{ deleted: true }`. |
| `/api/cart` | `DELETE` | `clearCart` / `clearCartService` | Deletes all `CartItem` rows for `req.user.id`. Returns `{ cleared: count }`. |

### 4.4 Wishlist APIs (`/api/wishlist/*`, all require `authenticateToken`)
| Endpoint | Method | Controller / Service | Request / Response |
|---|---|---|---|
| `/api/wishlist` | `GET` | `getWishlist` / `getWishlistService` | Returns array `[{ id, product_id, name, price, images, created_at }]`. |
| `/api/wishlist/:productId` | `POST` | `addWishlistItem` / `addWishlistItemService` | Checks product exists (`404` if not), prevents duplicates (`@@unique([userId, productId])`), returns `{ message: "Added to wishlist", id }`. |
| `/api/wishlist/bulk` | `POST` | `bulkAddWishlist` | Body: `{ productIds: [...] }`. Does **not** validate product IDs exist. |
| `/api/wishlist/:productId` | `DELETE` | `removeWishlistItem` | Returns `{ message: "Removed", changes }`. |
| `/api/wishlist/bulk` | `DELETE` | `bulkRemoveWishlist` | Body: `{ productIds: [...] }`. |
| `/api/wishlist/move-to-cart` | `POST` | `moveWishlistToCart` | Body: `{ productIds: [...] }`. Moves to cart (`quantity: 1`, `size: null`, `color: null`, no stock check!). |

### 4.5 Order & Shipment APIs
| Endpoint | Method | Auth | Controller / Service | Notes |
|---|---|---|---|---|
| `/api/orders/place-order` | `POST` | `authenticateToken` | `placeOrder` ([`order.controller.js#L32`](file:///C:/MyProjects/Dripzoid-Backend-V2-main/src/modules/orders/order.controller.js#L32)) | Checkout / order placement (out of scope for auto-execution). |
| `/api/user/orders` | `GET` | `authenticateToken` | `getUserOrders` | Query: `page`, `limit`, `status`. Returns `{ success, data, meta }`. |
| `/api/user/orders/:id` | `GET` | `authenticateToken` | `getOrder` | Path `id` (`Order.id` UUID). Returns `{ success, data }` including `items` & `shipment.trackingEvents`. |
| `/api/user/orders/:id/track` | `GET` | `authenticateToken` | `trackOrder` / `trackOrderService` | Calls Shiprocket `getTrackingDetails(order.shipment.shiprocketOrderId)`. |
| `/api/user/orders/:id/cancel` | `PUT` | `authenticateToken` | `cancelOrder` / `cancelOrderService` | Allowed only when `status` in `["pending", "confirmed", "packed"]`. |
| `/api/user/orders/:id/reorder` | `POST` | `authenticateToken` | `reorder` | Duplicates order without re-checking stock/price. |
| `/api/user/orders/verify` | `GET`/`POST` | `authenticateToken` | `verifyProductPurchase` | `GET /verify` is shadowed by `GET /:id` ([`userOrders.routes.js#L34-L68`](file:///C:/MyProjects/Dripzoid-Backend-V2-main/src/modules/orders/userOrders.routes.js#L34-L68))! |
| `/api/user/orders/:id/invoice` | `GET` | `authenticateToken` | `downloadInvoice` | Fetches Shiprocket invoice URL. |
| `/api/shipping/*` | Various | **NONE** | `shipping.controller.js` | **CRITICAL:** Unauthenticated Shiprocket cancel, return, exchange, AWB, pickup, orders, tracking, invoices! |

---

## 5. Product, Cart, Wishlist & Order Findings

1. **Product Catalog Findings:**
   - **Variants & Inventory:** Sizes and per-size stock live in `ProductSize` (`size`, `stock`) and are formatted into `sizes`, `sizeRows`, `sizeStock`, and `totalStock` by [`formatProduct()`](file:///C:/MyProjects/Dripzoid-Backend-V2-main/src/modules/products/product.utils.js#L136-L239). Colors (`Product.colors`) and images (`Product.images`) are stored as `Json` (parsed via `parseField()` from array, JSON string, or CSV). **Note:** There is no per-color stock tracking—only per-size stock (`ProductSize`) or product-level `Product.stock`.
   - **Vector Sync Gap:** [`getAllProductVectors()`](file:///C:/MyProjects/Dripzoid-Backend-V2-main/src/modules/vectors/vector.service.js#L3-L34) used by AskDrip omits `category` relation and `sizes` relation, so AskDrip's cached products lack `sizes`, `sizeStock`, and `actualPrice`!
   - **Search Filtering Defects:**
     - [`searchProducts()`](file:///C:/MyProjects/Dripzoid-Backend-V2-main/src/modules/semantic-search/semantic.controller.js#L60) reads `minPrice`, `maxPrice`, `category` only from `req.query`, ignoring them on `POST /api/products/search` body requests.
     - [`searchProductsSemantic()`](file:///C:/MyProjects/Dripzoid-Backend-V2-main/src/modules/semantic-search/semantic.service.js#L32-L74) fetches **every `productVector` row** on every search (unscalable), has no `color`, `size`, `subcategory`, or `inStock` filter, and does not filter out `stock === 0` items.
     - [`getProductsService()`](file:///C:/MyProjects/Dripzoid-Backend-V2-main/src/modules/products/product.service.js#L45-L53) forces `category.toLowerCase()`, which misses `Men`/`Women`/`Kids` enum records stored in title case ([`schema.prisma#L45-L52`](file:///C:/MyProjects/Dripzoid-Backend-V2-main/prisma/schema.prisma#L45-L52)), and does not guard `NaN` on `minPrice`/`maxPrice`/`limit`.
2. **Cart Findings:**
   - **Mutating GET:** [`getUserCartService()`](file:///C:/MyProjects/Dripzoid-Backend-V2-main/src/modules/cart/cart.service.js#L22-L24) calls [`validateUserCart()`](file:///C:/MyProjects/Dripzoid-Backend-V2-main/src/modules/cart/cart.validation.js#L3-L83), which silently deletes `0`-stock items or shrinks `quantity` on read without returning any notification of what changed.
   - **No Totals:** `GET /api/cart` returns an array of items with no `subtotal`, `discount`, `itemCount`, or `currency`.
   - **Missing Color & Integer Validation:** [`addToCartService()`](file:///C:/MyProjects/Dripzoid-Backend-V2-main/src/modules/cart/cart.service.js#L233-L261) validates `selectedSize` against `product.sizes`, **but never validates `selectedColor` against `product.colors`**. Neither `addToCartService` nor `updateCartItemService` checks `Number.isInteger(quantity)` or uses a DB transaction/idempotency key.
   - **Variant Update Unsupported:** `PUT /api/cart/:id` only accepts `{ quantity }`; changing `size` or `color` requires deleting and re-adding.
3. **Wishlist Findings:**
   - Solid ownership checks (`req.user.id`) and single-item duplicate prevention (`@@unique([userId, productId])` + `findFirst` in [`wishlist.service.js#L97-L114`](file:///C:/MyProjects/Dripzoid-Backend-V2-main/src/modules/wishlist/wishlist.service.js#L97-L114)).
   - Missing stock/size availability in `GET /api/wishlist` response; `moveWishlistToCartService` ([`#L297-L377`](file:///C:/MyProjects/Dripzoid-Backend-V2-main/src/modules/wishlist/wishlist.service.js#L297-L377)) skips stock/size validation completely.
4. **Order & Shipment Findings:**
   - **No Status Endpoint & No `orderNumber` Lookup:** `getOrderByIdService` only queries `id: orderId` (UUID), not `orderNumber` (`DRIP-YYYYMMDD-...`).
   - **Tracking Mismatch Bug:** [`trackOrderService()`](file:///C:/MyProjects/Dripzoid-Backend-V2-main/src/modules/orders/userOrders.service.js#L671-L683) passes `order.shipment.shiprocketOrderId` to [`trackShipment()`](file:///C:/MyProjects/Dripzoid-Backend-V2-main/src/integrations/shiprocket/shiprocket.service.js#L1399-L1407), which calls Shiprocket's `/courier/track/shipment/${shiprocketOrderId}` (Shiprocket's `/track/shipment/:id` expects `shipmentId`, whereas `shiprocketOrderId` is an order ID). Also throws `400` if `shiprocketOrderId` is null even when local `order.status` and `shipment.trackingEvents` exist.
   - **PII & Pagination Defects:** `getUserOrdersService` hardcodes `pages: 1` and `total: data.length` ([`userOrders.controller.js#L148-L155`](file:///C:/MyProjects/Dripzoid-Backend-V2-main/src/modules/orders/userOrders.controller.js#L148-L155)) and returns raw `paymentDetails` & `razorpay*` fields via `...order`.
   - **Cancellation Eligibility:** Only enforced inside [`cancelOrderService()`](file:///C:/MyProjects/Dripzoid-Backend-V2-main/src/modules/orders/userOrders.service.js#L257-L269) (`["pending", "confirmed", "packed"]`); not exposed as a read-only boolean on order details. Return/exchange eligibility is not modeled on `Order` (only raw unauthenticated Shiprocket endpoints exist in `shipping.routes.js`).

---

## 6. AskDrip Tool-to-API Mapping Table

| AskDrip Tool | Dripzoid HTTP Method & Route | Controller & Service | Auth Required | Request Params / Body | Response Structure | Ownership Validation | Safe for AskDrip? | Missing Functionality / Required Changes |
|---|---|---|---|---|---|---|---|---|
| `search_products` | `GET` or `POST /api/products/search` (fallback `GET /api/products`) | `semantic.controller.js` (`searchProducts`) -> `semantic.service.js` / `product.service.js` | None | Query: `query`/`q`/`search`, `limit`, `minPrice`, `maxPrice`, `category` (POST body ignores price/category!) | `{ success, count, products, data }` (formatted products + `semanticScore`) | N/A (Public) | **Yes (with fixes)** | Add `color`, `size`, `inStock`, `subcategory` filters; read filters from `req.body` on POST; cache/optimize vector search. |
| `get_product_details` | `GET /api/products/:id` | `product.controller.js` (`getProductById`) -> `product.service.js` | None | Path: `id` (Product UUID) | Raw product JSON (un-enveloped `formatProduct` with `sizes`, `sizeStock`, `colors`, `images`) | N/A (Public) | **Yes** | Support slug lookup or ensure UUID passed; wrap or handle un-enveloped 200 response consistently. |
| `get_cart` | `GET /api/cart` *(avoid broken `GET /api/cart/:id`)* | `cart.controller.js` (`getUserCart`) -> `cart.service.js` | `authenticateToken` (Customer JWT) | None | Array of `{ cart_id, product_id, quantity, selectedSize, selectedColor, name, price, images, stock }` | `userId: req.user.id` | **No (Needs Auth + Read Safety)** | Requires JWT forwarding or scoped internal auth; stop silent mutations on `GET` (report adjustments); return cart totals. |
| `add_to_cart` | `POST /api/cart` | `cart.controller.js` (`addToCart`) -> `cart.service.js` | `authenticateToken` | Body: `{ product_id, quantity, selectedSize, selectedColor }` | `{ id, created: true }` or `{ id, updated: true }` | `userId: req.user.id` | **No (Needs Fixes)** | Validate `selectedColor` vs `product.colors`; enforce integer `quantity > 0`; add transaction/idempotency; require user confirmation in UX. |
| `update_cart` | `PUT /api/cart/:id` | `cart.controller.js` (`updateCartItem`) -> `cart.service.js` | `authenticateToken` | Path: `id` (`cart_id`), Body: `{ quantity }` | `{ updated: true, item }` | `findFirst({ id: cartId, userId })` | **No (Needs Fixes)** | Support updating `size`/`color`; return 400/404 instead of 500; validate integer `quantity`. |
| `remove_from_cart` | `DELETE /api/cart/:id` *(clear: `DELETE /api/cart`)* | `cart.controller.js` (`deleteCartItem`) -> `cart.service.js` | `authenticateToken` | Path: `id` (`cart_id`) | `{ deleted: true }` | `findFirst({ id: cartId, userId })` | **Needs Auth + UX Guard** | Must resolve `cart_id` via `get_cart` first (or support delete by `(productId, size, color)`); return 404 instead of 500. |
| `get_wishlist` | `GET /api/wishlist` | `wishlist.controller.js` (`getWishlist`) -> `wishlist.service.js` | `authenticateToken` | None | Array of `{ id, product_id, name, price, images, created_at }` | `userId: req.user.id` | **Yes (once auth fixed)** | Optionally include stock/inStock status for shopping recommendations. |
| `add_to_wishlist` | `POST /api/wishlist/:productId` | `wishlist.controller.js` (`addWishlistItem`) -> `wishlist.service.js` | `authenticateToken` | Path: `productId` | `{ message: "Added to wishlist", id }` | `userId: req.user.id` | **Yes (once auth fixed)** | Requires auth forwarding; returns `404` if product missing; duplicate-safe. |
| `remove_from_wishlist` | `DELETE /api/wishlist/:productId` | `wishlist.controller.js` (`removeWishlistItem`) -> `wishlist.service.js` | `authenticateToken` | Path: `productId` | `{ message: "Removed", changes }` | `userId: req.user.id` | **Yes (once auth fixed)** | Requires auth forwarding. |
| `get_order_history` | `GET /api/user/orders` | `userOrders.controller.js` (`getUserOrders`) -> `userOrders.service.js` | `authenticateToken` | Query: `page`, `limit`, `status` | `{ success, data: [Order...], meta }` | `userId: req.user.id` | **Yes (with PII scrub)** | Fix `meta.total`/`meta.pages`; strip `paymentDetails`/`razorpay*` before passing to LLM. |
| `get_order_details` | `GET /api/user/orders/:id` | `userOrders.controller.js` (`getOrder`) -> `userOrders.service.js` | `authenticateToken` | Path: `id` (`Order.id` UUID) | `{ success, data: { ...order, items, shipment } }` | `findFirst({ id, userId })` | **Partial** | Add lookup by `orderNumber` (`DRIP-...`) or resolve via `get_order_history`; strip sensitive payment JSON. |
| `get_order_status` | *None dedicated* — use `GET /api/user/orders/:id` | `userOrders.controller.js` (`getOrder`) | `authenticateToken` | Path: `id` (`Order.id` UUID) | Derive from `data.status`, `data.deliveryDate`, `data.shipment.shipmentStatus` | `findFirst({ id, userId })` | **Partial** | Add lightweight `/status` projection (including `canCancel` boolean & `orderNumber` support). |
| `track_order` | `GET /api/user/orders/:id/track` | `userOrders.controller.js` (`trackOrder`) -> `userOrders.service.js` -> `shiprocket.service.js` | `authenticateToken` | Path: `id` (`Order.id` UUID) | `{ success, tracking: <Shiprocket raw payload> }` | `findFirst({ id, userId })` | **No (Buggy)** | Fix `shiprocketOrderId` vs `shipmentId` bug; fall back gracefully to local `shipment` + `trackingEvents` when Shiprocket ID is absent; return normalized `trackingUrl`, `awbCode`, `courierName`, `events`. |

---

## 7. Security Risks & Integration Blockers

| ID | Severity | Repository & Reference | Issue |
|---|---|---|---|
| `INT-CRIT-01` | **CRITICAL** | `AskDrip` routes + `Dripzoid` [`auth.middleware.js`](file:///C:/MyProjects/Dripzoid-Backend-V2-main/src/middlewares/auth.middleware.js) & [`internalApi.middleware.js`](file:///C:/MyProjects/Dripzoid-Backend-V2-main/src/middlewares/internalApi.middleware.js) | **Auth Bridge Missing + Identity Spoofing Risk:** Commerce routes require customer JWT (`authenticateToken`), while AskDrip has no inbound auth and uses `X-Internal-Key` + untrusted `X-User-Id`. Furthermore, AskDrip's `create_conversation` and `get_messages` fail with `401` on Dripzoid because those routes require `authenticateToken`. |
| `INT-CRIT-02` | **CRITICAL** | `Dripzoid` [`shipping.routes.js#L39-L159`](file:///C:/MyProjects/Dripzoid-Backend-V2-main/src/integrations/shiprocket/shipping.routes.js#L39-L159) | **Unauthenticated Shiprocket Endpoints:** `/api/shipping/cancel`, `/returns`, `/exchange`, `/assign-awb`, `/pickup`, `/orders`, `/track/:id`, `/invoice/*` have **zero** auth middleware. |
| `INT-CRIT-03` | **CRITICAL** | `Dripzoid` [`user.routes.js#L21-L55`](file:///C:/MyProjects/Dripzoid-Backend-V2-main/src/modules/users/user.routes.js#L21-L55), [`user.service.js#L237-L241`](file:///C:/MyProjects/Dripzoid-Backend-V2-main/src/modules/users/user.service.js#L237-L241) | **Broken Object-Level Auth & Privilege Escalation:** Any logged-in user can list all users (`GET /api/users`), delete users, or set `is_admin: true` via `PUT /api/users/:id`. |
| `INT-CRIT-04` | **CRITICAL** | `Dripzoid` [`auth.routes.js#L66-L69`](file:///C:/MyProjects/Dripzoid-Backend-V2-main/src/modules/auth/auth.routes.js#L66-L69), [`auth.service.js#L271-L299`](file:///C:/MyProjects/Dripzoid-Backend-V2-main/src/modules/auth/auth.service.js#L271-L299) | **Unauthenticated Password Reset:** `POST /api/auth/reset-password` resets any account's password with just `{ email, password }` and no OTP/token verification. |
| `INT-HIGH-01` | **HIGH** | `Dripzoid` [`auth.controller.js#L242`](file:///C:/MyProjects/Dripzoid-Backend-V2-main/src/modules/auth/auth.controller.js#L242), [`#L343`](file:///C:/MyProjects/Dripzoid-Backend-V2-main/src/modules/auth/auth.controller.js#L343), [`#L533-L541`](file:///C:/MyProjects/Dripzoid-Backend-V2-main/src/modules/auth/auth.controller.js#L533-L541) | **JWT in OAuth Redirect Query + Password Hash in Auth Response:** `googleCallback` leaks 7-day JWTs in `?token=...`; `register`/`login` return raw Prisma `user` object containing `password` hash. |
| `INT-HIGH-02` | **HIGH** | `Dripzoid` [`userOrders.service.js#L671-L683`](file:///C:/MyProjects/Dripzoid-Backend-V2-main/src/modules/orders/userOrders.service.js#L671-L683), [`userOrders.routes.js#L34-L68`](file:///C:/MyProjects/Dripzoid-Backend-V2-main/src/modules/orders/userOrders.routes.js#L34-L68) | **Broken Order Tracking & Route Shadowing:** `trackOrderService` sends `shiprocketOrderId` to Shiprocket's `shipment` tracking path; `GET /api/user/orders/verify` is shadowed by `/:id`. |
| `INT-HIGH-03` | **HIGH** | `Dripzoid` [`cart.controller.js#L39`](file:///C:/MyProjects/Dripzoid-Backend-V2-main/src/modules/cart/cart.controller.js#L39), [`cart.service.js#L233-L309`](file:///C:/MyProjects/Dripzoid-Backend-V2-main/src/modules/cart/cart.service.js#L233-L309), [`cart.validation.js#L53-L81`](file:///C:/MyProjects/Dripzoid-Backend-V2-main/src/modules/cart/cart.validation.js#L53-L81) | **Cart Contract Bugs:** `GET /api/cart/:id` broken (`Number(uuid)`); `addToCart` ignores `selectedColor` validity; `GET /api/cart` silently deletes/edits items. |
| `INT-MED-01` | **MEDIUM** | `Dripzoid` [`app.js#L23-L33`](file:///C:/MyProjects/Dripzoid-Backend-V2-main/src/app.js#L23-L33), [`vector.routes.js`](file:///C:/MyProjects/Dripzoid-Backend-V2-main/src/modules/vectors/vector.routes.js), [`semantic.routes.js`](file:///C:/MyProjects/Dripzoid-Backend-V2-main/src/modules/semantic-search/semantic.routes.js) | **CORS Origin Drift & Unauthenticated Embed/Vector Routes:** `dripzoid.yuvatejasainadh.me` is not in `defaultAllowedOrigins`; `/api/embed` and `/api/vectors/*` have no auth or rate limits. |

---

## 8. Recommended Integration Architecture (Groq Single-Agent AskDrip V2.0 ↔ Dripzoid)

```mermaid
sequenceDiagram
    autonumber
    participant FE as Dripzoid Frontend
    participant AD as AskDrip V2.0 (FastAPI + Groq Tool Agent)
    participant DRZ as Dripzoid Commerce Backend (Express + Prisma)

    FE->>AD: POST /api/v1/chat (Authorization: Bearer <user_jwt> OR Cookie)
    AD->>AD: Verify JWT locally (shared JWT_SECRET) -> extract verified user_id
    Note over AD,DRZ: Public Catalog Tools: call /api/products/search, /api/products/:id
    Note over AD,DRZ: Customer Commerce Tools: forward verified user Bearer JWT (+ optional X-AskDrip-Key)
    AD->>DRZ: GET /api/v1/askdrip/conversations/:id/messages (Bearer <user_jwt>)
    AD->>AD: Groq Single-Agent loop decides tool calls (read tools auto, cart mutations confirmed)
    AD->>DRZ: GET /api/cart | POST /api/cart | GET /api/wishlist | GET /api/user/orders (Bearer <user_jwt>)
    DRZ-->>AD: Scoped customer commerce JSON (verified via req.user.id)
    AD->>DRZ: POST /api/v1/askdrip/messages (X-Internal-Key + verified X-User-Id)
    AD-->>FE: Structured response (text + product cards + cart/order cards + actions)
```

### Recommended Integration Principles
1. **Pass-Through Customer JWT (Zero Identity Spoofing):**
   - AskDrip V2.0 must authenticate incoming requests using the **same `JWT_SECRET`** (or Dripzoid `/api/auth/me` verification) and forward the customer's `Authorization: Bearer <token>` header to Dripzoid for all customer-scoped calls (`conversations`, `cart`, `wishlist`, `orders`).
   - Remove untrusted `userId` from AskDrip request bodies (or ignore it in favor of `jwt.id`), and restrict `verifyInternalApi` strictly to internal system writes (`POST /api/v1/askdrip/messages`, `/api/embed`, `/api/vectors/*`).
2. **Tool Safety Guardrails for Groq Agent:**
   - **Read tools** (`search_products`, `get_product_details`, `get_cart`, `get_wishlist`, `get_order_history`, `get_order_details`, `get_order_status`, `track_order`) can execute automatically.
   - **Mutating tools** (`add_to_cart`, `update_cart`, `remove_from_cart`, `add_to_wishlist`, `remove_from_wishlist`) should validate exact variant (`productId`, `size`, `color`) and require explicit user confirmation or clear UI action cards for destructive actions (`remove_from_cart`). **Never expose checkout/payment/order-cancellation tools** in V2.0 initial release without dedicated 2-step confirmation.
3. **PII Redaction Layer:** Strip `paymentDetails`, `razorpayOrderId`, `razorpayPaymentId`, and raw street/phone fields from order payloads before feeding them into Groq's prompt context.

---

## 9. Exact Code References Index
- **AskDrip Outbound Client:** [`AskDrip-Backend-V2/app/services/dripzoid_service.py#L6-L106`](file:///c:/MyProjects/AskDrip-Backend-V2/app/services/dripzoid_service.py#L6-L106), [`embedding_service.py#L6-L22`](file:///c:/MyProjects/AskDrip-Backend-V2/app/services/embedding_service.py#L6-L22), [`kb_embedding_service.py#L8-L16`](file:///c:/MyProjects/AskDrip-Backend-V2/app/services/kb_embedding_service.py#L8-L16), [`product_embedding_service.py#L8-L16`](file:///c:/MyProjects/AskDrip-Backend-V2/app/services/product_embedding_service.py#L8-L16)
- **Dripzoid Routing & CORS:** [`Dripzoid-Backend-V2-main/src/app.js#L23-L115`](file:///C:/MyProjects/Dripzoid-Backend-V2-main/src/app.js#L23-L115), [`src/routes/index.js#L38-L140`](file:///C:/MyProjects/Dripzoid-Backend-V2-main/src/routes/index.js#L38-L140)
- **Dripzoid Auth & Internal API:** [`auth.middleware.js#L8-L178`](file:///C:/MyProjects/Dripzoid-Backend-V2-main/src/middlewares/auth.middleware.js#L8-L178), [`internalApi.middleware.js#L1-L39`](file:///C:/MyProjects/Dripzoid-Backend-V2-main/src/middlewares/internalApi.middleware.js#L1-L39), [`auth.controller.js#L95-L553`](file:///C:/MyProjects/Dripzoid-Backend-V2-main/src/modules/auth/auth.controller.js#L95-L553), [`auth.service.js#L271-L299`](file:///C:/MyProjects/Dripzoid-Backend-V2-main/src/modules/auth/auth.service.js#L271-L299)
- **AskDrip Module in Dripzoid:** [`askdrip.routes.js#L25-L59`](file:///C:/MyProjects/Dripzoid-Backend-V2-main/src/modules/askdrip/askdrip.routes.js#L25-L59), [`askdrip.controller.js#L13-L158`](file:///C:/MyProjects/Dripzoid-Backend-V2-main/src/modules/askdrip/askdrip.controller.js#L13-L158), [`askdrip.service.js#L7-L146`](file:///C:/MyProjects/Dripzoid-Backend-V2-main/src/modules/askdrip/askdrip.service.js#L7-L146)
- **Products & Search:** [`product.routes.js#L23-L86`](file:///C:/MyProjects/Dripzoid-Backend-V2-main/src/modules/products/product.routes.js#L23-L86), [`product.service.js#L11-L258`](file:///C:/MyProjects/Dripzoid-Backend-V2-main/src/modules/products/product.service.js#L11-L258), [`product.utils.js#L136-L239`](file:///C:/MyProjects/Dripzoid-Backend-V2-main/src/modules/products/product.utils.js#L136-L239), [`semantic.controller.js#L49-L146`](file:///C:/MyProjects/Dripzoid-Backend-V2-main/src/modules/semantic-search/semantic.controller.js#L49-L146), [`semantic.service.js#L19-L87`](file:///C:/MyProjects/Dripzoid-Backend-V2-main/src/modules/semantic-search/semantic.service.js#L19-L87), [`vector.service.js#L3-L45`](file:///C:/MyProjects/Dripzoid-Backend-V2-main/src/modules/vectors/vector.service.js#L3-L45)
- **Cart & Wishlist:** [`cart.routes.js#L21-L77`](file:///C:/MyProjects/Dripzoid-Backend-V2-main/src/modules/cart/cart.routes.js#L21-L77), [`cart.controller.js#L11-L204`](file:///C:/MyProjects/Dripzoid-Backend-V2-main/src/modules/cart/cart.controller.js#L11-L204), [`cart.service.js#L15-L522`](file:///C:/MyProjects/Dripzoid-Backend-V2-main/src/modules/cart/cart.service.js#L15-L522), [`cart.validation.js#L3-L83`](file:///C:/MyProjects/Dripzoid-Backend-V2-main/src/modules/cart/cart.validation.js#L3-L83), [`wishlist.routes.js#L22-L78`](file:///C:/MyProjects/Dripzoid-Backend-V2-main/src/modules/wishlist/wishlist.routes.js#L22-L78), [`wishlist.service.js#L11-L377`](file:///C:/MyProjects/Dripzoid-Backend-V2-main/src/modules/wishlist/wishlist.service.js#L11-L377)
- **Orders & Shipping:** [`userOrders.routes.js#L24-L95`](file:///C:/MyProjects/Dripzoid-Backend-V2-main/src/modules/orders/userOrders.routes.js#L24-L95), [`userOrders.controller.js#L130-L414`](file:///C:/MyProjects/Dripzoid-Backend-V2-main/src/modules/orders/userOrders.controller.js#L130-L414), [`userOrders.service.js#L17-L725`](file:///C:/MyProjects/Dripzoid-Backend-V2-main/src/modules/orders/userOrders.service.js#L17-L725), [`shipping.routes.js#L39-L161`](file:///C:/MyProjects/Dripzoid-Backend-V2-main/src/integrations/shiprocket/shipping.routes.js#L39-L161), [`shiprocket.service.js#L1399-L1411`](file:///C:/MyProjects/Dripzoid-Backend-V2-main/src/integrations/shiprocket/shiprocket.service.js#L1399-L1411)

---

## 10. Prioritized Implementation Roadmap

### P0 — Critical Security & Auth Blockers (Before Any Integration)
1. **Lock down Dripzoid unauthenticated & broken-auth endpoints:** Protect `/api/shipping/*` with `adminAuth` (or ownership checks for customer tracking); add `adminAuth`/ownership checks to `/api/users/*` and strip `is_admin` from user-writable fields; disable or OTP-gate `POST /api/auth/reset-password`; remove `password` hash from `register`/`login` responses.
2. **Establish Trusted AskDrip ↔ Dripzoid Auth Bridge:** Verify customer JWTs inside AskDrip V2.0 (`JWT_SECRET`) and forward `Authorization: Bearer <token>` to Dripzoid commerce & conversation endpoints (resolving the `401` on `create_conversation` / `get_messages` and closing the `X-User-Id` spoofing hole). Align `ASKDRIP_INTERNAL_KEY` vs `DRIPZOID_INTERNAL_KEY` and require `verifyInternalApi` on `/api/embed` and `/api/vectors/*`.

### P1 — Commerce Contract Fixes for Agent Reliability
3. **Cart Hardening:** Validate `selectedColor` against `product.colors`; enforce positive integer `quantity`; return computed cart summary (`subtotal`, `itemCount`, `adjustments`); fix/remove broken `GET /api/cart/:id`; return proper `400`/`404` status codes instead of `500`; add optional `size`/`color` update or clean replace flow.
4. **Order & Tracking Fixes:** Fix `trackOrderService` (`shipmentId` vs `shiprocketOrderId` + graceful local DB fallback when Shiprocket ID is missing); add `orderNumber` lookup and `/status` + `canCancel` projection; fix `GET /api/user/orders/verify` route order; fix pagination `meta` and strip `paymentDetails`/`razorpay*` from LLM-facing responses.
5. **Catalog & Search Fixes:** Support `minPrice`, `maxPrice`, `category`, `color`, `size`, `inStock` in both `GET` query and `POST` body of `/api/products/search`; include `sizes` and `category` in `GET /api/vectors/products`; fix case-insensitive category matching in `getProductsService`.

### P2 — AskDrip V2.0 Groq Agent Integration & UX Safety
6. Implement the 13 Groq tool wrappers in `AskDrip-Backend-V2` using pooled `httpx.AsyncClient` with customer JWT forwarding, strict Pydantic tool argument validation, and PII scrubbing.
7. Add explicit confirmation/action-card flows for cart mutations, update Dripzoid CORS (`https://dripzoid.yuvatejasainadh.me`), and stop leaking JWTs in Google OAuth redirect URLs.

---

## Final Verdict

**READY AFTER REQUIRED FIXES**

Dripzoid already possesses the full MongoDB/Prisma schema and core service implementations needed to back AskDrip V2.0's 13 shopping-assistant tools. However, production integration is **blocked** until the **P0 security/authentication fixes** (customer JWT forwarding + locking down `/api/shipping/*`, `/api/users/*`, and `/api/auth/reset-password`) and **P1 cart/order/search contract fixes** are completed.
