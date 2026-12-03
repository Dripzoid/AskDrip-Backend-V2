import asyncio
import logging
import re
import time
from typing import Any

import httpx

from app.agent.metrics import current_metrics_ctx
from app.core.config import settings

logger = logging.getLogger(__name__)

_SAFE_PATH_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,128}$")


def _validate_path_id(value: str, label: str = "identifier") -> str:
    cleaned = (value or "").strip()
    if not _SAFE_PATH_ID_RE.match(cleaned):
        raise DripzoidValidationError(f"Invalid {label} format.", status_code=400)
    return cleaned


class DripzoidClientError(Exception):
    """Base normalized error for Dripzoid upstream failures."""

    def __init__(self, message: str, status_code: int = 502):
        super().__init__(message)
        self.status_code = status_code


class DripzoidAuthError(DripzoidClientError):
    """Customer or internal authentication rejected by Dripzoid."""

    def __init__(self, message: str = "Dripzoid authentication failed", status_code: int = 401):
        super().__init__(message, status_code=status_code)


class DripzoidNotFoundError(DripzoidClientError):
    """Requested resource does not exist or is not owned by the customer."""

    def __init__(self, message: str = "Requested resource was not found", status_code: int = 404):
        super().__init__(message, status_code=status_code)


class DripzoidValidationError(DripzoidClientError):
    """Business or input validation rejected by Dripzoid (400/422)."""

    def __init__(self, message: str = "Request validation failed", status_code: int = 400):
        super().__init__(message, status_code=status_code)


class DripzoidTimeoutError(DripzoidClientError):
    """Dripzoid request timed out."""

    def __init__(self, message: str = "Commerce service timed out"):
        super().__init__(message, status_code=504)


class DripzoidUpstreamError(DripzoidClientError):
    """Unexpected Dripzoid 5xx or network failure."""

    def __init__(self, message: str = "Commerce service is temporarily unavailable", status_code: int = 502):
        super().__init__(message, status_code=status_code)


def _scrub_order_items(raw_items: Any) -> list[dict[str, Any]]:
    if not isinstance(raw_items, list):
        return []
    safe_items: list[dict[str, Any]] = []
    for item in raw_items:
        if not isinstance(item, dict):
            continue
        options = item.get("options")
        safe_options = None
        if isinstance(options, dict):
            safe_options = {
                "color": options.get("color"),
                "size": options.get("size"),
            }
        safe_items.append(
            {
                "id": item.get("id") or item.get("productId"),
                "name": item.get("name"),
                "quantity": item.get("quantity"),
                "price": item.get("price"),
                "image": item.get("image"),
                "options": safe_options
                or {
                    "color": item.get("selectedColor"),
                    "size": item.get("selectedSize"),
                },
            }
        )
    return safe_items


def _scrub_tracking_events(raw_events: Any) -> list[dict[str, Any]]:
    if not isinstance(raw_events, list):
        return []
    safe_events: list[dict[str, Any]] = []
    for event in raw_events:
        if not isinstance(event, dict):
            continue
        safe_events.append(
            {
                "status": event.get("status"),
                "activity": event.get("activity"),
                "location": event.get("location"),
                "scanTimestamp": event.get("scanTimestamp") or event.get("scan_timestamp"),
                "createdAt": event.get("createdAt"),
            }
        )
    return safe_events


def _extract_safe_payment_status(order: dict[str, Any]) -> str | None:
    direct = order.get("paymentStatus")
    if isinstance(direct, str) and direct.strip():
        return direct.strip()[:40]
    details = order.get("paymentDetails")
    if isinstance(details, dict):
        nested = details.get("paymentStatus") or details.get("status")
        if isinstance(nested, str) and nested.strip():
            return nested.strip()[:40]
    return None


def _scrub_order_pii(order: dict[str, Any]) -> dict[str, Any]:
    """Remove sensitive payment credentials and raw street/phone PII before agent consumption."""
    if not isinstance(order, dict):
        return {}

    shipment = order.get("shipment")
    safe_shipment = None
    if isinstance(shipment, dict):
        safe_shipment = {
            "shipmentStatus": shipment.get("shipmentStatus"),
            "courierName": shipment.get("courierName"),
            "awbCode": shipment.get("awbCode"),
            "assignedAt": shipment.get("assignedAt"),
            "pickupScheduledAt": shipment.get("pickupScheduledAt"),
            "isReturn": shipment.get("isReturn"),
            "hasShiprocketOrder": bool(shipment.get("shiprocketOrderId")),
            "trackingEvents": _scrub_tracking_events(shipment.get("trackingEvents")),
        }

    shipping_addr = order.get("shippingAddress")
    safe_destination = None
    if isinstance(shipping_addr, dict):
        safe_destination = {
            "city": shipping_addr.get("city"),
            "state": shipping_addr.get("state"),
            "pincode": shipping_addr.get("pincode") or shipping_addr.get("postalCode"),
            "country": shipping_addr.get("country", "India"),
        }

    return {
        "id": order.get("id"),
        "orderNumber": order.get("orderNumber"),
        "status": order.get("status"),
        "totalAmount": order.get("totalAmount"),
        "paymentMethod": order.get("paymentMethod"),
        "paymentStatus": _extract_safe_payment_status(order),
        "deliveryDate": order.get("deliveryDate"),
        "createdAt": order.get("createdAt"),
        "updatedAt": order.get("updatedAt"),
        "destination": safe_destination,
        "items": _scrub_order_items(order.get("items")),
        "shipment": safe_shipment,
    }


class DripzoidClient:
    """
    Centralized, pooled async client for verified Dripzoid commerce endpoints.
    Applies bounded retries ONLY to safe/idempotent reads; never retries mutations.
    """

    def __init__(self) -> None:
        self._client: httpx.AsyncClient | None = None

    def _base_url(self) -> str:
        return (settings.DRIPZOID_API_URL or "").rstrip("/")

    async def startup(self) -> None:
        if self._client is None or self._client.is_closed:
            timeout = httpx.Timeout(timeout=settings.DRIPZOID_TIMEOUT, connect=5.0)
            limits = httpx.Limits(max_connections=50, max_keepalive_connections=20)
            self._client = httpx.AsyncClient(timeout=timeout, limits=limits)

    async def shutdown(self) -> None:
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()
            self._client = None

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            await self.startup()
        assert self._client is not None
        return self._client

    def _customer_headers(self, customer_token: str) -> dict[str, str]:
        if not customer_token:
            raise DripzoidAuthError("Customer authentication token is required")
        return {
            "Authorization": f"Bearer {customer_token}",
            "Accept": "application/json",
        }

    def _internal_headers(self, user_id: str) -> dict[str, str]:
        internal_key = settings.DRIPZOID_INTERNAL_KEY
        if not internal_key:
            raise DripzoidAuthError(
                "Internal service key is not configured",
                status_code=503,
            )
        if not user_id:
            raise DripzoidValidationError("Verified user_id is required for internal call")
        return {
            "X-Internal-Key": internal_key,
            "X-User-Id": user_id,
            "Accept": "application/json",
        }

    def _raise_for_status(self, response: httpx.Response, context: str) -> None:
        if response.status_code < 400:
            return

        detail = ""
        try:
            payload = response.json()
            if isinstance(payload, dict):
                detail = str(payload.get("message") or payload.get("error") or "")
        except Exception:
            detail = ""

        status = response.status_code
        logger.warning("Dripzoid %s returned HTTP %s", context, status)

        if status in (401, 403):
            raise DripzoidAuthError(detail or "Customer session is invalid or expired", status_code=status)
        if status == 404:
            raise DripzoidNotFoundError(detail or "Requested item was not found", status_code=404)
        if status in (400, 422):
            raise DripzoidValidationError(detail or "Invalid commerce request", status_code=status)
        raise DripzoidUpstreamError("Commerce service is temporarily unavailable", status_code=502)

    async def _request(
        self,
        method: str,
        path: str,
        *,
        context: str,
        headers: dict[str, str] | None = None,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
        idempotent: bool = False,
        timeout_override: float | None = None,
    ) -> Any:
        url = f"{self._base_url()}{path}"
        client = await self._get_client()
        max_attempts = 3 if idempotent else 1

        for attempt in range(1, max_attempts + 1):
            attempt_t0 = time.perf_counter()
            http_status: int | None = None
            attempt_outcome = "error"
            error_type: str | None = None
            retry_delay_ms = 0.0
            try:
                kwargs: dict[str, Any] = {
                    "headers": headers or {},
                    "params": params,
                    "json": json_body,
                }
                if timeout_override is not None:
                    kwargs["timeout"] = httpx.Timeout(timeout=timeout_override, connect=5.0)

                response = await client.request(method, url, **kwargs)
                http_status = response.status_code
                if response.status_code in (502, 503, 504) and attempt < max_attempts:
                    attempt_outcome = "retry"
                    delay_t0 = time.perf_counter()
                    await asyncio.sleep(0.2 * attempt)
                    retry_delay_ms = round((time.perf_counter() - delay_t0) * 1000.0, 3)
                    continue

                self._raise_for_status(response, context)
                try:
                    parsed = response.json()
                except Exception as exc:
                    logger.error("Dripzoid %s returned non-JSON payload", context)
                    raise DripzoidUpstreamError("Unexpected response from commerce service") from exc
                attempt_outcome = "success"
                return parsed
            except DripzoidClientError as exc:
                error_type = type(exc).__name__
                raise
            except httpx.TimeoutException as exc:
                logger.warning("Dripzoid %s timeout (attempt %s/%s)", context, attempt, max_attempts)
                if attempt < max_attempts:
                    attempt_outcome = "retry"
                    error_type = type(exc).__name__
                    delay_t0 = time.perf_counter()
                    await asyncio.sleep(0.2 * attempt)
                    retry_delay_ms = round((time.perf_counter() - delay_t0) * 1000.0, 3)
                    continue
                error_type = "DripzoidTimeoutError"
                raise DripzoidTimeoutError() from exc
            except httpx.RequestError as exc:
                logger.warning("Dripzoid %s network error: %s", context, type(exc).__name__)
                if attempt < max_attempts:
                    attempt_outcome = "retry"
                    error_type = type(exc).__name__
                    delay_t0 = time.perf_counter()
                    await asyncio.sleep(0.2 * attempt)
                    retry_delay_ms = round((time.perf_counter() - delay_t0) * 1000.0, 3)
                    continue
                error_type = "DripzoidUpstreamError"
                raise DripzoidUpstreamError() from exc
            except Exception as exc:
                error_type = type(exc).__name__
                raise
            finally:
                metrics = current_metrics_ctx.get()
                if metrics is not None:
                    attempt_elapsed_ms = round((time.perf_counter() - attempt_t0) * 1000.0, 3)
                    attempt_duration_ms = round(max(0.0, attempt_elapsed_ms - retry_delay_ms), 3)
                    metrics.record_dripzoid_attempt(
                        context=context,
                        method=method,
                        attempt=attempt,
                        max_attempts=max_attempts,
                        attempt_duration_ms=attempt_duration_ms,
                        http_status=http_status,
                        outcome=attempt_outcome,
                        retry_delay_ms=retry_delay_ms,
                        error_type=error_type,
                    )

        raise DripzoidUpstreamError()

    # =====================================================
    # PUBLIC CATALOG & EMBEDDING ENDPOINTS
    # =====================================================

    async def embed_text(self, text: str) -> list[float]:
        data = await self._request(
            "POST",
            "/api/embed",
            context="embed_text",
            json_body={"text": text},
            idempotent=True,
        )
        embedding = data.get("embedding") if isinstance(data, dict) else None
        if not isinstance(embedding, list):
            raise DripzoidUpstreamError("Invalid embedding response from Dripzoid")
        return embedding

    async def get_kb_vectors(self) -> list[dict[str, Any]]:
        data = await self._request(
            "GET",
            "/api/vectors/kb",
            context="get_kb_vectors",
            idempotent=True,
            timeout_override=120.0,
        )
        return data.get("vectors", []) if isinstance(data, dict) else []

    async def get_product_vectors(self) -> list[dict[str, Any]]:
        data = await self._request(
            "GET",
            "/api/vectors/products",
            context="get_product_vectors",
            idempotent=True,
            timeout_override=120.0,
        )
        return data.get("vectors", []) if isinstance(data, dict) else []

    async def search_products(
        self,
        *,
        query: str,
        limit: int = 10,
        min_price: float | None = None,
        max_price: float | None = None,
        category: str | None = None,
    ) -> list[dict[str, Any]]:
        # Use GET query params because Dripzoid POST /api/products/search ignores body filters
        params: dict[str, Any] = {"query": query, "limit": min(max(limit, 1), 50)}
        if min_price is not None:
            params["minPrice"] = min_price
        if max_price is not None:
            params["maxPrice"] = max_price
        if category:
            params["category"] = category

        data = await self._request(
            "GET",
            "/api/products/search",
            context="search_products",
            params=params,
            idempotent=True,
        )
        if isinstance(data, list):
            return data
        if isinstance(data, dict):
            return data.get("products") or data.get("data") or []
        return []

    async def list_products(
        self,
        *,
        category: str | None = None,
        subcategory: str | None = None,
        min_price: float | None = None,
        max_price: float | None = None,
        search: str | None = None,
        sort: str | None = None,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        params: dict[str, Any] = {"limit": min(max(limit, 1), 50)}
        if category:
            params["category"] = category
        if subcategory:
            params["subcategory"] = subcategory
        if min_price is not None:
            params["minPrice"] = min_price
        if max_price is not None:
            params["maxPrice"] = max_price
        if search:
            params["search"] = search
        if sort:
            params["sort"] = sort

        data = await self._request(
            "GET",
            "/api/products",
            context="list_products",
            params=params,
            idempotent=True,
        )
        return data.get("products", []) if isinstance(data, dict) else []

    async def get_product_by_id(self, product_id: str) -> dict[str, Any]:
        safe_id = _validate_path_id(product_id, "product_id")
        # Dripzoid GET /api/products/:id returns raw product object on 200
        data = await self._request(
            "GET",
            f"/api/products/{safe_id}",
            context="get_product_by_id",
            idempotent=True,
        )
        if not isinstance(data, dict) or not data.get("id"):
            raise DripzoidNotFoundError("Product not found")
        return data

    # =====================================================
    # CUSTOMER JWT-PROTECTED CART ENDPOINTS
    # =====================================================

    async def get_cart(self, customer_token: str) -> list[dict[str, Any]]:
        data = await self._request(
            "GET",
            "/api/cart",
            context="get_cart",
            headers=self._customer_headers(customer_token),
            idempotent=True,
        )
        if not isinstance(data, list) or any(not isinstance(item, dict) for item in data):
            raise DripzoidUpstreamError("Unexpected cart response format from commerce service")
        return data

    async def add_to_cart(
        self,
        customer_token: str,
        *,
        product_id: str,
        quantity: int = 1,
        selected_size: str | None = None,
        selected_color: str | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "product_id": product_id,
            "quantity": quantity,
        }
        if selected_size is not None:
            payload["selectedSize"] = selected_size
        if selected_color is not None:
            payload["selectedColor"] = selected_color

        data = await self._request(
            "POST",
            "/api/cart",
            context="add_to_cart",
            headers=self._customer_headers(customer_token),
            json_body=payload,
            idempotent=False,
        )
        if not isinstance(data, dict):
            raise DripzoidUpstreamError("Unexpected add-to-cart response format from commerce service")
        return data

    async def update_cart_item(
        self,
        customer_token: str,
        *,
        cart_id: str,
        quantity: int,
    ) -> dict[str, Any]:
        safe_id = _validate_path_id(cart_id, "cart_id")
        data = await self._request(
            "PUT",
            f"/api/cart/{safe_id}",
            context="update_cart_item",
            headers=self._customer_headers(customer_token),
            json_body={"quantity": quantity},
            idempotent=False,
        )
        if not isinstance(data, dict):
            raise DripzoidUpstreamError("Unexpected update-cart response format from commerce service")
        return data

    async def remove_cart_item(
        self,
        customer_token: str,
        *,
        cart_id: str,
    ) -> dict[str, Any]:
        safe_id = _validate_path_id(cart_id, "cart_id")
        data = await self._request(
            "DELETE",
            f"/api/cart/{safe_id}",
            context="remove_cart_item",
            headers=self._customer_headers(customer_token),
            idempotent=False,
        )
        if not isinstance(data, dict):
            raise DripzoidUpstreamError("Unexpected remove-cart response format from commerce service")
        return data

    # =====================================================
    # CUSTOMER JWT-PROTECTED WISHLIST ENDPOINTS
    # =====================================================

    async def get_wishlist(self, customer_token: str) -> list[dict[str, Any]]:
        data = await self._request(
            "GET",
            "/api/wishlist",
            context="get_wishlist",
            headers=self._customer_headers(customer_token),
            idempotent=True,
        )
        if not isinstance(data, list) or any(not isinstance(item, dict) for item in data):
            raise DripzoidUpstreamError("Unexpected wishlist response format from commerce service")
        return data

    async def add_to_wishlist(
        self,
        customer_token: str,
        *,
        product_id: str,
    ) -> dict[str, Any]:
        safe_id = _validate_path_id(product_id, "product_id")
        data = await self._request(
            "POST",
            f"/api/wishlist/{safe_id}",
            context="add_to_wishlist",
            headers=self._customer_headers(customer_token),
            idempotent=False,
        )
        if not isinstance(data, dict):
            raise DripzoidUpstreamError("Unexpected add-to-wishlist response format from commerce service")
        return data

    async def remove_from_wishlist(
        self,
        customer_token: str,
        *,
        product_id: str,
    ) -> dict[str, Any]:
        safe_id = _validate_path_id(product_id, "product_id")
        data = await self._request(
            "DELETE",
            f"/api/wishlist/{safe_id}",
            context="remove_from_wishlist",
            headers=self._customer_headers(customer_token),
            idempotent=False,
        )
        if not isinstance(data, dict):
            raise DripzoidUpstreamError("Unexpected remove-wishlist response format from commerce service")
        return data

    # =====================================================
    # CUSTOMER JWT-PROTECTED ORDER ENDPOINTS
    # =====================================================

    async def get_orders(
        self,
        customer_token: str,
        *,
        page: int = 1,
        limit: int = 10,
        status: str | None = None,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {"page": page, "limit": limit}
        if status:
            params["status"] = status

        data = await self._request(
            "GET",
            "/api/user/orders",
            context="get_orders",
            headers=self._customer_headers(customer_token),
            params=params,
            idempotent=True,
        )
        if not isinstance(data, dict):
            raise DripzoidUpstreamError("Unexpected response format from commerce service")
        raw_orders = data.get("data", [])
        if raw_orders is None:
            raw_orders = []
        if not isinstance(raw_orders, list):
            raise DripzoidUpstreamError("Unexpected orders list format from commerce service")
        meta = data.get("meta")
        return {
            "orders": [_scrub_order_pii(o) for o in raw_orders if isinstance(o, dict)],
            "meta": meta if isinstance(meta, dict) else {},
        }

    async def get_order_by_id(
        self,
        customer_token: str,
        *,
        order_id: str,
    ) -> dict[str, Any]:
        safe_id = _validate_path_id(order_id, "order_id")
        data = await self._request(
            "GET",
            f"/api/user/orders/{safe_id}",
            context="get_order_by_id",
            headers=self._customer_headers(customer_token),
            idempotent=True,
        )
        if not isinstance(data, dict):
            raise DripzoidUpstreamError("Unexpected response format from commerce service")
        order = data.get("data")
        if order is None:
            raise DripzoidNotFoundError("Order not found")
        if not isinstance(order, dict):
            raise DripzoidUpstreamError("Unexpected order detail format from commerce service")
        return _scrub_order_pii(order)

    async def track_order(
        self,
        customer_token: str,
        *,
        order_id: str,
    ) -> dict[str, Any]:
        safe_id = _validate_path_id(order_id, "order_id")
        data = await self._request(
            "GET",
            f"/api/user/orders/{safe_id}/track",
            context="track_order",
            headers=self._customer_headers(customer_token),
            idempotent=True,
        )
        if not isinstance(data, dict):
            raise DripzoidUpstreamError("Unexpected tracking response format from commerce service")
        tracking = data.get("tracking")
        if tracking is None:
            return {}
        if not isinstance(tracking, dict):
            raise DripzoidUpstreamError("Unexpected tracking payload format from commerce service")
        return tracking

    # =====================================================
    # ASKDRIP CONVERSATION & MESSAGE PERSISTENCE
    # =====================================================

    async def create_conversation(
        self,
        customer_token: str,
        *,
        title: str = "New Chat",
    ) -> dict[str, Any]:
        # Verified: Dripzoid POST /api/v1/askdrip/conversations requires authenticateToken (customer JWT)
        data = await self._request(
            "POST",
            "/api/v1/askdrip/conversations",
            context="create_conversation",
            headers=self._customer_headers(customer_token),
            json_body={"title": title},
            idempotent=False,
        )
        return data.get("conversation", data) if isinstance(data, dict) else {}

    async def get_conversations(self, customer_token: str) -> list[dict[str, Any]]:
        data = await self._request(
            "GET",
            "/api/v1/askdrip/conversations",
            context="get_conversations",
            headers=self._customer_headers(customer_token),
            idempotent=True,
        )
        return data.get("conversations", []) if isinstance(data, dict) else []

    async def get_conversation_messages(
        self,
        customer_token: str,
        *,
        conversation_id: str,
    ) -> list[dict[str, Any]]:
        safe_id = _validate_path_id(conversation_id, "conversation_id")
        # Verified: Dripzoid GET /api/v1/askdrip/conversations/:id/messages requires authenticateToken
        data = await self._request(
            "GET",
            f"/api/v1/askdrip/conversations/{safe_id}/messages",
            context="get_conversation_messages",
            headers=self._customer_headers(customer_token),
            idempotent=True,
        )
        return data.get("messages", []) if isinstance(data, dict) else []

    async def save_message(
        self,
        *,
        user_id: str,
        conversation_id: str,
        role: str,
        content: str,
        model: str | None = None,
        token_count: int | None = None,
    ) -> dict[str, Any]:
        # Verified: Dripzoid POST /api/v1/askdrip/messages requires verifyInternalApi (X-Internal-Key + X-User-Id)
        return await self._request(
            "POST",
            "/api/v1/askdrip/messages",
            context="save_message",
            headers=self._internal_headers(user_id),
            json_body={
                "conversationId": conversation_id,
                "role": role,
                "content": content,
                "model": model,
                "tokenCount": token_count,
            },
            idempotent=False,
        )


dripzoid_client = DripzoidClient()
