import asyncio
import json
import logging
import unittest
from unittest.mock import MagicMock, patch

import httpx

from app.agent.metrics import RequestMetricsScope, sanitize_tool_args_metadata
from app.agent.orchestrator import run_agent_chat
from app.agent.policy import evaluate_tool_policy
from app.agent.tools import execute_automatic_tool, validate_tool_args
from app.core.auth import AuthenticatedCustomer
from app.core.config import settings
from app.core.logging import request_id_ctx
from app.integrations.dripzoid_client import (
    DripzoidAuthError,
    DripzoidClient,
    DripzoidClientError,
    DripzoidNotFoundError,
    DripzoidTimeoutError,
    DripzoidUpstreamError,
    _scrub_order_pii,
    dripzoid_client,
)
from app.integrations.groq_client import groq_client
from app.schemas.agent import GetOrderDetailsArgs, GetOrderStatusArgs, TrackOrderArgs


def _mock_response(status_code: int, body=None) -> MagicMock:
    resp = MagicMock()
    resp.status_code = status_code
    resp.json.return_value = body
    return resp


def _sample_dripzoid_order(
    *,
    order_id: str = "ord-uuid-101",
    order_number: str = "DRIP-20261203-ord-uuid-101",
    status: str = "Shipped",
    created_at: str = "2026-12-03T08:30:00.000Z",
    shipment_status: str = "In Transit",
    awb_code: str | None = "AWB998877",
    courier_name: str | None = "Delhivery",
    shiprocket_order_id: str | None = "SR-555111",
    tracking_events: list[dict] | None = None,
) -> dict:
    shipment = None
    if shipment_status is not None or shiprocket_order_id is not None or awb_code is not None:
        shipment = {
            "id": f"ship-{order_id}",
            "orderId": order_id,
            "shiprocketOrderId": shiprocket_order_id,
            "shipmentId": "SR-SHIP-99" if shiprocket_order_id else None,
            "awbCode": awb_code,
            "courierName": courier_name,
            "shipmentStatus": shipment_status,
            "pickupScheduledAt": "2026-12-03T10:00:00.000Z",
            "pickupTokenNumber": "SECRET_PICKUP_TOKEN",
            "assignedAt": "2026-12-03T09:15:00.000Z",
            "isReturn": False,
            "trackingEvents": tracking_events
            if tracking_events is not None
            else [
                {
                    "id": "evt-1",
                    "shipmentId": f"ship-{order_id}",
                    "status": "In Transit",
                    "activity": "Arrived at Hyderabad Hub",
                    "location": "Hyderabad, TS",
                    "scanTimestamp": "2026-12-03T11:00:00.000Z",
                    "createdAt": "2026-12-03T11:01:00.000Z",
                }
            ],
        }

    return {
        "id": order_id,
        "orderNumber": order_number,
        "userId": "cust-order-1",
        "status": status,
        "totalAmount": 1499.0,
        "paymentMethod": "RAZORPAY",
        "paymentDetails": {
            "paymentStatus": "captured",
            "razorpayPaymentId": "pay_secret_123",
            "card_last4": "4242",
        },
        "razorpayOrderId": "order_rzp_secret",
        "razorpayPaymentId": "pay_secret_123",
        "shippingAddress": {
            "fullName": "Private Customer",
            "phone": "9999999999",
            "address": "42 Secret Street",
            "city": "Hyderabad",
            "state": "Telangana",
            "pincode": "500001",
            "country": "India",
        },
        "deliveryDate": "2026-12-06T00:00:00.000Z",
        "createdAt": created_at,
        "updatedAt": created_at,
        "items": [
            {
                "id": "prod-1",
                "name": "Dripzoid Black Linen Shirt",
                "image": "https://cdn.dripzoid.com/shirt.jpg",
                "quantity": 1,
                "price": 1499.0,
                "options": {"color": "Black", "size": "M"},
            }
        ],
        "shipment": shipment,
    }


class TestV2OrderRetrievalAndTracking(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.customer = AuthenticatedCustomer(
            user_id="cust-order-1",
            email="buyer@dripzoid.com",
            raw_token="customer-jwt-token-xyz",
            auth_method="jwt_bearer",
        )

    def _mock_client(self, request_fn):
        dc = DripzoidClient()
        mock_http = MagicMock()
        mock_http.is_closed = False
        mock_http.request = request_fn
        dc._client = mock_http
        return dc

    async def test_client_order_history_and_detail_request_construction_and_pii_scrubbing(self):
        captured: list[tuple[str, str, dict, dict]] = []

        async def mock_request(method, url, **kwargs):
            captured.append((method, url, kwargs.get("headers") or {}, kwargs.get("params") or {}))
            if url.endswith("/api/user/orders"):
                return _mock_response(
                    200,
                    {
                        "success": True,
                        "data": [_sample_dripzoid_order()],
                        "meta": {"total": 1, "page": 1, "pages": 1, "limit": 5},
                    },
                )
            if url.endswith("/api/user/orders/ord-uuid-101"):
                return _mock_response(200, {"success": True, "data": _sample_dripzoid_order()})
            raise AssertionError(f"Unexpected URL: {method} {url}")

        dc = self._mock_client(mock_request)
        with patch.object(settings, "DRIPZOID_API_URL", "https://drz.example"):
            hist = await dc.get_orders(self.customer.raw_token, page=2, limit=5, status="Shipped")
            detail = await dc.get_order_by_id(self.customer.raw_token, order_id="ord-uuid-101")

        self.assertEqual(captured[0][0], "GET")
        self.assertEqual(captured[0][1], "https://drz.example/api/user/orders")
        self.assertEqual(captured[0][2]["Authorization"], "Bearer customer-jwt-token-xyz")
        self.assertEqual(captured[0][3], {"page": 2, "limit": 5, "status": "Shipped"})

        self.assertEqual(captured[1][0], "GET")
        self.assertEqual(captured[1][1], "https://drz.example/api/user/orders/ord-uuid-101")
        self.assertEqual(captured[1][2]["Authorization"], "Bearer customer-jwt-token-xyz")

        self.assertEqual(len(hist["orders"]), 1)
        self.assertEqual(detail["paymentStatus"], "captured")
        self.assertEqual(detail["destination"], {"city": "Hyderabad", "state": "Telangana", "pincode": "500001", "country": "India"})
        for forbidden in ("paymentDetails", "razorpayOrderId", "razorpayPaymentId", "userId"):
            self.assertNotIn(forbidden, detail)
        self.assertNotIn("phone", json.dumps(detail))
        self.assertNotIn("42 Secret Street", json.dumps(detail))
        self.assertNotIn("SECRET_PICKUP_TOKEN", json.dumps(detail))
        self.assertNotIn("SR-555111", json.dumps(detail))

    async def test_customer_identity_cannot_be_overridden_via_tool_args(self):
        # Schema drops unknown user_id/customer_id/email and uses verified customer.raw_token only
        args = validate_tool_args(
            "get_order_history",
            {"limit": 3, "user_id": "victim-999", "customer_id": "victim-999", "email": "victim@example.com"},
        )
        self.assertNotIn("user_id", args.model_dump())

        seen_tokens: list[str] = []

        async def mock_get_orders(token, **kwargs):
            seen_tokens.append(token)
            return {"orders": [], "meta": {"total": 0}}

        with patch.object(dripzoid_client, "get_orders", side_effect=mock_get_orders):
            res = await execute_automatic_tool("get_order_history", args, self.customer)

        self.assertEqual(seen_tokens, ["customer-jwt-token-xyz"])
        self.assertEqual(res["status"], "success")
        self.assertTrue(res["empty"])
        self.assertEqual(res["count"], 0)

    async def test_get_order_status_separates_statuses_and_resolves_latest_by_date(self):
        older = _scrub_order_pii(
            _sample_dripzoid_order(
                order_id="ord-older",
                order_number="DRIP-20261201-ord-older",
                status="Delivered",
                created_at="2026-12-01T08:00:00.000Z",
                shipment_status="Delivered",
            )
        )
        newest = _scrub_order_pii(
            _sample_dripzoid_order(
                order_id="ord-newest",
                order_number="DRIP-20261203-ord-newest",
                status="Packed",
                created_at="2026-12-03T10:00:00.000Z",
                shipment_status="AWB Assigned",
            )
        )

        detail_calls = 0

        async def mock_get_orders(token, **kwargs):
            # Returned unsorted deliberately to verify createdAt sorting
            return {"orders": [older, newest], "meta": {"total": 2}}

        async def mock_get_order_by_id(token, *, order_id):
            nonlocal detail_calls
            detail_calls += 1
            return newest

        turn_cache: dict = {}
        with patch.object(dripzoid_client, "get_orders", side_effect=mock_get_orders):
            with patch.object(dripzoid_client, "get_order_by_id", side_effect=mock_get_order_by_id):
                status_res = await execute_automatic_tool(
                    "get_order_status",
                    validate_tool_args("get_order_status", {}),
                    self.customer,
                    turn_cache=turn_cache,
                )
                details_res = await execute_automatic_tool(
                    "get_order_details",
                    validate_tool_args("get_order_details", {"order_id_or_number": "latest"}),
                    self.customer,
                    turn_cache=turn_cache,
                )

        # Orders list already has full detail fields -> 0 redundant get_order_by_id calls
        self.assertEqual(detail_calls, 0)
        self.assertEqual(status_res["status"], "success")
        self.assertEqual(status_res["order_id"], "ord-newest")
        self.assertEqual(status_res["order_status"], "Packed")
        self.assertEqual(status_res["shipment_status"], "AWB Assigned")
        self.assertTrue(status_res["can_cancel"])
        self.assertIn("Packed", status_res["status_explanation"])
        self.assertIn("AWB Assigned", status_res["status_explanation"])
        self.assertEqual(details_res["order"]["id"], "ord-newest")
        self.assertNotIn("can_cancel", details_res["order"])

    async def test_track_order_live_extraction_missing_shipment_and_upstream_errors(self):
        # 1. Live Shiprocket tracking extraction
        live_order = _scrub_order_pii(_sample_dripzoid_order())
        live_payload = {
            "tracking_data": {
                "track_status": 1,
                "track_url": "https://shiprocket.co/tracking/AWB998877",
                "etd": "2026-12-06 18:00:00",
                "shipment_track": [
                    {
                        "awb_code": "AWB998877",
                        "courier_name": "Delhivery Air",
                        "current_status": "Out For Delivery",
                        "pickup_date": "2026-12-03 10:15:00",
                    }
                ],
                "shipment_track_activities": [
                    {
                        "date": "2026-12-03 14:20:00",
                        "sr-status-label": "OUT FOR DELIVERY",
                        "activity": "Out for delivery with runner",
                        "location": "Madhapur, Hyderabad",
                    }
                ],
            }
        }

        with patch.object(dripzoid_client, "get_order_by_id", return_value=live_order):
            with patch.object(dripzoid_client, "track_order", return_value=live_payload):
                res = await execute_automatic_tool(
                    "track_order",
                    TrackOrderArgs(order_id_or_number="ord-uuid-101"),
                    self.customer,
                )

        self.assertEqual(res["status"], "success")
        self.assertTrue(res["tracking_available"])
        ts = res["tracking_summary"]
        self.assertEqual(ts["tracking_number"], "AWB998877")
        self.assertEqual(ts["courier_name"], "Delhivery Air")
        self.assertEqual(ts["tracking_url"], "https://shiprocket.co/tracking/AWB998877")
        self.assertEqual(ts["shipment_status"], "Out For Delivery")
        self.assertEqual(ts["latest_event"]["location"], "Madhapur, Hyderabad")
        self.assertEqual(ts["timestamps"]["pickup_date"], "2026-12-03 10:15:00")

        # 2. Missing shipment / not yet created -> clean unavailable without fake URLs or numbers
        no_ship_order = _scrub_order_pii(
            _sample_dripzoid_order(
                order_id="ord-noship",
                status="Confirmed",
                shipment_status="Confirmed",
                awb_code=None,
                courier_name=None,
                shiprocket_order_id=None,
                tracking_events=[],
            )
        )
        track_mock = MagicMock()
        with patch.object(dripzoid_client, "get_order_by_id", return_value=no_ship_order):
            with patch.object(dripzoid_client, "track_order", track_mock):
                res_no_ship = await execute_automatic_tool(
                    "track_order",
                    TrackOrderArgs(order_id_or_number="ord-noship"),
                    self.customer,
                )
        track_mock.assert_not_called()
        self.assertEqual(res_no_ship["status"], "unavailable")
        self.assertFalse(res_no_ship["tracking_available"])
        self.assertIn("not created yet", res_no_ship["reason"].lower())
        self.assertIsNone(res_no_ship["tracking_summary"]["tracking_url"])
        self.assertIsNone(res_no_ship["tracking_summary"]["tracking_number"])

        # 3. Invalid HTTP 401 token on /track -> returns "error", NOT masked as "unavailable"
        from app.integrations.dripzoid_client import DripzoidAuthError

        with patch.object(dripzoid_client, "get_order_by_id", return_value=live_order):
            with patch.object(dripzoid_client, "track_order", side_effect=DripzoidAuthError("Token expired", status_code=401)):
                res_auth = await execute_automatic_tool(
                    "track_order",
                    TrackOrderArgs(order_id_or_number="ord-uuid-101"),
                    self.customer,
                )
        self.assertEqual(res_auth["status"], "error")
        self.assertIn("expired", res_auth["error"].lower())

    async def test_client_invalid_payload_ownership_404_and_timeout_handling(self):
        # Non-JSON HTTP 200 payload, non-dict JSON, non-list data, 401/403 AuthError, 404, Timeout
        async def weird_request(method, url, **kwargs):
            if url.endswith("/api/user/orders"):
                return _mock_response(200, "unexpected-string")
            if url.endswith("/api/user/orders/bad-data-list"):
                return _mock_response(200, {"success": True, "data": "not-a-dict"})
            if url.endswith("/api/user/orders/auth-fail"):
                return _mock_response(401, {"success": False, "message": "Invalid token"})
            if url.endswith("/api/user/orders/other-cust-ord"):
                return _mock_response(404, {"success": False, "message": "Order not found"})
            if url.endswith("/api/user/orders/non-json/track"):
                bad_json = MagicMock()
                bad_json.status_code = 200
                bad_json.json.side_effect = ValueError("Invalid JSON body")
                return bad_json
            raise httpx.TimeoutException("timeout")

        async def fast_sleep(_):
            return None

        dc = self._mock_client(weird_request)
        with patch.object(settings, "DRIPZOID_API_URL", "https://drz.example"):
            # Malformed non-dict list payload raises DripzoidUpstreamError (never fake empty)
            with self.assertRaises(DripzoidUpstreamError):
                await dc.get_orders(self.customer.raw_token)

            with self.assertRaises(DripzoidUpstreamError):
                await dc.get_order_by_id(self.customer.raw_token, order_id="bad-data-list")

            with self.assertRaises(DripzoidAuthError):
                await dc.get_order_by_id(self.customer.raw_token, order_id="auth-fail")

            with self.assertRaises(DripzoidNotFoundError):
                await dc.get_order_by_id(self.customer.raw_token, order_id="other-cust-ord")

            # Malformed JSON response on 200 raises DripzoidUpstreamError cleanly
            with self.assertRaises(DripzoidUpstreamError):
                await dc.track_order(self.customer.raw_token, order_id="non-json")

            with patch("app.integrations.dripzoid_client.asyncio.sleep", side_effect=fast_sleep):
                with self.assertRaises(DripzoidTimeoutError):
                    await dc.track_order(self.customer.raw_token, order_id="ord-uuid-101")

        # Invalid JWT on get_orders raises DripzoidAuthError and tool returns status="error" (never empty list)
        async def auth_401_orders(method, url, **kwargs):
            return _mock_response(401, {"message": "Token expired"})

        dc_401 = self._mock_client(auth_401_orders)
        with patch.object(settings, "DRIPZOID_API_URL", "https://drz.example"):
            with patch.object(dripzoid_client, "get_orders", side_effect=dc_401.get_orders):
                res_401 = await execute_automatic_tool(
                    "get_order_history",
                    validate_tool_args("get_order_history", {}),
                    self.customer,
                )
        self.assertEqual(res_401["status"], "error")
        self.assertIn("expired", res_401["error"].lower())

    async def test_order_resolution_multipage_timestamps_partial_suffix_and_truncation(self):
        # Multipage orders: 20 on page 1, newest actually on page 2 -> sorted latest + recent scan finds older DRIP
        page1 = [
            _scrub_order_pii(
                _sample_dripzoid_order(
                    order_id=f"ord-p1-{i}",
                    order_number=f"DRIP-20261202-{i:03d}",
                    created_at=f"2026-12-02T{i:02d}:00:00.000Z",
                )
            )
            for i in range(20)
        ]
        page2 = [
            _scrub_order_pii(
                _sample_dripzoid_order(
                    order_id="ord-p2-newest",
                    order_number="DRIP-20261203-LATEST",
                    created_at="2026-12-03T12:00:00.000Z",
                    status="Delivered",
                    shipment_status="Delivered",
                )
            ),
            _scrub_order_pii(
                _sample_dripzoid_order(
                    order_id="ord-p2-old",
                    order_number="DRIP-20261115-OLD99",
                    created_at="2026-11-15T09:00:00.000Z",
                )
            ),
        ]

        async def mock_paged_orders(token, *, page=1, limit=10, status=None):
            if page == 1:
                return {"orders": page1, "meta": {"total": 20, "page": 1, "pages": 1}}
            if page == 2:
                return {"orders": page2, "meta": {"total": 2, "page": 2, "pages": 1}}
            return {"orders": [], "meta": {"total": 0, "page": page, "pages": 1}}

        turn_cache: dict = {}
        with patch.object(dripzoid_client, "get_orders", side_effect=mock_paged_orders):
            latest_res = await execute_automatic_tool(
                "get_order_details",
                GetOrderDetailsArgs(order_id_or_number="latest"),
                self.customer,
                turn_cache=turn_cache,
            )
            # Subsequent DRIP lookup in same turn searches beyond initial page
            older_res = await execute_automatic_tool(
                "get_order_details",
                GetOrderDetailsArgs(order_id_or_number="DRIP-20261115-OLD99"),
                self.customer,
                turn_cache=turn_cache,
            )
            hist_res = await execute_automatic_tool(
                "get_order_history",
                validate_tool_args("get_order_history", {"limit": 20}),
                self.customer,
                turn_cache=turn_cache,
            )

        self.assertEqual(latest_res["order"]["id"], "ord-p2-newest")
        self.assertNotIn("can_cancel", latest_res["order"])
        self.assertEqual(older_res["order"]["id"], "ord-p2-old")
        self.assertTrue(hist_res["history_truncated"])

        # Unique partial suffix resolves when exact UUID lookup returns 404
        with patch.object(dripzoid_client, "get_order_by_id", side_effect=DripzoidNotFoundError("Order not found")):
            with patch.object(dripzoid_client, "get_orders", side_effect=mock_paged_orders):
                suffix_res = await execute_automatic_tool(
                    "get_order_details",
                    GetOrderDetailsArgs(order_id_or_number="OLD99"),
                    self.customer,
                )
        self.assertEqual(suffix_res["status"], "success")
        self.assertEqual(suffix_res["order"]["id"], "ord-p2-old")

        # Missing or invalid createdAt across multiple orders -> ambiguous instead of arbitrary pick
        bad_ts_orders = [
            _scrub_order_pii(_sample_dripzoid_order(order_id="o1", order_number="DRIP-20261201-1", created_at="not-a-date")),
            _scrub_order_pii(_sample_dripzoid_order(order_id="o2", order_number="DRIP-20261202-2", created_at="2026-12-02T10:00:00Z")),
        ]
        bad_ts_orders[0]["createdAt"] = None
        with patch.object(dripzoid_client, "get_orders", return_value={"orders": bad_ts_orders, "meta": {"total": 2}}):
            ambig_latest = await execute_automatic_tool(
                "get_order_status",
                GetOrderStatusArgs(order_id_or_number="latest"),
                self.customer,
            )
        self.assertEqual(ambig_latest["status"], "error")
        self.assertTrue(ambig_latest["ambiguous"])

    async def test_turn_cache_isolation_across_customers_turns_orders_and_failures(self):
        cust_a = AuthenticatedCustomer(user_id="cust-A", email="a@d.com", raw_token="jwt-token-AAA", auth_method="jwt_bearer")
        cust_b = AuthenticatedCustomer(user_id="cust-B", email="b@d.com", raw_token="jwt-token-BBB", auth_method="jwt_bearer")

        order_a = _scrub_order_pii(_sample_dripzoid_order(order_id="ord-A", order_number="DRIP-20261203-A"))
        order_b = _scrub_order_pii(_sample_dripzoid_order(order_id="ord-B", order_number="DRIP-20261203-B"))
        shared_cache: dict = {}

        async def mock_by_id(token, *, order_id):
            if token == "jwt-token-AAA" and order_id == "ord-A":
                return order_a
            if token == "jwt-token-BBB" and order_id == "ord-B":
                return order_b
            if token == "jwt-token-BBB" and order_id == "ord-A":
                raise DripzoidNotFoundError("Order not found")
            raise DripzoidNotFoundError("Order not found")

        track_attempts = 0

        async def flaky_track(token, *, order_id):
            nonlocal track_attempts
            track_attempts += 1
            if track_attempts == 1:
                raise DripzoidTimeoutError("timeout")
            return {"tracking_data": {"track_url": "https://shiprocket.co/tracking/AWB998877"}}

        async def noop_sleep(_):
            return None

        async def mock_orders_scoped(token, **kwargs):
            if token == "jwt-token-AAA":
                return {"orders": [order_a], "meta": {"total": 1}}
            if token == "jwt-token-BBB":
                return {"orders": [order_b], "meta": {"total": 1}}
            return {"orders": [], "meta": {"total": 0}}

        with patch.object(dripzoid_client, "get_orders", side_effect=mock_orders_scoped):
            with patch.object(dripzoid_client, "get_order_by_id", side_effect=mock_by_id):
                res_a = await execute_automatic_tool("get_order_details", GetOrderDetailsArgs(order_id_or_number="ord-A"), cust_a, turn_cache=shared_cache)
                res_b = await execute_automatic_tool("get_order_details", GetOrderDetailsArgs(order_id_or_number="ord-B"), cust_b, turn_cache=shared_cache)
                res_b_cross = await execute_automatic_tool("get_order_details", GetOrderDetailsArgs(order_id_or_number="ord-A"), cust_b, turn_cache=shared_cache)

                self.assertEqual(res_a["order"]["id"], "ord-A")
                self.assertEqual(res_b["order"]["id"], "ord-B")
                self.assertEqual(res_b_cross["status"], "error")  # Cust B MUST NOT read Cust A's cached ord-A!

                # Failed tracking response must NOT be cached across calls
                with patch("app.integrations.dripzoid_client.asyncio.sleep", side_effect=noop_sleep):
                    with patch.object(dripzoid_client, "track_order", side_effect=flaky_track):
                        t_fail = await execute_automatic_tool("track_order", TrackOrderArgs(order_id_or_number="ord-A"), cust_a, turn_cache=shared_cache)
                        t_ok = await execute_automatic_tool("track_order", TrackOrderArgs(order_id_or_number="ord-A"), cust_a, turn_cache=shared_cache)
                        t_b = await execute_automatic_tool("track_order", TrackOrderArgs(order_id_or_number="ord-B"), cust_b, turn_cache=shared_cache)

                self.assertEqual(t_fail["status"], "unavailable")
                self.assertEqual(t_ok["status"], "success")
                self.assertEqual(track_attempts, 3)  # cust_a retry + cust_b distinct request
                self.assertEqual(t_b["order_id"], "ord-B")

        # Separate agent turns never share cache
        turn_calls = 0

        async def count_orders(token, **kwargs):
            nonlocal turn_calls
            turn_calls += 1
            return {"orders": [order_a], "meta": {"total": 1}}

        for _ in range(2):
            turns = iter([
                {"choices": [{"message": {"role": "assistant", "content": "", "tool_calls": [{"id": "c", "function": {"name": "get_order_status", "arguments": "{}"}}]}}]},
                {"choices": [{"message": {"role": "assistant", "content": "Order A is Shipped."}}]},
            ])
            with patch.object(dripzoid_client, "get_conversation_messages", return_value=[]):
                with patch.object(dripzoid_client, "save_message", return_value={"success": True}):
                    with patch.object(dripzoid_client, "get_orders", side_effect=count_orders):
                        with patch.object(groq_client, "chat_completions", side_effect=lambda **kw: next(turns)):
                            await run_agent_chat(prompt="Where is my order?", customer=cust_a, conversation_id="conv-x")
        self.assertEqual(turn_calls, 2)

    async def test_tracking_parser_variants_event_sorting_bad_urls_missing_awb_and_delivered(self):
        # 1. Chronological events sorted newest-first, alternate data.tracking_data wrapper, invalid URL rejected
        order_delivered = _scrub_order_pii(
            _sample_dripzoid_order(
                order_id="ord-deliv",
                status="Delivered",
                shipment_status="Delivered",
                tracking_events=[],
            )
        )
        alt_payload = {
            "data": {
                "tracking_data": {
                    "track_url": "javascript:alert(1)",
                    "shipment_track": {
                        "awb_code": "AWB112233",
                        "courier_name": "BlueDart",
                        "current_status": "Delivered",
                        "delivered_date": "2026-12-03 18:00:00",
                    },
                    "shipment_track_activities": [
                        {"date": "2026-12-02 09:00:00", "status": "Shipped", "activity": "Picked up", "location": "Mumbai"},
                        {"status": "Info", "activity": "No timestamp event"},
                        {"date": "2026-12-03 18:00:00", "status": "Delivered", "activity": "Delivered to recipient", "location": "Hyderabad"},
                    ],
                }
            }
        }
        with patch.object(dripzoid_client, "get_order_by_id", return_value=order_delivered):
            with patch.object(dripzoid_client, "track_order", return_value=alt_payload):
                res_alt = await execute_automatic_tool("track_order", TrackOrderArgs(order_id_or_number="ord-deliv"), self.customer)

        self.assertEqual(res_alt["status"], "success")
        self.assertNotIn("tracking", res_alt)  # Raw Shiprocket payload not forwarded to Groq
        ts = res_alt["tracking_summary"]
        self.assertIsNone(ts["tracking_url"])  # javascript: URL rejected safely
        self.assertEqual(ts["shipment_status"], "Delivered")
        self.assertEqual(ts["timestamps"]["delivered_at"], "2026-12-03 18:00:00")
        self.assertEqual(ts["latest_event"]["status"], "Delivered")  # Sorted newest-first!
        self.assertEqual(len(ts["events"]), 3)

        # 2. Shipment created (shiprocketOrderId set) but AWB missing and no tracking events yet
        order_no_awb = _scrub_order_pii(
            _sample_dripzoid_order(
                order_id="ord-no-awb",
                status="Confirmed",
                shipment_status="Confirmed",
                awb_code=None,
                courier_name=None,
                shiprocket_order_id="SR-999",
                tracking_events=[],
            )
        )
        with patch.object(dripzoid_client, "get_order_by_id", return_value=order_no_awb):
            with patch.object(dripzoid_client, "track_order", return_value={"tracking_data": {}}):
                res_no_awb = await execute_automatic_tool("track_order", TrackOrderArgs(order_id_or_number="ord-no-awb"), self.customer)
        self.assertEqual(res_no_awb["status"], "success")
        self.assertFalse(res_no_awb["awb_assigned"])
        self.assertFalse(res_no_awb["has_tracking_events"])
        self.assertIn("not available from the courier yet", res_no_awb["note"].lower())

        # Internal shipment row ID / event ID stripped cleanly in serialized output
        serialized = json.dumps(res_alt)
        self.assertNotIn("ship-ord-deliv", serialized)
        self.assertNotIn("SECRET_PICKUP_TOKEN", serialized)

    async def test_agent_integration_flows_guest_blocking_cross_customer_ambiguity_and_metrics(self):
        # 1. Guest denied on order tools via policy AND full orchestrator run
        self.assertFalse(evaluate_tool_policy("get_order_history", None).allowed)
        self.assertFalse(evaluate_tool_policy("get_order_details", None).allowed)
        self.assertFalse(evaluate_tool_policy("get_order_status", None).allowed)
        self.assertFalse(evaluate_tool_policy("track_order", None).allowed)

        guest_turns = iter([
            {
                "choices": [{
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [{"id": "g1", "function": {"name": "track_order", "arguments": "{}"}}],
                    }
                }]
            },
            {"choices": [{"message": {"role": "assistant", "content": "Please sign in to check or track your orders."}}]},
        ])
        with patch.object(groq_client, "chat_completions", side_effect=lambda **kw: next(guest_turns)):
            guest_res = await run_agent_chat(prompt="Track my order", customer=None)
        self.assertTrue(guest_res.success)
        self.assertEqual(guest_res.tool_results[0].status, "blocked")

        # 2. Authenticated latest order status + tracking in one turn reuses turn cache & preserves metrics
        order_obj = _scrub_order_pii(_sample_dripzoid_order(order_id="ord-turn-1", order_number="DRIP-20261203-ord-turn-1"))
        get_orders_calls = 0
        track_calls = 0

        async def mock_get_orders(token, **kwargs):
            nonlocal get_orders_calls
            get_orders_calls += 1
            return {"orders": [order_obj], "meta": {"total": 1}}

        async def mock_track(token, *, order_id):
            nonlocal track_calls
            track_calls += 1
            return {
                "tracking_data": {
                    "track_url": "https://shiprocket.co/tracking/AWB998877",
                    "shipment_track": [{"awb_code": "AWB998877", "courier_name": "Delhivery", "current_status": "In Transit"}],
                    "shipment_track_activities": [{"date": "2026-12-03 11:00:00", "status": "In Transit", "activity": "Arrived at Hyderabad Hub", "location": "Hyderabad"}],
                }
            }

        auth_turns = iter([
            {
                "choices": [{
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {"id": "a1", "function": {"name": "get_order_status", "arguments": "{}"}},
                            {"id": "a2", "function": {"name": "track_order", "arguments": json.dumps({"order_id_or_number": "latest"})}},
                        ],
                    }
                }]
            },
            {
                "choices": [{
                    "message": {
                        "role": "assistant",
                        "content": "Order DRIP-20261203-ord-turn-1 is Shipped (In Transit) via Delhivery (AWB998877).",
                    }
                }]
            },
        ])

        tok = request_id_ctx.set("req-order-turn-1")
        try:
            with patch.object(dripzoid_client, "get_conversation_messages", return_value=[]):
                with patch.object(dripzoid_client, "save_message", return_value={"success": True}):
                    with patch.object(dripzoid_client, "get_orders", side_effect=mock_get_orders):
                        with patch.object(dripzoid_client, "track_order", side_effect=mock_track):
                            with patch.object(groq_client, "chat_completions", side_effect=lambda **kw: next(auth_turns)):
                                auth_res = await run_agent_chat(
                                    prompt="What is the status and tracking for my latest order?",
                                    customer=self.customer,
                                    conversation_id="conv-order-1",
                                )
        finally:
            request_id_ctx.reset(tok)

        self.assertTrue(auth_res.success)
        self.assertEqual(get_orders_calls, 1)  # Cached across status + track in one turn!
        self.assertEqual(track_calls, 1)
        self.assertEqual(auth_res.tool_results[0].status, "success")
        self.assertEqual(auth_res.tool_results[1].status, "success")
        self.assertEqual(sanitize_tool_args_metadata("track_order", TrackOrderArgs(order_id_or_number=None)), {"is_drip_number": False})

        # 3. Groq invalid args + cross-customer order 404 + ambiguous reference
        ord_a = _scrub_order_pii(_sample_dripzoid_order(order_id="ord-abc-1", order_number="DRIP-20261201-ABCD"))
        ord_b = _scrub_order_pii(_sample_dripzoid_order(order_id="ord-abc-2", order_number="DRIP-20261202-ABCD"))

        async def mock_not_found_by_id(token, *, order_id):
            raise DripzoidNotFoundError("Order not found")

        async def mock_ambiguous_orders(token, **kwargs):
            return {"orders": [ord_a, ord_b], "meta": {"total": 2}}

        edge_turns = iter([
            {
                "choices": [{
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {"id": "e1", "function": {"name": "get_order_details", "arguments": json.dumps({"order_id_or_number": "../etc/passwd"})}},
                            {"id": "e2", "function": {"name": "get_order_details", "arguments": json.dumps({"order_id_or_number": "other-cust-order-99"})}},
                            {"id": "e3", "function": {"name": "get_order_details", "arguments": json.dumps({"order_id_or_number": "ABCD"})}},
                        ],
                    }
                }]
            },
            {
                "choices": [{
                    "message": {
                        "role": "assistant",
                        "content": "Which order did you mean: DRIP-20261201-ABCD or DRIP-20261202-ABCD?",
                    }
                }]
            },
        ])

        with patch.object(dripzoid_client, "get_conversation_messages", return_value=[]):
            with patch.object(dripzoid_client, "save_message", return_value={"success": True}):
                with patch.object(dripzoid_client, "get_order_by_id", side_effect=mock_not_found_by_id):
                    with patch.object(dripzoid_client, "get_orders", side_effect=mock_ambiguous_orders):
                        with patch.object(groq_client, "chat_completions", side_effect=lambda **kw: next(edge_turns)):
                            edge_res = await run_agent_chat(
                                prompt="Check order ABCD",
                                customer=self.customer,
                                conversation_id="conv-order-2",
                            )

        self.assertTrue(edge_res.success)
        self.assertEqual(edge_res.tool_results[0].status, "error")  # Invalid ../etc/passwd rejected
        self.assertEqual(edge_res.tool_results[1].status, "error")  # Cross-customer 404 safe error
        self.assertEqual(edge_res.tool_results[2].status, "error")
        self.assertTrue(edge_res.tool_results[2].data.get("ambiguous"))
        self.assertEqual(len(edge_res.tool_results[2].data.get("candidates", [])), 2)


if __name__ == "__main__":
    unittest.main()
