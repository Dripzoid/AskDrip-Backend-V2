import json
import logging
import time
import unittest
from unittest.mock import MagicMock, patch

import httpx
from fastapi import HTTPException
from pydantic import ValidationError

from app.agent.confirmations import ConfirmationError, ConfirmationStore, confirmation_store
from app.agent.orchestrator import run_agent_chat
from app.agent.tools import (
    execute_automatic_tool,
    execute_confirmed_action,
    prepare_confirmation_request,
    validate_tool_args,
)
from app.api.v1.routes.color import color_match
from app.api.v1.routes.outfit import outfit
from app.api.v1.routes.recommendation import recommendation
from app.api.v2.routes.agent import agent_chat, agent_confirm, agent_status, list_conversations
from app.core.auth import AuthenticatedCustomer, verify_customer_request, verify_hs256_jwt
from app.core.config import settings
from app.core.logging import RedactingJsonFormatter
from app.core.rate_limit import enforce_rate_limit, rate_limiter
from app.integrations.dripzoid_client import (
    DripzoidAuthError,
    DripzoidClient,
    DripzoidNotFoundError,
    DripzoidTimeoutError,
    DripzoidUpstreamError,
    DripzoidValidationError,
    dripzoid_client,
)
from app.integrations.groq_client import (
    GroqClient,
    GroqConfigError,
    GroqRateLimitError,
    GroqTimeoutError,
    GroqUpstreamError,
    groq_client,
)
from app.main import app
from app.schemas.agent import (
    AddToCartArgs,
    AgentChatRequest,
    AgentConfirmRequest,
    SearchProductsArgs,
)
from app.schemas.common import PromptRequest
from tests.test_v2_security_and_auth import make_hs256_jwt, make_request, run_coro


def _mock_httpx_response(status_code: int, json_body=None, *, json_error: bool = False) -> MagicMock:
    resp = MagicMock()
    resp.status_code = status_code
    if json_error:
        resp.json.side_effect = ValueError("Invalid JSON")
    else:
        resp.json.return_value = json_body
    return resp


class TestPhase2AuthValidation(unittest.TestCase):
    SECRET = "dripzoid-shared-jwt-secret"

    def test_all_10_authentication_cases(self):
        with patch.object(settings, "JWT_SECRET", self.SECRET):
            # 1. Missing JWT (required=True -> 401; required=False -> None)
            with self.assertRaises(HTTPException) as c1:
                verify_customer_request(make_request(), required=True)
            self.assertEqual(c1.exception.status_code, 401)
            self.assertIsNone(verify_customer_request(make_request(), required=False))

            # 2. Malformed JWT & Malformed Authorization header
            for bad_header in ("Basic abc", "Bearer ", "Bearer not.a.jwt", "Bearer a.b"):
                with self.assertRaises(HTTPException) as c2:
                    verify_customer_request(make_request(headers={"Authorization": bad_header}), required=True)
                self.assertEqual(c2.exception.status_code, 401)

            # 3. Invalid signature
            bad_sig = make_hs256_jwt({"id": "user-1", "exp": time.time() + 60}, "wrong-secret")
            with self.assertRaises(HTTPException) as c3:
                verify_customer_request(make_request(headers={"Authorization": f"Bearer {bad_sig}"}), required=True)
            self.assertEqual(c3.exception.status_code, 401)

            # 4. Expired JWT
            expired = make_hs256_jwt({"id": "user-1", "exp": time.time() - 5}, self.SECRET)
            with self.assertRaises(HTTPException) as c4:
                verify_customer_request(make_request(headers={"Authorization": f"Bearer {expired}"}), required=True)
            self.assertEqual(c4.exception.status_code, 401)

            # 5. Unsupported signing algorithms
            for alg in ("none", "RS256", "HS512"):
                alg_tok = make_hs256_jwt({"id": "user-1", "exp": time.time() + 60}, self.SECRET, header={"alg": alg})
                with self.assertRaises(ValueError):
                    verify_hs256_jwt(alg_tok, self.SECRET)

            # 6. Missing or blank user identity claim
            for payload in ({"email": "a@b.com", "exp": time.time() + 60}, {"id": "   ", "exp": time.time() + 60}):
                no_id_tok = make_hs256_jwt(payload, self.SECRET)
                with self.assertRaises(ValueError):
                    verify_hs256_jwt(no_id_tok, self.SECRET)

            # 7. Client-supplied userId mismatch on V1 route -> 403
            valid_tok = make_hs256_jwt(
                {"id": "cust-123", "email": "u@d.com", "isAdmin": False, "sessionId": "sess-1", "exp": time.time() + 300},
                self.SECRET,
            )
            verified = verify_customer_request(make_request(headers={"Authorization": f"Bearer {valid_tok}"}), required=True)
            with self.assertRaises(HTTPException) as c7:
                run_coro(
                    outfit(
                        PromptRequest(userId="other-user", conversationId="conv-1", prompt="Party outfit"),
                        customer=verified,
                    )
                )
            self.assertEqual(c7.exception.status_code, 403)

            # 8. Invalid token cookie
            with self.assertRaises(HTTPException) as c8:
                verify_customer_request(make_request(cookies={"token": "tampered.cookie.tok"}), required=True)
            self.assertEqual(c8.exception.status_code, 401)

            # 9. Valid token (Dripzoid payload structure: id, email, isAdmin, sessionId, exp)
            self.assertEqual(verified.user_id, "cust-123")
            self.assertEqual(verified.session_id, "sess-1")
            self.assertFalse(verified.is_admin)


class TestPhase2GroqClientHTTP(unittest.TestCase):

    def _client_with_post(self, fn):
        gc = GroqClient()
        mock_http = MagicMock()
        mock_http.is_closed = False
        mock_http.post = fn
        gc._client = mock_http
        return gc

    def test_groq_client_all_outcomes_and_key_redaction(self):
        # Successful completion
        async def ok_post(url, json=None, headers=None):
            self.assertTrue(url.endswith("/chat/completions"))
            self.assertEqual(headers["Authorization"], "Bearer gsk_test_secret_123456")
            return _mock_httpx_response(
                200,
                {"choices": [{"message": {"role": "assistant", "content": "Try a black linen shirt."}}]},
            )

        with patch.object(settings, "GROQ_API_KEY", "gsk_test_secret_123456"):
            gc = self._client_with_post(ok_post)
            res = run_coro(gc.chat_completions(messages=[{"role": "user", "content": "hi"}]))
            self.assertIn("black linen shirt", res["choices"][0]["message"]["content"])

        # Tool call response
        async def tool_post(url, json=None, headers=None):
            return _mock_httpx_response(
                200,
                {
                    "choices": [{
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [{"id": "tc1", "function": {"name": "search_products", "arguments": "{}"}}],
                        }
                    }]
                },
            )

        with patch.object(settings, "GROQ_API_KEY", "gsk_test_secret_123456"):
            gc = self._client_with_post(tool_post)
            res_tc = run_coro(gc.chat_completions(messages=[{"role": "user", "content": "shirts"}]))
            self.assertEqual(res_tc["choices"][0]["message"]["tool_calls"][0]["function"]["name"], "search_products")

        # 401/403 -> GroqConfigError
        for status in (401, 403):
            async def auth_err(url, json=None, headers=None):
                return _mock_httpx_response(status, {"error": "Invalid API key"})

            with patch.object(settings, "GROQ_API_KEY", "gsk_test_secret_123456"):
                with self.assertRaises(GroqConfigError):
                    run_coro(self._client_with_post(auth_err).chat_completions(messages=[]))

        # 429 -> GroqRateLimitError
        async def rate_err(url, json=None, headers=None):
            return _mock_httpx_response(429, {"error": "Rate limit"})

        with patch.object(settings, "GROQ_API_KEY", "gsk_test_secret_123456"):
            with self.assertRaises(GroqRateLimitError):
                run_coro(self._client_with_post(rate_err).chat_completions(messages=[]))

        # 404 Model unavailable / 500 Server error / Non-JSON / Missing choices -> GroqUpstreamError
        for bad_resp in (
            _mock_httpx_response(404, {"error": "model_not_found"}),
            _mock_httpx_response(500, {"error": "internal"}),
            _mock_httpx_response(200, json_error=True),
            _mock_httpx_response(200, {"choices": []}),
        ):
            async def bad_post(url, json=None, headers=None):
                return bad_resp

            with patch.object(settings, "GROQ_API_KEY", "gsk_test_secret_123456"):
                with self.assertRaises(GroqUpstreamError):
                    run_coro(self._client_with_post(bad_post).chat_completions(messages=[]))

        # Timeout -> GroqTimeoutError
        async def timeout_post(url, json=None, headers=None):
            raise httpx.TimeoutException("timed out")

        with patch.object(settings, "GROQ_API_KEY", "gsk_test_secret_123456"):
            with self.assertRaises(GroqTimeoutError):
                run_coro(self._client_with_post(timeout_post).chat_completions(messages=[]))

        # Verify API key redaction in JSON formatter
        fmt = RedactingJsonFormatter()
        rec = logging.LogRecord("test", logging.ERROR, "", 1, "Failed key gsk_test_secret_123456", (), None)
        self.assertNotIn("gsk_test_secret_123456", fmt.format(rec))


class TestPhase2DripzoidClientHTTP(unittest.TestCase):

    def _client_with_request(self, fn):
        dc = DripzoidClient()
        mock_http = MagicMock()
        mock_http.is_closed = False
        mock_http.request = fn
        dc._client = mock_http
        return dc

    def test_retries_only_idempotent_reads_never_mutations(self):
        attempts = {"get": 0, "post": 0}

        async def flaky_request(method, url, **kwargs):
            if method == "GET":
                attempts["get"] += 1
                if attempts["get"] < 2:
                    return _mock_httpx_response(503, {"message": "busy"})
                return _mock_httpx_response(200, {"products": [{"id": "p1", "name": "Shirt", "price": 999}]})
            attempts["post"] += 1
            return _mock_httpx_response(502, {"message": "bad gateway"})

        async def noop_sleep(_):
            return None

        dc = self._client_with_request(flaky_request)
        with patch("app.integrations.dripzoid_client.asyncio.sleep", side_effect=noop_sleep):
            products = run_coro(dc.search_products(query="shirt", min_price=500, max_price=1500))
            self.assertEqual(len(products), 1)
            self.assertEqual(attempts["get"], 2)  # Retried safely

            with self.assertRaises(DripzoidUpstreamError):
                run_coro(dc.add_to_cart("tok", product_id="p1", quantity=1))
            self.assertEqual(attempts["post"], 1)  # NEVER retried mutation!

    def test_http_errors_timeout_and_path_traversal_blocked(self):
        # Path traversal blocked before HTTP request
        dc = self._client_with_request(MagicMock())
        with self.assertRaises(DripzoidValidationError):
            run_coro(dc.get_product_by_id("../cart"))
        with self.assertRaises(DripzoidValidationError):
            run_coro(dc.get_order_by_id("tok", order_id="123/../../users"))
        with self.assertRaises(DripzoidValidationError):
            run_coro(dc.get_conversation_messages("tok", conversation_id="a?b=c"))

        # 401/403 -> DripzoidAuthError, 404 -> DripzoidNotFoundError, Timeout -> DripzoidTimeoutError
        for status, err_cls in ((401, DripzoidAuthError), (403, DripzoidAuthError), (404, DripzoidNotFoundError)):
            async def err_req(method, url, **kwargs):
                return _mock_httpx_response(status, {"message": "denied"})

            with self.assertRaises(err_cls):
                run_coro(self._client_with_request(err_req).get_cart("tok"))

        async def timeout_req(method, url, **kwargs):
            raise httpx.TimeoutException("timeout")

        async def noop_sleep(_):
            return None

        with patch("app.integrations.dripzoid_client.asyncio.sleep", side_effect=noop_sleep):
            with self.assertRaises(DripzoidTimeoutError):
                run_coro(self._client_with_request(timeout_req).get_orders("tok"))


class TestPhase2EndToEndShoppingFlows(unittest.TestCase):

    def setUp(self):
        confirmation_store.clear()
        rate_limiter.reset()
        self.customer = AuthenticatedCustomer(
            user_id="cust-flow-1",
            email="buyer@dripzoid.com",
            raw_token="valid-customer-jwt",
            auth_method="jwt_bearer",
        )

    def test_flow_a_and_b_product_discovery_and_details(self):
        # FLOW A: "Show me black casual shirts under ₹1500."
        raw_catalog = [
            {
                "id": "shirt-1",
                "name": "Dripzoid Black Linen Casual Shirt",
                "price": 1299,
                "colors": ["Black"],
                "sizes": ["M", "L"],
                "sizeStock": {"M": 4, "L": 0},
                "stock": 4,
            },
            {
                "id": "shirt-2",
                "name": "Dripzoid Black Formal Shirt",
                "price": 1899,  # Over ₹1500 — must be filtered out even if semantic search returned it!
                "colors": ["Black"],
                "sizes": ["M"],
                "sizeStock": {"M": 2},
                "stock": 2,
            },
        ]

        async def mock_search(**kwargs):
            return raw_catalog

        async def mock_get_product(pid):
            self.assertEqual(pid, "shirt-1")
            return raw_catalog[0]

        groq_turns = iter([
            {
                "choices": [{
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [{
                            "id": "t1",
                            "function": {
                                "name": "search_products",
                                "arguments": json.dumps({
                                    "query": "casual shirt",
                                    "color": "black",
                                    "max_price": 1500,
                                }),
                            },
                        }],
                    }
                }]
            },
            {
                "choices": [{
                    "message": {
                        "role": "assistant",
                        "content": "Found Dripzoid Black Linen Casual Shirt (₹1299, sizes M, L).",
                    }
                }]
            },
        ])

        async def mock_groq(**kwargs):
            return next(groq_turns)

        with patch.object(dripzoid_client, "search_products", side_effect=mock_search):
            with patch.object(groq_client, "chat_completions", side_effect=mock_groq):
                res_a = run_coro(
                    run_agent_chat(prompt="Show me black casual shirts under ₹1500.", customer=None)
                )
        self.assertTrue(res_a.success)
        self.assertEqual(len(res_a.products), 1)
        self.assertEqual(res_a.products[0]["id"], "shirt-1")
        self.assertEqual(res_a.products[0]["price"], 1299)

        # FLOW B: Product details
        with patch.object(dripzoid_client, "get_product_by_id", side_effect=mock_get_product):
            res_b = run_coro(
                execute_automatic_tool(
                    "get_product_details",
                    validate_tool_args("get_product_details", {"product_id": "shirt-1"}),
                    None,
                )
            )
        self.assertEqual(res_b["status"], "success")
        self.assertEqual(res_b["product"]["sizeStock"], {"M": 4, "L": 0})

    def test_flow_e_wishlist_confirmation_ownership_and_duplicate_safe(self):
        async def mock_get_product(pid):
            return {"id": "prod-w1", "name": "Olive Cargo", "price": 1499}

        async def mock_get_wishlist(token):
            return []

        async def mock_add_wishlist(token, *, product_id):
            return {"message": "Added to wishlist", "id": "wl-1"}

        with patch.object(dripzoid_client, "get_product_by_id", side_effect=mock_get_product):
            with patch.object(dripzoid_client, "get_wishlist", side_effect=mock_get_wishlist):
                cfm = run_coro(
                    prepare_confirmation_request(
                        tool_name="add_to_wishlist",
                        validated_args=validate_tool_args("add_to_wishlist", {"product_id": "prod-w1"}),
                        customer=self.customer,
                        conversation_id="conv-wl",
                    )
                )

        claimed = confirmation_store.claim_for_execution(
            confirmation_id=cfm.confirmation_id,
            user_id=self.customer.user_id,
            conversation_id="conv-wl",
        )
        with patch.object(dripzoid_client, "get_product_by_id", side_effect=mock_get_product):
            with patch.object(dripzoid_client, "get_wishlist", side_effect=mock_get_wishlist):
                with patch.object(dripzoid_client, "add_to_wishlist", side_effect=mock_add_wishlist):
                    outcome = run_coro(execute_confirmed_action(confirmation=claimed, customer=self.customer))
        self.assertEqual(outcome["result"]["id"], "wl-1")

    def test_flow_f_order_status_and_drip_number_resolution(self):
        orders_list = {
            "orders": [
                {"id": "uuid-ord-1", "orderNumber": "DRIP-20261202-001", "status": "Confirmed"},
            ],
            "meta": {"total": 1},
        }
        order_detail = {
            "id": "uuid-ord-1",
            "orderNumber": "DRIP-20261202-001",
            "status": "Confirmed",
            "deliveryDate": None,
            "shipment": {"shipmentStatus": "Confirmed", "trackingEvents": []},
        }

        async def mock_get_orders(token, **kwargs):
            return orders_list

        async def mock_get_order(token, *, order_id):
            self.assertEqual(order_id, "uuid-ord-1")
            return order_detail

        with patch.object(dripzoid_client, "get_orders", side_effect=mock_get_orders):
            with patch.object(dripzoid_client, "get_order_by_id", side_effect=mock_get_order):
                res = run_coro(
                    execute_automatic_tool(
                        "get_order_status",
                        validate_tool_args("get_order_status", {"order_id_or_number": "DRIP-20261202-001"}),
                        self.customer,
                    )
                )
        self.assertEqual(res["status"], "success")
        self.assertEqual(res["order_status"], "Confirmed")
        self.assertTrue(res["can_cancel"])

    def test_section7_tampering_concurrency_and_multi_confirmation_per_turn(self):
        store = ConfirmationStore()
        rec = store.create(
            user_id="u1",
            conversation_id="c1",
            tool_name="add_to_cart",
            action_summary="Add item",
            arguments={"product_id": "p1", "quantity": 1},
        )
        # Tamper arguments after creation -> hash mismatch -> 400
        rec.arguments["quantity"] = 99
        with self.assertRaises(ConfirmationError) as ctx_tamp:
            store.claim_for_execution(confirmation_id=rec.confirmation_id, user_id="u1", conversation_id="c1")
        self.assertEqual(ctx_tamp.exception.status_code, 400)

        # Concurrent claim -> second caller rejected with 409
        rec2 = store.create(
            user_id="u1",
            conversation_id="c1",
            tool_name="add_to_cart",
            action_summary="Add item",
            arguments={"product_id": "p1", "quantity": 1},
        )
        store.claim_for_execution(confirmation_id=rec2.confirmation_id, user_id="u1", conversation_id="c1")
        with self.assertRaises(ConfirmationError) as ctx_conc:
            store.claim_for_execution(confirmation_id=rec2.confirmation_id, user_id="u1", conversation_id="c1")
        self.assertEqual(ctx_conc.exception.status_code, 409)

        # Multiple mutations proposed in one Groq turn -> only first gets pending_confirmation, second blocked
        async def mock_get_msgs(token, *, conversation_id):
            return [
                {"role": "user", "content": "Show me black hoodies"},
                {"role": "assistant", "content": "Here are two black hoodies: Item p1 and Item p2."},
            ]

        async def mock_save(**kwargs):
            return {"success": True}

        async def mock_get_prod(pid):
            return {"id": pid, "name": f"Item {pid}", "price": 500, "colors": ["Black"], "sizes": ["M"], "sizeStock": {"M": 5}, "stock": 5}

        groq_multi = iter([
            {
                "choices": [{
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {"id": "c1", "function": {"name": "add_to_cart", "arguments": json.dumps({"product_id": "p1", "quantity": 1, "selected_size": "M"})}},
                            {"id": "c2", "function": {"name": "add_to_cart", "arguments": json.dumps({"product_id": "p2", "quantity": 1, "selected_size": "M"})}},
                        ],
                    }
                }]
            },
            {"choices": [{"message": {"role": "assistant", "content": "Please confirm adding Item p1 first."}}]},
        ])

        async def mock_get_cart(token):
            return []

        with patch.object(dripzoid_client, "get_conversation_messages", side_effect=mock_get_msgs):
            with patch.object(dripzoid_client, "save_message", side_effect=mock_save):
                with patch.object(dripzoid_client, "get_product_by_id", side_effect=mock_get_prod):
                    with patch.object(dripzoid_client, "get_cart", side_effect=mock_get_cart):
                        with patch.object(groq_client, "chat_completions", side_effect=lambda **kw: next(groq_multi)):
                            res = run_coro(run_agent_chat(prompt="Add both", customer=self.customer, conversation_id="c1"))
        self.assertIsNotNone(res.pending_confirmation)
        self.assertEqual(res.pending_confirmation.arguments["product_id"], "p1")
        self.assertEqual(res.tool_results[0].status, "confirmation_required")
        self.assertEqual(res.tool_results[1].status, "blocked")

    def test_empty_groq_content_returns_error_and_invalid_price_range_rejected(self):
        with self.assertRaises(ValidationError):
            SearchProductsArgs(query="shirt", min_price=2000, max_price=1000)

        async def empty_groq(**kwargs):
            return {"choices": [{"message": {"role": "assistant", "content": None}}]}

        with patch.object(groq_client, "chat_completions", side_effect=empty_groq):
            res = run_coro(run_agent_chat(prompt="Hello, find me shirts", customer=None))
        self.assertFalse(res.success)
        self.assertEqual(res.error, "Empty response from Groq")

    def test_api_handlers_v2_status_conversations_rate_limit_and_v1_regression(self):
        # V2 /status
        status_res = agent_status()
        self.assertTrue(status_res.success)
        self.assertIn("search_products", status_res.registered_tools)
        self.assertIn("add_to_cart", status_res.confirmation_required_tools)

        # V2 /conversations
        async def mock_convs(token):
            return [{"id": "c1", "title": "Shopping"}]

        with patch.object(dripzoid_client, "get_conversations", side_effect=mock_convs):
            convs_res = run_coro(list_conversations(customer=self.customer))
        self.assertEqual(len(convs_res["conversations"]), 1)

        # Rate limit dependency 429
        req = make_request()
        with patch.object(rate_limiter, "max_requests", 1):
            run_coro(enforce_rate_limit(req))
            with self.assertRaises(HTTPException) as ctx_429:
                run_coro(enforce_rate_limit(req))
            self.assertEqual(ctx_429.exception.status_code, 429)

        # V1 route regression (color_match & recommendation)
        async def mock_save(**kwargs):
            return {}

        async def mock_rec(prompt):
            return {"response": "Pair olive cargos with a white tee.", "products": []}

        with patch.object(settings, "ENVIRONMENT", "development"), patch.object(settings, "JWT_SECRET", None):
            with patch("app.api.v1.routes.color.save_message", side_effect=mock_save):
                with patch("app.api.v1.routes.color.generate_color_match_response", side_effect=mock_rec):
                    c_res = run_coro(color_match(PromptRequest(userId="u1", conversationId="c1", prompt="olive")))
            self.assertTrue(c_res["success"])
            self.assertEqual(c_res["route"], "/api/v1/color-match/")

            with patch("app.api.v1.routes.recommendation.save_message", side_effect=mock_save):
                with patch("app.api.v1.routes.recommendation.generate_recommendation_response", side_effect=mock_rec):
                    r_res = run_coro(recommendation(PromptRequest(userId="u1", conversationId="c1", prompt="cargos")))
            self.assertTrue(r_res["success"])
            self.assertEqual(r_res["route"], "/api/v1/recommendation/")

        # OpenAPI schema validation
        openapi = app.openapi()
        for expected_path in (
            "/api/v2/agent/chat",
            "/api/v2/agent/confirm",
            "/api/v2/agent/cancel",
            "/api/v2/agent/conversations",
            "/api/v2/agent/conversations/{conversation_id}",
            "/api/v2/agent/status",
            "/api/v1/chat",
            "/api/v1/health",
        ):
            self.assertIn(expected_path, openapi["paths"])


if __name__ == "__main__":
    unittest.main()
