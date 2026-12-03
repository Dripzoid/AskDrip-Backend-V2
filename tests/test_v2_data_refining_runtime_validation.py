import asyncio
import copy
import json
import logging
import time
import unittest
from unittest.mock import patch

import httpx

from app.agent.confirmations import confirmation_store
from app.agent.memory import conversation_item_context, customer_memory
from app.agent.metrics import TurnMetrics, current_metrics_ctx
from app.agent.orchestrator import run_agent_chat
from app.core.auth import AuthenticatedCustomer
from app.core.config import settings
from app.core.rate_limit import rate_limiter
from app.data_refining import (
    RefinementError,
    optimize_conversation_history,
    project_tool_result,
)
from app.integrations.dripzoid_client import DripzoidClientError, DripzoidUpstreamError, dripzoid_client
from app.integrations.groq_client import GroqClient, GroqTimeoutError, groq_client
from app.main import app
from tests.test_v2_security_and_auth import make_hs256_jwt


class _MemoryLogHandler(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(record.getMessage())


def _sample_product(pid: str = "prod-1", name: str = "Obsidian Oversized Hoodie", price: float = 2499.0) -> dict:
    return {
        "id": pid,
        "name": name,
        "slug": f"{pid}-slug",
        "price": price,
        "actualPrice": 3299.0,
        "description": "Heavyweight 420GSM loopback cotton hoodie with drop shoulders.",
        "category": {"category": "Hoodies"},
        "subcategory": "Streetwear",
        "colors": ["Black", "Charcoal"],
        "sizes": ["S", "M", "L", "XL"],
        "sizeStock": {"S": 2, "M": 5, "L": 3, "XL": 0},
        "stock": 10,
        "rating": 4.8,
        "image": f"https://cdn.dripzoid.com/{pid}-main.jpg",
        "images": [
            f"https://cdn.dripzoid.com/{pid}-main.jpg",
            f"https://cdn.dripzoid.com/{pid}-back.jpg",
        ],
        "semanticScore": 0.9321,
        "supplierSecret": "should-never-leak",
    }


def _sample_order(order_id: str = "ord-1001", order_num: str = "DRIP-1001", include_shipment: bool = True) -> dict:
    order = {
        "id": order_id,
        "orderNumber": order_num,
        "status": "shipped",
        "orderStatus": "shipped",
        "totalAmount": 2499.0,
        "paymentMethod": "PREPAID",
        "paymentStatus": "paid",
        "createdAt": "2026-11-28T10:15:00Z",
        "deliveryDate": "2026-12-05",
        "items": [
            {
                "productId": "prod-1",
                "name": "Obsidian Oversized Hoodie",
                "quantity": 1,
                "price": 2499.0,
                "size": "M",
                "color": "Black",
            }
        ],
    }
    if include_shipment:
        order["shipmentStatus"] = "IN_TRANSIT"
        order["shipment"] = {
            "shipmentStatus": "IN_TRANSIT",
            "courierName": "Delhivery Surface",
            "awbCode": "DLV99887766",
            "assignedAt": "2026-11-29T08:00:00Z",
            "pickupScheduledAt": "2026-11-29T14:00:00Z",
        }
    return order


class TestPhase4RuntimeValidationAndReliability(unittest.IsolatedAsyncioTestCase):
    JWT_SECRET = "phase4-runtime-validation-secret"

    async def asyncSetUp(self) -> None:
        confirmation_store.clear()
        conversation_item_context.clear_all()
        customer_memory.clear_all()
        rate_limiter.reset()
        self.transport = httpx.ASGITransport(app=app)
        self.client = httpx.AsyncClient(transport=self.transport, base_url="http://test")
        self.user_a = AuthenticatedCustomer(
            user_id="user-a",
            email="a@dripzoid.com",
            raw_token="tok-a",
            auth_method="jwt_bearer",
        )
        self.user_b = AuthenticatedCustomer(
            user_id="user-b",
            email="b@dripzoid.com",
            raw_token="tok-b",
            auth_method="jwt_bearer",
        )
        self.token_a = make_hs256_jwt(
            {"id": "user-a", "email": "a@dripzoid.com", "isAdmin": False, "exp": time.time() + 600},
            self.JWT_SECRET,
        )
        self.token_b = make_hs256_jwt(
            {"id": "user-b", "email": "b@dripzoid.com", "isAdmin": False, "exp": time.time() + 600},
            self.JWT_SECRET,
        )

    async def asyncTearDown(self) -> None:
        confirmation_store.clear()
        conversation_item_context.clear_all()
        customer_memory.clear_all()
        rate_limiter.reset()
        await self.client.aclose()

    async def test_01_empty_and_very_long_history_plus_malformed_tool_history(self):
        empty_res = optimize_conversation_history([], current_prompt="Show black hoodies")
        self.assertEqual(empty_res.selected_count, 0)
        self.assertTrue(empty_res.is_estimate)

        long_history = []
        for idx in range(24):
            long_history.append({"role": "user", "content": f"Message number {idx} about jackets and fits"})
            long_history.append({"role": "assistant", "content": f"Reply number {idx} with jacket suggestions"})
        # Inject malformed assistant/tool items
        long_history.insert(2, {"role": "tool", "tool_call_id": "orphan-1", "content": "{}"})
        long_history.insert(4, {"role": "assistant", "content": "corrupt tc", "tool_calls": "not-a-list"})
        long_history.insert(6, {"role": "assistant", "content": None, "tool_calls": [{"id": "tc-bad", "function": "corrupt"}]})
        long_history.insert(8, {"role": "bogus_role", "content": "should be dropped"})

        opt = optimize_conversation_history(
            long_history,
            current_prompt="Show jackets again",
            max_messages=8,
            max_estimated_tokens=600,
        )
        self.assertLessEqual(opt.selected_count, 8)
        self.assertLessEqual(opt.selected_estimated_tokens, 600)
        self.assertIn("dropped_orphaned_tool", opt.reason_summary)
        self.assertIn("dropped_malformed_tool_calls", opt.reason_summary)
        self.assertIn("dropped_unsupported_role", opt.reason_summary)
        for m in opt.selected_messages:
            self.assertIn(m["role"], ("user", "assistant", "tool"))

    async def test_02_malformed_groq_tool_calls_do_not_crash_orchestrator(self):
        captured_messages: list[list[dict]] = []

        async def mock_groq(*, messages, tools=None, **kwargs):
            captured_messages.append(copy.deepcopy(messages))
            if len(captured_messages) == 1:
                return {
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [{"id": "call-bad", "function": "not-a-dict"}],
                            }
                        }
                    ]
                }
            return {
                "choices": [{"message": {"role": "assistant", "content": "Recovered cleanly after tool error."}}]
            }

        with patch.object(groq_client, "chat_completions", side_effect=mock_groq):
            resp = await run_agent_chat(prompt="Find hoodies", customer=None)

        self.assertTrue(resp.success)
        self.assertEqual(resp.response, "Recovered cleanly after tool error.")
        self.assertEqual(len(resp.tool_results), 1)
        self.assertEqual(resp.tool_results[0].status, "error")

    async def test_03_missing_duplicate_ids_invalid_numerics_and_missing_shipment(self):
        # Missing ID raises RefinementError
        with self.assertRaises(RefinementError):
            project_tool_result(
                tool_name="search_products",
                raw_data={"status": "success", "products": [{"name": "No ID Hoodie", "price": 999}]},
                audience="llm",
            )

        # Invalid numeric price caught safely in orchestrator fallback without breaking frontend compatibility
        async def mock_exec_bad(tool_name, args, customer, turn_cache=None):
            return {"status": "success", "products": [{"id": "p-bad", "name": "Bad Price Tee", "price": "N/A"}]}

        async def mock_groq(*, messages, tools=None, **kwargs):
            if len(messages) == 2:
                return {
                    "choices": [{
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [{"id": "c1", "function": {"name": "search_products", "arguments": '{"query": "tee"}'}}],
                        }
                    }]
                }
            tool_msg = json.loads(messages[-1]["content"])
            self.assertEqual(tool_msg["status"], "error")
            return {"choices": [{"message": {"role": "assistant", "content": "Product pricing data was invalid."}}]}

        with (
            patch.object(groq_client, "chat_completions", side_effect=mock_groq),
            patch("app.agent.orchestrator.execute_automatic_tool", side_effect=mock_exec_bad),
        ):
            resp = await run_agent_chat(prompt="Search tees", customer=None)
        self.assertTrue(resp.success)

        # Duplicate product IDs in search results deduplicated cleanly by tool & compact context
        dup_products = [_sample_product("dup-1", "Dup Hoodie A"), _sample_product("dup-1", "Dup Hoodie A Copy")]

        async def mock_search_dup(**kwargs):
            return copy.deepcopy(dup_products)

        async def mock_groq_dup(*, messages, tools=None, **kwargs):
            if len(messages) == 2:
                return {
                    "choices": [{
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [{"id": "c-dup", "function": {"name": "search_products", "arguments": '{"query": "hoodie"}'}}],
                        }
                    }]
                }
            return {"choices": [{"message": {"role": "assistant", "content": "Found Obsidian hoodie."}}]}

        with (
            patch.object(groq_client, "chat_completions", side_effect=mock_groq_dup),
            patch.object(dripzoid_client, "search_products", side_effect=mock_search_dup),
            patch.object(dripzoid_client, "create_conversation", return_value={"id": "conv-dup"}),
            patch.object(dripzoid_client, "save_message", return_value={"success": True}),
        ):
            resp_dup = await run_agent_chat(prompt="Search hoodie", customer=self.user_a)
        self.assertEqual(len(resp_dup.products), 1)
        self.assertEqual(resp_dup.products[0]["id"], "dup-1")
        snap = conversation_item_context.get_context_snapshot("user-a", "conv-dup")
        self.assertEqual(len(snap["recent_products"]), 1)
        self.assertEqual(snap["recent_products"][0]["id"], "dup-1")

        # Order without shipment / tracking
        no_ship_order = _sample_order("ord-noship", "DRIP-2001", include_shipment=False)
        projected = project_tool_result(
            tool_name="track_order",
            raw_data={
                "status": "unavailable",
                "tracking_available": False,
                "shipment_created": False,
                "awb_assigned": False,
                "order_id": no_ship_order["id"],
                "order_number": no_ship_order["orderNumber"],
                "order_status": "confirmed",
                "reason": "Tracking has not been assigned yet.",
            },
            audience="llm",
        )
        self.assertFalse(projected.data["tracking_available"])
        self.assertNotIn("tracking_number", projected.data)

    async def test_04_groq_usage_separation_and_provider_timeouts_and_malformed_responses(self):
        # Verify TurnMetrics separates actual Groq usage vs heuristic estimate
        collector = _MemoryLogHandler()
        metrics_logger = logging.getLogger("app.agent.metrics")
        metrics_logger.addHandler(collector)
        try:
            async def mock_groq_with_usage(*, messages, tools=None, **kwargs):
                m = current_metrics_ctx.get()
                if m is not None:
                    m.record_groq_call(
                        duration_ms=42.5,
                        http_status=200,
                        outcome="success",
                        token_usage={"prompt_tokens": 1111, "completion_tokens": 22, "total_tokens": 1133},
                    )
                return {"choices": [{"message": {"role": "assistant", "content": "Styled answer."}}]}

            with patch.object(groq_client, "chat_completions", side_effect=mock_groq_with_usage):
                res = await run_agent_chat(prompt="What matches charcoal cargos?", customer=None)
            self.assertTrue(res.success)
        finally:
            metrics_logger.removeHandler(collector)

        metric_logs = [json.loads(m.split("V2 agent chat metrics: ", 1)[1]) for m in collector.messages if "V2 agent chat metrics:" in m]
        self.assertTrue(metric_logs)
        ctx_opt = metric_logs[-1]["context_optimization"]
        self.assertTrue(ctx_opt["is_estimate"])
        self.assertEqual(ctx_opt["estimation_method"], "model_aware_heuristic_v1")
        self.assertEqual(ctx_opt["actual_groq_prompt_tokens"], 1111)
        self.assertEqual(ctx_opt["actual_groq_completion_tokens"], 22)

        # Groq timeout returns controlled error
        with patch.object(groq_client, "chat_completions", side_effect=GroqTimeoutError("timed out")):
            res_timeout = await run_agent_chat(prompt="Search cargo pants", customer=None)
        self.assertFalse(res_timeout.success)
        self.assertEqual(res_timeout.intent, "error")

        # Live GroqClient._get_client returning HTTP 200 malformed JSON raises GroqUpstreamError safely
        client_inst = GroqClient()

        class _BadResp:
            status_code = 200
            def json(self):
                return {"choices": [{"not_a_message": True}]}

        class _MockAsyncClient:
            async def post(self, *args, **kwargs):
                return _BadResp()

        with (
            patch.object(settings, "GROQ_API_KEY", "test-key"),
            patch.object(client_inst, "_get_client", return_value=_MockAsyncClient()),
        ):
            with self.assertRaises(DripzoidClientError) if False else self.assertRaises(Exception) as ctx:
                await client_inst.chat_completions(messages=[{"role": "user", "content": "hi"}])
            self.assertEqual(type(ctx.exception).__name__, "GroqUpstreamError")

    async def test_05_dripzoid_tool_failure_and_partial_persistence_failure(self):
        call_count = {"save": 0}

        async def mock_save_partial(**kwargs):
            call_count["save"] += 1
            if call_count["save"] == 2:
                raise DripzoidUpstreamError("Upstream save failed")
            return {"success": True}

        async def mock_groq(*, messages, tools=None, **kwargs):
            if len(messages) == 2:
                return {
                    "choices": [{
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [{"id": "ord-call", "function": {"name": "get_order_history", "arguments": "{}"}}],
                        }
                    }]
                }
            return {"choices": [{"message": {"role": "assistant", "content": "Order service temporarily unavailable."}}]}

        collector = _MemoryLogHandler()
        metrics_logger = logging.getLogger("app.agent.metrics")
        metrics_logger.addHandler(collector)
        try:
            with (
                patch.object(groq_client, "chat_completions", side_effect=mock_groq),
                patch.object(dripzoid_client, "create_conversation", return_value={"id": "conv-partial"}),
                patch.object(dripzoid_client, "get_orders", side_effect=DripzoidUpstreamError("orders down")),
                patch.object(dripzoid_client, "save_message", side_effect=mock_save_partial),
            ):
                resp = await run_agent_chat(prompt="Show my orders", customer=self.user_a)
        finally:
            metrics_logger.removeHandler(collector)

        self.assertTrue(resp.success)
        self.assertEqual(resp.tool_results[0].status, "unavailable")
        metric_logs = [json.loads(m.split("V2 agent chat metrics: ", 1)[1]) for m in collector.messages if "V2 agent chat metrics:" in m]
        self.assertEqual(metric_logs[-1]["persistence_outcome"], "failure")
        self.assertEqual(metric_logs[-1]["persisted_messages"], 1)

    async def test_06_context_overflow_and_request_cancellation_cleanup(self):
        # Context overflow returns error without calling Groq
        with patch.object(settings, "MAX_CONTEXT_TOKENS", 100):
            with patch.object(groq_client, "chat_completions", side_effect=AssertionError("Groq should not be called")):
                resp = await run_agent_chat(prompt="Search oversized jackets", customer=None)
        self.assertFalse(resp.success)
        self.assertEqual(resp.intent, "error")

        # Request cancellation cleans up contextvar & emits CancelledError outcome
        async def slow_groq(**kwargs):
            await asyncio.sleep(5)
            return {}

        collector = _MemoryLogHandler()
        metrics_logger = logging.getLogger("app.agent.metrics")
        metrics_logger.addHandler(collector)
        try:
            with patch.object(groq_client, "chat_completions", side_effect=slow_groq):
                task = asyncio.create_task(run_agent_chat(prompt="Find cargos", customer=None))
                await asyncio.sleep(0.02)
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task
        finally:
            metrics_logger.removeHandler(collector)

        self.assertIsNone(current_metrics_ctx.get())
        metric_logs = [json.loads(m.split("V2 agent chat metrics: ", 1)[1]) for m in collector.messages if "V2 agent chat metrics:" in m]
        self.assertEqual(metric_logs[-1]["outcome"], "exception")
        self.assertEqual(metric_logs[-1]["error_type"], "CancelledError")

    async def test_07_context_reset_and_multi_customer_isolation(self):
        prod_a = _sample_product("prod-a-1", "User A Leather Bomber")
        prod_b = _sample_product("prod-b-1", "User B Linen Shirt")

        conversation_item_context.record_products("user-a", "conv-a1", [prod_a])
        conversation_item_context.record_products("user-b", "conv-b1", [prod_b])
        customer_memory.update_from_message("user-a", "I wear size XL and prefer dark green")
        customer_memory.update_from_message("user-b", "I wear size S and prefer beige")

        snap_a = conversation_item_context.get_context_snapshot("user-a", "conv-a1")
        snap_b = conversation_item_context.get_context_snapshot("user-b", "conv-b1")
        self.assertEqual([p["id"] for p in snap_a["recent_products"]], ["prod-a-1"])
        self.assertEqual([p["id"] for p in snap_b["recent_products"]], ["prod-b-1"])
        self.assertIsNone(conversation_item_context.get_context_snapshot("user-b", "conv-a1"))
        self.assertNotIn("XL", customer_memory.format_prompt_context("user-b"))

        # Context reset: starting a new conversation_id for user-a starts with empty entity context while conv-a1/conv-b1 remain isolated
        self.assertIsNone(conversation_item_context.get_context_snapshot("user-a", "conv-a2"))
        self.assertIsNotNone(conversation_item_context.get_context_snapshot("user-b", "conv-b1"))
        conversation_item_context.clear_all()
        self.assertIsNone(conversation_item_context.get_context_snapshot("user-a", "conv-a1"))
        self.assertIsNone(conversation_item_context.get_context_snapshot("user-b", "conv-b1"))

    async def test_08_asgi_frontend_compatibility_continuity_and_hitl_security(self):
        product = _sample_product("prod-hitl-1", "Midnight Boxy Hoodie", 2199.0)
        history_by_conv: dict[str, list[dict]] = {"conv-hitl": []}
        cart_calls: list[dict] = []

        async def mock_get_msgs(token, *, conversation_id):
            return list(history_by_conv.get(conversation_id, []))

        async def mock_save_msg(**kwargs):
            history_by_conv.setdefault(kwargs["conversation_id"], []).append({"role": kwargs["role"], "content": kwargs["content"]})
            return {"success": True}

        async def mock_groq(*, messages, tools=None, **kwargs):
            user_prompt = messages[-1]["content"] if messages[-1]["role"] == "user" else ""
            if "find boxy" in user_prompt.lower() and not any(m["role"] == "tool" for m in messages):
                return {
                    "choices": [{
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [{"id": "c-s1", "function": {"name": "search_products", "arguments": '{"query": "boxy hoodie"}'}}],
                        }
                    }]
                }
            if "add the first one" in user_prompt.lower() and not any(m["role"] == "tool" for m in messages):
                # Ensure Turn 1 compact product context is present for anaphoric resolution
                self.assertIn("prod-hitl-1", messages[0]["content"])
                return {
                    "choices": [{
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [{
                                "id": "c-add1",
                                "function": {
                                    "name": "add_to_cart",
                                    "arguments": '{"product_id": "prod-hitl-1", "quantity": 1, "selected_size": "M", "selected_color": "Black"}',
                                },
                            }],
                        }
                    }]
                }
            if "yes please confirm" in user_prompt.lower():
                return {"choices": [{"message": {"role": "assistant", "content": "Please use the confirmation button in your UI to confirm."}}]}
            return {"choices": [{"message": {"role": "assistant", "content": "Ready to confirm adding Midnight Boxy Hoodie."}}]}

        async def mock_add_cart(token, *, product_id, quantity, selected_size=None, selected_color=None):
            cart_calls.append({"product_id": product_id, "quantity": quantity, "size": selected_size, "color": selected_color})
            return {"id": "cart-row-1", "productId": product_id, "quantity": quantity}

        with (
            patch.object(settings, "JWT_SECRET", self.JWT_SECRET),
            patch.object(groq_client, "chat_completions", side_effect=mock_groq),
            patch.object(dripzoid_client, "search_products", return_value=[copy.deepcopy(product)]),
            patch.object(dripzoid_client, "get_product_by_id", return_value=copy.deepcopy(product)),
            patch.object(dripzoid_client, "get_cart", return_value=[]),
            patch.object(dripzoid_client, "get_conversation_messages", side_effect=mock_get_msgs),
            patch.object(dripzoid_client, "save_message", side_effect=mock_save_msg),
            patch.object(dripzoid_client, "add_to_cart", side_effect=mock_add_cart),
        ):
            # Turn 1: discover product & validate complete frontend fields preserved
            r1 = await self.client.post(
                "/api/v2/agent/chat",
                headers={"Authorization": f"Bearer {self.token_a}"},
                json={"prompt": "Find boxy hoodies", "conversation_id": "conv-hitl"},
            )
            self.assertEqual(r1.status_code, 200)
            b1 = r1.json()
            self.assertEqual(b1["products"][0]["images"], product["images"])
            self.assertEqual(b1["products"][0]["slug"], product["slug"])
            self.assertEqual(b1["products"][0]["rating"], product["rating"])

            # Turn 2: propose add_to_cart -> HITL confirmation required, zero mutation yet
            r2 = await self.client.post(
                "/api/v2/agent/chat",
                headers={"Authorization": f"Bearer {self.token_a}"},
                json={"prompt": "Add the first one in size M and Black", "conversation_id": "conv-hitl"},
            )
            self.assertEqual(r2.status_code, 200)
            b2 = r2.json()
            conf = b2["pending_confirmation"]
            self.assertIsNotNone(conf)
            self.assertEqual(conf["status"], "pending")
            self.assertEqual(len(cart_calls), 0)

            # Plain text "yes please confirm" cannot execute mutation
            r_text = await self.client.post(
                "/api/v2/agent/chat",
                headers={"Authorization": f"Bearer {self.token_a}"},
                json={"prompt": "Yes please confirm", "conversation_id": "conv-hitl"},
            )
            self.assertEqual(r_text.status_code, 200)
            self.assertEqual(len(cart_calls), 0)

            # Different user rejected (403)
            r_other = await self.client.post(
                "/api/v2/agent/confirm",
                headers={"Authorization": f"Bearer {self.token_b}"},
                json={"confirmation_id": conf["confirmation_id"], "conversation_id": "conv-hitl"},
            )
            self.assertEqual(r_other.status_code, 403)
            self.assertEqual(len(cart_calls), 0)

            # Valid user confirms once -> executed -> replay returns 409
            r_ok = await self.client.post(
                "/api/v2/agent/confirm",
                headers={"Authorization": f"Bearer {self.token_a}"},
                json={"confirmation_id": conf["confirmation_id"], "conversation_id": "conv-hitl"},
            )
            self.assertEqual(r_ok.status_code, 200)
            self.assertEqual(len(cart_calls), 1)

            r_replay = await self.client.post(
                "/api/v2/agent/confirm",
                headers={"Authorization": f"Bearer {self.token_a}"},
                json={"confirmation_id": conf["confirmation_id"], "conversation_id": "conv-hitl"},
            )
            self.assertEqual(r_replay.status_code, 409)
            self.assertEqual(len(cart_calls), 1)
