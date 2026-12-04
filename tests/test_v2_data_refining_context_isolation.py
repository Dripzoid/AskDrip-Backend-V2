import copy
import json
import logging
import unittest
from unittest.mock import patch

from app.agent.confirmations import confirmation_store
from app.agent.memory import conversation_item_context, customer_memory
from app.agent.orchestrator import run_agent_chat
from app.api.v2.routes.agent import agent_confirm
from app.core.auth import AuthenticatedCustomer
from app.data_refining import (
    RefinementError,
    build_compact_context,
    project_tool_result,
)
from app.integrations.dripzoid_client import dripzoid_client
from app.integrations.groq_client import groq_client
from app.schemas.agent import AgentConfirmRequest
from tests.test_v2_security_and_auth import run_coro


class _LogCollector(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(record.getMessage())


class TestV2Phase21ContextIsolation(unittest.TestCase):
    def setUp(self) -> None:
        confirmation_store.clear()
        conversation_item_context.clear_all()
        customer_memory.clear_all()
        self.customer = AuthenticatedCustomer(
            user_id="cust-21",
            email="phase21@dripzoid.com",
            raw_token="eyJhbGciOiJIUzI1NiJ9.phase21.sig",
            auth_method="jwt_bearer",
        )
        self.other_customer = AuthenticatedCustomer(
            user_id="cust-22",
            email="other22@dripzoid.com",
            raw_token="eyJhbGciOiJIUzI1NiJ9.other22.sig",
            auth_method="jwt_bearer",
        )

    def tearDown(self) -> None:
        confirmation_store.clear()
        conversation_item_context.clear_all()
        customer_memory.clear_all()

    def test_a_and_b_frontend_preserved_while_context_retains_compact_only(self):
        search_raw = [
            {
                "id": "prod-sem-1",
                "name": "Spider Printed Sweat T-Shirt",
                "slug": "spider-printed-sweat-tee",
                "price": 599,
                "actualPrice": 999,
                "description": "Heavyweight brushed cotton printed tee.",
                "colors": ["Black", "White"],
                "sizes": ["M", "L"],
                "sizeStock": {"M": 5, "L": 3},
                "stock": 8,
                "image": "https://cdn.dripzoid.com/spider-front.png",
                "images": ["https://cdn.dripzoid.com/spider-front.png", "https://cdn.dripzoid.com/spider-back.png"],
                "rating": 4.9,
                "semanticScore": 0.9412,
            }
        ]
        history_store: list[dict] = []
        captured_groq: list[list[dict]] = []

        async def mock_get_msgs(token, *, conversation_id):
            return list(history_store)

        async def mock_save_msg(**kwargs):
            history_store.append({"role": kwargs["role"], "content": kwargs["content"]})
            return {"success": True}

        async def mock_search(**kwargs):
            return copy.deepcopy(search_raw)

        async def mock_wishlist(token):
            return [
                {
                    "id": "wl-row-raw-77",
                    "product_id": "prod-wl-77",
                    "name": "Acid Wash Oversized Tee",
                    "price": 799,
                    "images": ["https://cdn.dripzoid.com/wl77.png"],
                    "created_at": "2026-12-01T08:00:00Z",
                }
            ]

        async def mock_orders(token, **kwargs):
            return {
                "orders": [
                    {
                        "id": "ord-raw-1",
                        "orderNumber": "DRIP-20261202-701",
                        "status": "Shipped",
                        "totalAmount": 1998,
                        "paymentMethod": "RAZORPAY",
                        "paymentStatus": "PAID",
                        "deliveryDate": "2026-12-06",
                        "createdAt": "2026-12-02T10:00:00Z",
                        "destination": {"city": "Hyderabad", "state": "Telangana", "pincode": "500081", "country": "India"},
                        "items": [{"productId": "prod-sem-1", "name": "Spider Printed Sweat T-Shirt", "quantity": 2, "price": 999, "image": "https://cdn.dripzoid.com/spider-front.png"}],
                        "shipment": {
                            "shipmentStatus": "In Transit",
                            "courierName": "Delhivery",
                            "awbCode": "AWB701",
                            "trackingEvents": [{"status": "IT", "activity": "RAW_TRACK_EVENT_DO_NOT_CACHE", "location": "Mumbai"}],
                        },
                    }
                ],
                "meta": {"total": 1},
            }

        async def mock_get_order(token, *, order_id):
            orders_res = await mock_orders(token)
            return orders_res["orders"][0]

        async def mock_track(token, *, order_id):
            return {
                "tracking_data": {
                    "track_url": "https://track.delhivery.com/AWB701",
                    "shipment_track": {"awb_code": "AWB701", "courier_name": "Delhivery", "current_status": "In Transit"},
                    "shipment_track_activities": [
                        {"date": "2026-12-03 09:00:00", "status": "IT", "activity": "LIVE_SCAN_DO_NOT_CACHE_RAW", "location": "Hyderabad"},
                    ],
                }
            }

        turns = iter([
            {
                "choices": [{
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {"id": "c_sp", "function": {"name": "search_products", "arguments": json.dumps({"query": "spider tee"})}},
                            {"id": "c_wl", "function": {"name": "view_wishlist", "arguments": "{}"}},
                            {"id": "c_oh", "function": {"name": "get_order_history", "arguments": "{}"}},
                            {"id": "c_tr", "function": {"name": "track_order", "arguments": json.dumps({"order_id_or_number": "DRIP-20261202-701"})}},
                        ],
                    }
                }]
            },
            {
                "choices": [{
                    "message": {
                        "role": "assistant",
                        "content": "Here are your products, wishlist, order history, and tracking update.",
                    }
                }]
            },
        ])

        async def mock_groq(**kwargs):
            captured_groq.append(copy.deepcopy(kwargs["messages"]))
            return next(turns)

        async def _allow_guard(**kwargs):
            return type("GuardRes", (), {"allowed": True, "reason": "test", "layer": "test", "error": None})()

        with patch.object(dripzoid_client, "get_conversation_messages", side_effect=mock_get_msgs):
            with patch.object(dripzoid_client, "save_message", side_effect=mock_save_msg):
                with patch.object(dripzoid_client, "search_products", side_effect=mock_search):
                    with patch.object(dripzoid_client, "get_wishlist", side_effect=mock_wishlist):
                        with patch.object(dripzoid_client, "get_orders", side_effect=mock_orders):
                            with patch.object(dripzoid_client, "get_order_by_id", side_effect=mock_get_order):
                                with patch.object(dripzoid_client, "track_order", side_effect=mock_track):
                                    with patch.object(groq_client, "chat_completions", side_effect=mock_groq):
                                        with patch("app.agent.orchestrator.evaluate_domain_guard", side_effect=_allow_guard):
                                            res = run_coro(
                                                run_agent_chat(
                                                    prompt="Check everything",
                                                    customer=self.customer,
                                                    conversation_id="conv-p21",
                                                )
                                            )

        # Path A: Frontend keeps full complete presentation payloads
        self.assertTrue(res.success)
        self.assertEqual(res.products[0]["semanticScore"], 0.9412)
        self.assertEqual(res.products[0]["images"], ["https://cdn.dripzoid.com/spider-front.png", "https://cdn.dripzoid.com/spider-back.png"])
        self.assertEqual(res.products[0]["slug"], "spider-printed-sweat-tee")
        self.assertEqual(res.tool_results[1].data["items"][0]["id"], "wl-row-raw-77")
        self.assertEqual(res.tool_results[2].data["orders"][0]["items"][0]["image"], "https://cdn.dripzoid.com/spider-front.png")
        self.assertIn("order_summaries", res.tool_results[2].data)
        self.assertIn("tracking_summary", res.tool_results[3].data)

        # Mutating frontend response cannot mutate stored conversation memory
        res.products[0]["images"].append("https://mutated.example/x.png")

        # Path C: Conversation memory must NEVER store raw payloads, images, row IDs, semanticScore, or raw scans
        snapshot = conversation_item_context.get_context_snapshot(self.customer.user_id, "conv-p21")
        self.assertIsNotNone(snapshot)
        snap_str = json.dumps(snapshot)
        for forbidden in (
            "spider-front.png",
            "wl77.png",
            "wl-row-raw-77",
            "spider-printed-sweat-tee",
            "0.9412",
            "RAW_TRACK_EVENT_DO_NOT_CACHE",
            "LIVE_SCAN_DO_NOT_CACHE_RAW",
            "Hyderabad",
            "500081",
            "Heavyweight brushed",
        ):
            self.assertNotIn(forbidden, snap_str)

        # Compact references preserved cleanly
        self.assertEqual(snapshot["recent_products"][0]["id"], "prod-sem-1")
        self.assertEqual(snapshot["recent_wishlist_items"][0]["product_id"], "prod-wl-77")
        self.assertEqual(snapshot["recent_orders"][0]["order_id"], "ord-raw-1")
        self.assertEqual(snapshot["recent_orders"][0]["order_number"], "DRIP-20261202-701")

        # Isolation by conversation & user
        self.assertIsNone(conversation_item_context.get_context_snapshot(self.customer.user_id, "conv-other"))
        self.assertIsNone(conversation_item_context.get_context_snapshot(self.other_customer.user_id, "conv-p21"))

        # Path B (Follow-up turn): Next Groq system prompt has compact context ONLY, never raw fields
        followup_captured: list[list[dict]] = []

        async def mock_groq_followup(**kwargs):
            followup_captured.append(copy.deepcopy(kwargs["messages"]))
            return {"choices": [{"message": {"role": "assistant", "content": "Resolved."}}]}

        with patch.object(dripzoid_client, "get_conversation_messages", side_effect=mock_get_msgs):
            with patch.object(dripzoid_client, "save_message", side_effect=mock_save_msg):
                with patch.object(groq_client, "chat_completions", side_effect=mock_groq_followup):
                    run_coro(run_agent_chat(prompt="Look at the first product", customer=self.customer, conversation_id="conv-p21"))

        sys_prompt = followup_captured[0][0]["content"]
        self.assertIn("prod-sem-1", sys_prompt)
        self.assertIn("DRIP-20261202-701", sys_prompt)
        for forbidden in ("spider-front.png", "wl-row-raw-77", "LIVE_SCAN_DO_NOT_CACHE_RAW", "RAW_TRACK_EVENT_DO_NOT_CACHE"):
            self.assertNotIn(forbidden, sys_prompt)

    def test_c_refinement_failure_never_falls_back_to_raw_in_groq_or_memory(self):
        handler = _LogCollector()
        metrics_logger = logging.getLogger("app.agent.metrics")
        metrics_logger.addHandler(handler)
        old_level = metrics_logger.level
        metrics_logger.setLevel(logging.INFO)

        captured = []

        async def mock_bad_exec(*args, **kwargs):
            return {
                "status": "success",
                "count": 1,
                "products": [{"id": "bad-prod-1", "name": "Invalid Price Item", "price": -50, "images": ["https://secret-raw-leak.png"]}],
            }

        groq_turns = iter([
            {"choices": [{"message": {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "function": {"name": "search_products", "arguments": json.dumps({"query": "tee"})}}]}}]},
            {"choices": [{"message": {"role": "assistant", "content": "Validation failed."}}]},
        ])

        async def mock_groq(**kwargs):
            captured.append(copy.deepcopy(kwargs["messages"]))
            return next(groq_turns)

        try:
            with patch.object(dripzoid_client, "get_conversation_messages", return_value=[]):
                with patch.object(dripzoid_client, "save_message", return_value={"success": True}):
                    with patch("app.agent.orchestrator.execute_automatic_tool", side_effect=mock_bad_exec):
                        with patch.object(groq_client, "chat_completions", side_effect=mock_groq):
                            res = run_coro(run_agent_chat(prompt="Show tees", customer=self.customer, conversation_id="conv-fail-21"))
        finally:
            metrics_logger.removeHandler(handler)
            metrics_logger.setLevel(old_level)

        # Groq received safe error JSON (NOT raw products or images)
        tool_msg = json.loads([m for m in captured[1] if m.get("role") == "tool"][0]["content"])
        self.assertEqual(tool_msg["status"], "error")
        self.assertNotIn("secret-raw-leak.png", json.dumps(captured[1]))

        # Memory MUST NOT store raw fallback
        self.assertIsNone(conversation_item_context.get_context_snapshot(self.customer.user_id, "conv-fail-21"))

        # Frontend still gets raw diagnostics
        self.assertEqual(res.tool_results[0].data["products"][0]["id"], "bad-prod-1")

        # Metrics logged failure with zero PII/payload leaks
        logs = [json.loads(m.split("V2 agent chat metrics: ", 1)[1]) for m in handler.messages if m.startswith("V2 agent chat metrics: ")]
        self.assertEqual(logs[0]["refinements"][0]["success"], False)
        self.assertEqual(logs[0]["refinement_context_bytes"], 0)
        self.assertNotIn("bad-prod-1", json.dumps(logs[0]))

    def test_c_compact_context_missing_id_and_budget_overflow_behavior(self):
        with self.assertRaises(RefinementError) as ctx_miss:
            build_compact_context(
                tool_name="search_products",
                refined_data={"status": "success", "products": [{"name": "No ID Product", "price": 500}]},
            )
        self.assertEqual(ctx_miss.exception.error_code, "missing_critical_identifier")

        # Overflow with critical identifiers preserved
        proj = project_tool_result(
            tool_name="search_products",
            raw_data={
                "status": "success",
                "count": 1,
                "products": [{"id": "p-crit-1", "name": "Crit Tee", "price": 599, "sizes": ["S", "M", "L"], "colors": ["Black"], "stock": 4}],
            },
            audience="llm",
        )
        tiny_ctx = build_compact_context(tool_name="search_products", refined_data=proj.data, max_estimated_tokens=30)
        self.assertGreaterEqual(tiny_ctx.context_bytes, 2)
        if tiny_ctx.retained_count:
            self.assertEqual(tiny_ctx.records[0]["product_id"], "p-crit-1")

    def test_d_and_e_product_and_order_continuity_end_to_end(self):
        history_store: list[dict] = []
        catalog = {
            "t-first": {
                "id": "t-first",
                "name": "First Printed Tee",
                "slug": "first-printed-tee",
                "price": 599,
                "colors": ["Black", "Olive"],
                "sizes": ["M", "L"],
                "sizeStock": {"M": 5, "L": 2},
                "stock": 7,
                "images": ["https://cdn.dripzoid.com/first.png"],
                "semanticScore": 0.96,
            },
            "t-second": {
                "id": "t-second",
                "name": "Second Printed Tee",
                "price": 699,
                "colors": ["White"],
                "sizes": ["L"],
                "sizeStock": {"L": 4},
                "stock": 4,
                "images": ["https://cdn.dripzoid.com/second.png"],
                "semanticScore": 0.85,
            },
        }
        orders = [
            {
                "id": "ord-first-1",
                "orderNumber": "DRIP-20261201-111",
                "status": "Confirmed",
                "totalAmount": 599,
                "createdAt": "2026-12-01T10:00:00Z",
                "items": [{"productId": "t-first", "name": "First Printed Tee", "quantity": 1, "price": 599, "size": "M", "color": "Black"}],
                "shipment": {"shipmentStatus": "Pending", "trackingEvents": []},
            },
            {
                "id": "ord-second-2",
                "orderNumber": "DRIP-20261201-222",
                "status": "Delivered",
                "totalAmount": 699,
                "createdAt": "2026-11-28T10:00:00Z",
                "items": [{"productId": "t-second", "name": "Second Printed Tee", "quantity": 1, "price": 699}],
                "shipment": {"shipmentStatus": "Delivered", "trackingEvents": []},
            },
        ]
        add_calls: list[dict] = []

        async def mock_get_msgs(token, *, conversation_id):
            return list(history_store)

        async def mock_save_msg(**kwargs):
            history_store.append({"role": kwargs["role"], "content": kwargs["content"]})
            return {"success": True}

        async def mock_search(**kwargs):
            return [copy.deepcopy(catalog["t-first"]), copy.deepcopy(catalog["t-second"])]

        async def mock_prod(pid):
            return copy.deepcopy(catalog[pid])

        async def mock_orders(token, **kwargs):
            return {"orders": copy.deepcopy(orders), "meta": {"total": 2}}

        async def mock_order_by_id(token, *, order_id):
            for o in orders:
                if o["id"] == order_id:
                    return copy.deepcopy(o)
            raise AssertionError(f"Unexpected order lookup {order_id}")

        async def mock_cart(token):
            return []

        async def mock_add_cart(token, **kwargs):
            add_calls.append(kwargs)
            return {"id": "cart-final-1", "created": True}

        # Product Continuity: Search -> "first one" details -> Add size M Black -> Confirm
        t1_msgs: list[list[dict]] = []
        t2_msgs: list[list[dict]] = []
        t1_groq = iter([
            {"choices": [{"message": {"role": "assistant", "content": "", "tool_calls": [{"id": "p1", "function": {"name": "search_products", "arguments": json.dumps({"query": "printed tee"})}}]}}]},
            {"choices": [{"message": {"role": "assistant", "content": "Found First Printed Tee and Second Printed Tee."}}]},
        ])
        t2_groq = iter([
            {"choices": [{"message": {"role": "assistant", "content": "", "tool_calls": [{"id": "p2", "function": {"name": "get_product_details", "arguments": json.dumps({"product_id": "t-first"})}}]}}]},
            {"choices": [{"message": {"role": "assistant", "content": "First Printed Tee comes in Black/Olive and sizes M, L."}}]},
        ])
        t3_groq = iter([
            {"choices": [{"message": {"role": "assistant", "content": "", "tool_calls": [{"id": "p3", "function": {"name": "add_to_cart", "arguments": json.dumps({"product_id": "t-first", "quantity": 1, "selected_size": "M", "selected_color": "Black"})}}]}}]},
            {"choices": [{"message": {"role": "assistant", "content": "Confirm adding First Printed Tee?"}}]},
        ])

        with patch.object(dripzoid_client, "get_conversation_messages", side_effect=mock_get_msgs):
            with patch.object(dripzoid_client, "save_message", side_effect=mock_save_msg):
                with patch.object(dripzoid_client, "search_products", side_effect=mock_search):
                    with patch.object(groq_client, "chat_completions", side_effect=lambda **kw: (t1_msgs.append(kw["messages"]), next(t1_groq))[1]):
                        r_s = run_coro(run_agent_chat(prompt="Find printed tees", customer=self.customer, conversation_id="conv-cont"))
                with patch.object(dripzoid_client, "get_product_by_id", side_effect=mock_prod):
                    with patch.object(groq_client, "chat_completions", side_effect=lambda **kw: (t2_msgs.append(kw["messages"]), next(t2_groq))[1]):
                        r_d = run_coro(run_agent_chat(prompt="Tell me about the first one", customer=self.customer, conversation_id="conv-cont"))
                with patch.object(dripzoid_client, "get_product_by_id", side_effect=mock_prod):
                    with patch.object(dripzoid_client, "get_cart", side_effect=mock_cart):
                        with patch.object(groq_client, "chat_completions", side_effect=lambda **kw: next(t3_groq)):
                            r_a = run_coro(run_agent_chat(prompt="Add that product in M Black to cart", customer=self.customer, conversation_id="conv-cont"))

        self.assertEqual(r_s.products[0]["images"], ["https://cdn.dripzoid.com/first.png"])
        self.assertIn("t-first", t2_msgs[0][0]["content"])
        self.assertNotIn("first.png", t2_msgs[0][0]["content"])
        self.assertEqual(r_d.tool_results[0].data["product"]["id"], "t-first")
        self.assertIsNotNone(r_a.pending_confirmation)
        self.assertEqual(r_a.pending_confirmation.arguments["product_id"], "t-first")

        with patch.object(dripzoid_client, "get_product_by_id", side_effect=mock_prod):
            with patch.object(dripzoid_client, "get_cart", side_effect=mock_cart):
                with patch.object(dripzoid_client, "add_to_cart", side_effect=mock_add_cart):
                    res_cfm = run_coro(
                        agent_confirm(
                            AgentConfirmRequest(confirmation_id=r_a.pending_confirmation.confirmation_id, conversation_id="conv-cont"),
                            customer=self.customer,
                        )
                    )
        self.assertEqual(res_cfm.status, "executed")
        self.assertEqual(len(add_calls), 1)

        # Order Continuity: Order history -> compact orders stored -> "status of the first order" -> get_order_status
        o_sys_msgs: list[str] = []
        o1_groq = iter([
            {"choices": [{"message": {"role": "assistant", "content": "", "tool_calls": [{"id": "o1", "function": {"name": "get_order_history", "arguments": "{}"}}]}}]},
            {"choices": [{"message": {"role": "assistant", "content": "You have 2 recent orders."}}]},
        ])
        o2_groq = iter([
            {"choices": [{"message": {"role": "assistant", "content": "", "tool_calls": [{"id": "o2", "function": {"name": "get_order_status", "arguments": json.dumps({"order_id_or_number": "DRIP-20261201-111"})}}]}}]},
            {"choices": [{"message": {"role": "assistant", "content": "Order DRIP-20261201-111 is Confirmed."}}]},
        ])

        with patch.object(dripzoid_client, "get_conversation_messages", side_effect=mock_get_msgs):
            with patch.object(dripzoid_client, "save_message", side_effect=mock_save_msg):
                with patch.object(dripzoid_client, "get_orders", side_effect=mock_orders):
                    with patch.object(groq_client, "chat_completions", side_effect=lambda **kw: next(o1_groq)):
                        r_oh = run_coro(run_agent_chat(prompt="Show my orders", customer=self.customer, conversation_id="conv-ord-cont"))
                with patch.object(dripzoid_client, "get_order_by_id", side_effect=mock_order_by_id):
                    with patch.object(dripzoid_client, "get_orders", side_effect=mock_orders):
                        with patch.object(groq_client, "chat_completions", side_effect=lambda **kw: (o_sys_msgs.append(kw["messages"][0]["content"]), next(o2_groq))[1]):
                            r_os = run_coro(run_agent_chat(prompt="What is the status of the first order?", customer=self.customer, conversation_id="conv-ord-cont"))

        self.assertEqual(len(r_oh.tool_results[0].data["orders"]), 2)
        self.assertIn("DRIP-20261201-111", o_sys_msgs[0])
        self.assertIn("ord-first-1", o_sys_msgs[0])
        self.assertEqual(r_os.tool_results[0].data["order_id"], "ord-first-1")
        self.assertEqual(r_os.tool_results[0].data["order_status"], "Confirmed")


if __name__ == "__main__":
    unittest.main()
