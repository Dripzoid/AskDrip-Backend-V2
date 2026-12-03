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
    project_cart,
    project_order_details,
    project_order_history,
    project_product_details,
    project_product_search,
    project_shipment_tracking,
    project_tool_result,
    project_wishlist,
    safe_json_dumps,
)
from app.integrations.dripzoid_client import dripzoid_client
from app.integrations.groq_client import groq_client
from app.schemas.agent import AgentConfirmRequest
from tests.test_v2_security_and_auth import run_coro


class _MetricsListHandler(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(record.getMessage())


class TestV2DataRefiningProjections(unittest.TestCase):
    def setUp(self) -> None:
        confirmation_store.clear()
        conversation_item_context.clear_all()
        customer_memory.clear_all()
        self.customer = AuthenticatedCustomer(
            user_id="cust-drl-1",
            email="drl.shopper@dripzoid.com",
            raw_token="eyJhbGciOiJIUzI1NiJ9.secret_drl_payload.sig",
            auth_method="jwt_bearer",
        )

    def tearDown(self) -> None:
        confirmation_store.clear()
        conversation_item_context.clear_all()
        customer_memory.clear_all()

    def test_product_search_projection_all_checks(self):
        raw = {
            "status": "success",
            "count": 2,
            "products": [
                {
                    "id": "tee-101",
                    "name": "Spider Printed Sweat T-Shirt",
                    "slug": "spider-printed-sweat-tee",
                    "price": 599,
                    "actualPrice": 999,
                    "originalPrice": 999,
                    "category": "tshirts",
                    "subcategory": "oversized",
                    "description": "Heavyweight 240gsm French terry cotton tee with distressed back print.",
                    "colors": ["Black", "Cream"],
                    "sizes": ["S", "M", "L"],
                    "sizeStock": {"S": 0, "M": 5, "L": 2},
                    "stock": 7,
                    "totalStock": 7,
                    "image": "https://cdn.dripzoid.com/t1.png",
                    "images": ["https://cdn.dripzoid.com/t1.png", "https://cdn.dripzoid.com/t1b.png"],
                    "rating": 4.8,
                    "semanticScore": 0.9123,
                    "jwt": "secret-jwt",
                },
                {
                    "id": "tee-102",
                    "name": "Minimal Boxy Tee",
                    "price": 499,
                    "colors": ["White"],
                    "sizes": ["M"],
                    "sizeStock": {"M": 3},
                    "stock": 3,
                    "images": ["https://cdn.dripzoid.com/t2.png"],
                },
            ],
            "filter_report": {"backend_applied": [], "post_filtered": []},
        }
        snapshot = copy.deepcopy(raw)

        llm = project_product_search(raw, audience="llm")
        fe = project_product_search(raw, audience="frontend")

        self.assertEqual(raw, snapshot)
        self.assertEqual(llm.data["count"], 2)
        first_llm = llm.data["products"][0]
        self.assertEqual(first_llm["product_id"], "tee-101")
        self.assertEqual(first_llm["available_sizes"], ["M", "L"])
        self.assertEqual(first_llm["available_colors"], ["Black", "Cream"])
        self.assertEqual(first_llm["stock"], 7)
        self.assertNotIn("images", first_llm)
        self.assertNotIn("image", first_llm)
        self.assertNotIn("slug", first_llm)
        self.assertNotIn("jwt", first_llm)
        self.assertNotIn("filter_report", llm.data)

        first_fe = fe.data["products"][0]
        self.assertEqual(first_fe["images"], ["https://cdn.dripzoid.com/t1.png", "https://cdn.dripzoid.com/t1b.png"])
        self.assertEqual(first_fe["slug"], "spider-printed-sweat-tee")
        self.assertIn("filter_report", fe.data)

        # Invalid upstream list & negative price rejected
        with self.assertRaises(RefinementError):
            project_product_search({"status": "success", "products": "not-a-list"})
        with self.assertRaises(RefinementError):
            project_product_search({"status": "success", "products": [{"id": "p1", "name": "Bad", "price": -5}]})

    def test_product_details_projection_keeps_variant_inventory_excludes_images(self):
        raw = {
            "status": "success",
            "product": {
                "id": "hoodie-55",
                "name": "Boxy Drop-Shoulder Hoodie",
                "slug": "boxy-hoodie",
                "price": 1799,
                "actualPrice": 2499,
                "category": "hoodies",
                "subcategory": "fleece",
                "description": "420gsm brushed cotton fleece.",
                "colors": ["Charcoal", "Sage"],
                "sizes": ["M", "L", "XL"],
                "sizeStock": {"M": 4, "L": 0, "XL": 2},
                "stock": 6,
                "image": "https://cdn.dripzoid.com/h1.png",
                "images": ["https://cdn.dripzoid.com/h1.png", "https://cdn.dripzoid.com/h2.png"],
                "rating": 4.9,
                "authorization": "Bearer bad-secret",
            },
        }
        snapshot = copy.deepcopy(raw)
        llm = project_product_details(raw, audience="llm")
        fe = project_product_details(raw, audience="frontend")

        self.assertEqual(raw, snapshot)
        prod_llm = llm.data["product"]
        self.assertEqual(prod_llm["product_id"], "hoodie-55")
        self.assertEqual(prod_llm["sizeStock"], {"M": 4, "L": 0, "XL": 2})
        self.assertEqual(prod_llm["available_colors"], ["Charcoal", "Sage"])
        self.assertNotIn("images", prod_llm)
        self.assertNotIn("slug", prod_llm)
        self.assertNotIn("authorization", prod_llm)

        self.assertEqual(fe.data["product"]["images"], ["https://cdn.dripzoid.com/h1.png", "https://cdn.dripzoid.com/h2.png"])
        self.assertNotIn("authorization", fe.data["product"])

        with self.assertRaises(RefinementError):
            project_product_details({"status": "success", "product": ["not-a-dict"]})

    def test_cart_projection_preserves_cart_and_product_ids_for_llm_and_images_for_frontend(self):
        raw = {
            "status": "success",
            "summary": "Cart has 2 item(s).",
            "items": [
                {
                    "cart_id": "cart-row-1",
                    "product_id": "prod-1",
                    "quantity": 2,
                    "selectedSize": "M",
                    "selectedColor": "Black",
                    "name": "Acid Wash Tee",
                    "price": 999,
                    "images": ["https://cdn.dripzoid.com/c1.png"],
                    "stock": 5,
                    "cookie": "session=xyz",
                }
            ],
            "item_count": 2,
            "subtotal": 1998.0,
            "currency": "INR",
            "note": "Dripzoid automatically validates and adjusts cart stock on retrieval.",
        }
        snapshot = copy.deepcopy(raw)
        llm = project_cart(raw, audience="llm")
        fe = project_cart(raw, audience="frontend")

        self.assertEqual(raw, snapshot)
        self.assertEqual(llm.data["subtotal"], 1998.0)
        self.assertEqual(llm.data["currency"], "INR")
        self.assertEqual(llm.data["items"][0]["cart_id"], "cart-row-1")
        self.assertEqual(llm.data["items"][0]["product_id"], "prod-1")
        self.assertNotIn("images", llm.data["items"][0])
        self.assertNotIn("note", llm.data)
        self.assertNotIn("cookie", llm.data["items"][0])

        self.assertEqual(fe.data["items"][0]["images"], ["https://cdn.dripzoid.com/c1.png"])
        self.assertEqual(fe.data["note"], raw["note"])

        with self.assertRaises(RefinementError):
            project_cart({"status": "success", "items": [{"cart_id": "c1", "product_id": "p1", "quantity": True, "price": 100}]})

    def test_wishlist_projection_excludes_row_id_from_llm_preserves_for_frontend(self):
        raw = {
            "status": "success",
            "summary": "Wishlist has 1 saved item(s).",
            "count": 1,
            "items": [
                {
                    "id": "wishlist-row-99",
                    "product_id": "prod-w-456",
                    "name": "Spider Printed Sweat T-Shirt",
                    "price": 599,
                    "images": ["https://example.com/i1.png"],
                    "created_at": "2026-12-02T07:26:00Z",
                    "x_internal_key": "internal-secret",
                }
            ],
        }
        llm = project_wishlist(raw, audience="llm")
        fe = project_wishlist(raw, audience="frontend")

        self.assertEqual(llm.data["items"][0], {"product_id": "prod-w-456", "name": "Spider Printed Sweat T-Shirt", "price": 599.0})
        self.assertNotIn("id", llm.data["items"][0])
        self.assertNotIn("images", llm.data["items"][0])
        self.assertNotIn("created_at", llm.data["items"][0])

        self.assertEqual(fe.data["items"][0]["id"], "wishlist-row-99")
        self.assertEqual(fe.data["items"][0]["images"], ["https://example.com/i1.png"])
        self.assertEqual(fe.data["items"][0]["created_at"], "2026-12-02T07:26:00Z")

    def test_order_history_order_details_and_shipment_tracking_projections(self):
        raw_history = {
            "status": "success",
            "count": 1,
            "empty": False,
            "history_truncated": False,
            "order_summaries": [
                {
                    "id": "ord-1",
                    "orderNumber": "DRIP-20261202-001",
                    "createdAt": "2026-12-02T10:00:00Z",
                    "totalAmount": 1998,
                    "paymentMethod": "RAZORPAY",
                    "paymentStatus": "PAID",
                    "orderStatus": "Shipped",
                    "shipmentStatus": "In Transit",
                    "deliveryDate": "2026-12-05",
                    "courierName": "Delhivery",
                    "trackingNumber": "AWB999",
                    "itemCount": 1,
                }
            ],
            "orders": [
                {
                    "id": "ord-1",
                    "orderNumber": "DRIP-20261202-001",
                    "status": "Shipped",
                    "totalAmount": 1998,
                    "paymentMethod": "RAZORPAY",
                    "paymentStatus": "PAID",
                    "deliveryDate": "2026-12-05",
                    "createdAt": "2026-12-02T10:00:00Z",
                    "destination": {"city": "Hyderabad", "state": "Telangana", "pincode": "500081", "country": "India"},
                    "shippingAddress": {"street": "123 Secret Street", "phone": "9999999999"},
                    "items": [{"productId": "p1", "name": "Graphic Tee", "quantity": 2, "price": 999, "size": "M", "color": "Black"}],
                    "shipment": {
                        "shipmentStatus": "In Transit",
                        "courierName": "Delhivery",
                        "awbCode": "AWB999",
                        "trackingEvents": [{"status": "IT", "activity": "Left hub", "location": "Mumbai"}],
                    },
                }
            ],
            "meta": {"total": 1},
        }
        hist_llm = project_order_history(raw_history, audience="llm")
        hist_fe = project_order_history(raw_history, audience="frontend")
        self.assertNotIn("order_summaries", hist_llm.data)
        self.assertNotIn("meta", hist_llm.data)
        self.assertNotIn("shippingAddress", json.dumps(hist_llm.data))
        self.assertNotIn("123 Secret Street", json.dumps(hist_llm.data))
        self.assertEqual(hist_llm.data["orders"][0]["order_number"], "DRIP-20261202-001")
        self.assertEqual(hist_llm.data["orders"][0]["items_summary"][0]["name"], "Graphic Tee")
        self.assertIn("order_summaries", hist_fe.data)
        self.assertIn("meta", hist_fe.data)

        raw_details = {
            "status": "success",
            "order": raw_history["orders"][0],
            "tracking_summary": {
                "tracking_number": "AWB999",
                "courier_name": "Delhivery",
                "shipment_status": "In Transit",
                "latest_event": {"status": "IT", "activity": "Left hub", "location": "Mumbai", "timestamp": "2026-12-02T18:00:00Z"},
                "events": [{"status": "IT", "activity": "Left hub", "location": "Mumbai", "timestamp": "2026-12-02T18:00:00Z"}],
            },
        }
        det_llm = project_order_details(raw_details, audience="llm")
        det_fe = project_order_details(raw_details, audience="frontend")
        self.assertEqual(det_llm.data["order"]["shipping_region"], {"city": "Hyderabad", "state": "Telangana"})
        self.assertNotIn("pincode", json.dumps(det_llm.data["order"]))
        self.assertNotIn("9999999999", json.dumps(det_llm.data))
        self.assertIn("tracking_summary", det_fe.data)

        raw_track = {
            "status": "success",
            "tracking_available": True,
            "shipment_created": True,
            "awb_assigned": True,
            "has_tracking_events": True,
            "order_id": "ord-1",
            "order_number": "DRIP-20261202-001",
            "order_status": "Shipped",
            "shipment_status": "In Transit",
            "tracking_summary": {
                "tracking_number": "AWB999",
                "courier_name": "Delhivery",
                "tracking_url": "https://track.delhivery.com/AWB999",
                "shipment_status": "In Transit",
                "latest_event": {"status": "IT", "activity": "Arrived HYD", "location": "Hyderabad", "timestamp": "2026-12-03T09:00:00Z"},
                "timestamps": {"estimated_delivery": "2026-12-05"},
                "events": [
                    {"status": "IT", "activity": "Arrived HYD", "location": "Hyderabad", "timestamp": "2026-12-03T09:00:00Z"},
                    {"status": "PU", "activity": "Picked up", "location": "Mumbai", "timestamp": "2026-12-02T09:00:00Z"},
                    {"status": "MN", "activity": "Manifested", "location": "Mumbai", "timestamp": "2026-12-01T18:00:00Z"},
                    {"status": "CR", "activity": "Order Created", "location": "Mumbai", "timestamp": "2026-12-01T10:00:00Z"},
                ],
            },
            "shipment": {
                "shipmentStatus": "In Transit",
                "courierName": "Delhivery",
                "awbCode": "AWB999",
                "trackingEvents": [{"status": "RAW_DUP"}],
            },
        }
        tr_llm = project_shipment_tracking(raw_track, audience="llm")
        tr_fe = project_shipment_tracking(raw_track, audience="frontend")
        self.assertEqual(len(tr_llm.data["recent_events"]), 3)
        self.assertNotIn("RAW_DUP", json.dumps(tr_llm.data))
        self.assertEqual(tr_llm.data["estimated_delivery"], "2026-12-05")
        self.assertIn("shipment", tr_fe.data)

        # Ensure safe_json_dumps works cleanly across all outputs
        for proj in (hist_llm, det_llm, tr_llm, hist_fe, det_fe, tr_fe):
            safe_json_dumps(proj.data)

    def test_orchestrator_sends_refined_projection_to_groq_preserves_frontend_and_metrics(self):
        handler = _MetricsListHandler()
        metrics_logger = logging.getLogger("app.agent.metrics")
        metrics_logger.addHandler(handler)
        old_level = metrics_logger.level
        metrics_logger.setLevel(logging.INFO)

        captured_groq_messages: list[list[dict]] = []
        wl_calls = 0

        async def mock_get_msgs(token, *, conversation_id):
            return []

        async def mock_save(**kwargs):
            return {"success": True}

        async def mock_get_wishlist(token):
            nonlocal wl_calls
            wl_calls += 1
            return [
                {
                    "id": "wishlist-row-500",
                    "product_id": "prod-w-500",
                    "name": "Oversized Heavyweight Tee",
                    "price": 799,
                    "images": ["https://cdn.dripzoid.com/w1.png", "https://cdn.dripzoid.com/w2.png"],
                    "created_at": "2026-12-02T07:26:00Z",
                }
            ]

        async def mock_search_products(**kwargs):
            return [
                {
                    "id": "prod-s-1",
                    "name": "Streetwear Cargo",
                    "slug": "streetwear-cargo",
                    "price": 1499,
                    "images": ["https://cdn.dripzoid.com/cargo1.png", "https://cdn.dripzoid.com/cargo2.png"],
                    "colors": ["Olive"],
                    "sizes": ["M", "L"],
                    "sizeStock": {"M": 4, "L": 2},
                    "stock": 6,
                    "semanticScore": 0.95,
                }
            ]

        groq_turns = iter([
            {
                "choices": [{
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {"id": "call_wl", "function": {"name": "view_wishlist", "arguments": "{}"}},
                            {"id": "call_sp", "function": {"name": "search_products", "arguments": json.dumps({"query": "cargo"})}},
                        ],
                    }
                }]
            },
            {
                "choices": [{
                    "message": {
                        "role": "assistant",
                        "content": "You have Oversized Heavyweight Tee in your wishlist, and I found Streetwear Cargo.",
                    }
                }]
            },
        ])

        async def mock_groq(**kwargs):
            captured_groq_messages.append(copy.deepcopy(kwargs["messages"]))
            return next(groq_turns)

        try:
            with patch.object(dripzoid_client, "get_conversation_messages", side_effect=mock_get_msgs):
                with patch.object(dripzoid_client, "save_message", side_effect=mock_save):
                    with patch.object(dripzoid_client, "get_wishlist", side_effect=mock_get_wishlist):
                        with patch.object(dripzoid_client, "search_products", side_effect=mock_search_products):
                            with patch.object(groq_client, "chat_completions", side_effect=mock_groq):
                                res = run_coro(
                                    run_agent_chat(
                                        prompt="Check my wishlist and search cargos",
                                        customer=self.customer,
                                        conversation_id="conv-drl-1",
                                    )
                                )
        finally:
            metrics_logger.removeHandler(handler)
            metrics_logger.setLevel(old_level)

        self.assertTrue(res.success)
        self.assertEqual(wl_calls, 1)  # Executed ONCE
        self.assertEqual(len(res.tool_results), 2)

        # Tool call ordering preserved in Groq messages
        second_turn_msgs = captured_groq_messages[1]
        tool_msgs = [m for m in second_turn_msgs if m.get("role") == "tool"]
        self.assertEqual([m["tool_call_id"] for m in tool_msgs], ["call_wl", "call_sp"])

        wl_to_groq = json.loads(tool_msgs[0]["content"])
        sp_to_groq = json.loads(tool_msgs[1]["content"])

        # Groq received refined projections
        self.assertEqual(wl_to_groq["items"], [{"product_id": "prod-w-500", "name": "Oversized Heavyweight Tee", "price": 799.0}])
        self.assertNotIn("images", json.dumps(wl_to_groq))
        self.assertNotIn("wishlist-row-500", json.dumps(wl_to_groq))
        self.assertNotIn("images", json.dumps(sp_to_groq))
        self.assertEqual(sp_to_groq["products"][0]["product_id"], "prod-s-1")

        # Frontend received complete untouched tool results & products
        fe_wl = res.tool_results[0].data
        fe_sp = res.tool_results[1].data
        self.assertEqual(fe_wl["items"][0]["id"], "wishlist-row-500")
        self.assertEqual(fe_wl["items"][0]["images"], ["https://cdn.dripzoid.com/w1.png", "https://cdn.dripzoid.com/w2.png"])
        self.assertEqual(fe_sp["products"][0]["images"], ["https://cdn.dripzoid.com/cargo1.png", "https://cdn.dripzoid.com/cargo2.png"])
        self.assertEqual(res.products[0]["images"], ["https://cdn.dripzoid.com/cargo1.png", "https://cdn.dripzoid.com/cargo2.png"])

        # Non-PII metrics recorded cleanly
        chat_logs = [
            json.loads(m.split("V2 agent chat metrics: ", 1)[1])
            for m in handler.messages
            if m.startswith("V2 agent chat metrics: ")
        ]
        self.assertEqual(len(chat_logs), 1)
        m = chat_logs[0]
        self.assertEqual(len(m["refinements"]), 2)
        self.assertTrue(all(r["success"] is True and r["refined_bytes"] < r["raw_bytes"] for r in m["refinements"]))
        serialized_metrics = json.dumps(m)
        for leak in ("secret_drl_payload", "drl.shopper@dripzoid.com", "wishlist-row-500", "prod-w-500", "prod-s-1"):
            self.assertNotIn(leak, serialized_metrics)

    def test_orchestrator_refinement_failure_does_not_fabricate_and_preserves_diagnostics(self):
        async def mock_exec_bad(*args, **kwargs):
            return {
                "status": "success",
                "count": 1,
                "products": [{"id": "bad-1", "name": "Bad Price Tee", "price": -99}],
            }

        groq_turns = iter([
            {
                "choices": [{
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [{"id": "c_bad", "function": {"name": "search_products", "arguments": json.dumps({"query": "tee"})}}],
                    }
                }]
            },
            {
                "choices": [{
                    "message": {
                        "role": "assistant",
                        "content": "Sorry, there was a validation issue with product data.",
                    }
                }]
            },
        ])
        captured = []

        async def mock_groq(**kwargs):
            captured.append(copy.deepcopy(kwargs["messages"]))
            return next(groq_turns)

        with patch.object(dripzoid_client, "get_conversation_messages", return_value=[]):
            with patch.object(dripzoid_client, "save_message", return_value={"success": True}):
                with patch("app.agent.orchestrator.execute_automatic_tool", side_effect=mock_exec_bad):
                    with patch.object(groq_client, "chat_completions", side_effect=mock_groq):
                        res = run_coro(run_agent_chat(prompt="Find tees", customer=self.customer, conversation_id="conv-bad-ref"))

        self.assertTrue(res.success)
        tool_msg = json.loads([m for m in captured[1] if m.get("role") == "tool"][0]["content"])
        self.assertEqual(tool_msg["status"], "error")
        self.assertIn("validation", tool_msg["error"].lower())
        self.assertEqual(res.tool_results[0].data["products"][0]["id"], "bad-1")

    def test_multi_turn_search_detail_first_item_to_confirmed_add_to_cart(self):
        products_catalog = {
            "tee-1": {
                "id": "tee-1",
                "name": "Spider Printed Sweat T-Shirt",
                "price": 599,
                "description": "Heavyweight printed cotton tee",
                "colors": ["Black", "White"],
                "sizes": ["M", "L"],
                "sizeStock": {"M": 4, "L": 2},
                "stock": 6,
                "images": ["https://cdn.dripzoid.com/spider.png"],
            },
            "tee-2": {
                "id": "tee-2",
                "name": "Skull Graphic Tee",
                "price": 699,
                "colors": ["Black"],
                "sizes": ["L"],
                "sizeStock": {"L": 3},
                "stock": 3,
                "images": ["https://cdn.dripzoid.com/skull.png"],
            },
        }
        history_store: list[dict] = []
        add_calls: list[dict] = []

        async def mock_get_msgs(token, *, conversation_id):
            return list(history_store)

        async def mock_save_msg(**kwargs):
            history_store.append({"role": kwargs["role"], "content": kwargs["content"]})
            return {"success": True}

        async def mock_search(**kwargs):
            return [products_catalog["tee-1"], products_catalog["tee-2"]]

        async def mock_get_prod(pid):
            return products_catalog[pid]

        async def mock_get_cart(token):
            return []

        async def mock_add_cart(token, **kwargs):
            add_calls.append(kwargs)
            return {"id": "cart-created-1", "created": True}

        # Turn 1: Search
        t1_groq = iter([
            {"choices": [{"message": {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "function": {"name": "search_products", "arguments": json.dumps({"query": "printed t-shirts"})}}]}}]},
            {"choices": [{"message": {"role": "assistant", "content": "1. Spider Printed Sweat T-Shirt (₹599) 2. Skull Graphic Tee (₹699)."}}]},
        ])
        with patch.object(dripzoid_client, "get_conversation_messages", side_effect=mock_get_msgs):
            with patch.object(dripzoid_client, "save_message", side_effect=mock_save_msg):
                with patch.object(dripzoid_client, "search_products", side_effect=mock_search):
                    with patch.object(groq_client, "chat_completions", side_effect=lambda **kw: next(t1_groq)):
                        r1 = run_coro(run_agent_chat(prompt="Show printed t-shirts", customer=self.customer, conversation_id="conv-mt"))
        self.assertEqual(len(r1.products), 2)

        # Turn 2: Ask about "the first one" -> get_product_details("tee-1")
        t2_sys = []
        t2_groq = iter([
            {"choices": [{"message": {"role": "assistant", "content": "", "tool_calls": [{"id": "c2", "function": {"name": "get_product_details", "arguments": json.dumps({"product_id": "tee-1"})}}]}}]},
            {"choices": [{"message": {"role": "assistant", "content": "Spider Printed Sweat T-Shirt is available in Black/White and sizes M, L."}}]},
        ])

        async def mock_groq_t2(**kwargs):
            t2_sys.append(kwargs["messages"][0]["content"])
            return next(t2_groq)

        with patch.object(dripzoid_client, "get_conversation_messages", side_effect=mock_get_msgs):
            with patch.object(dripzoid_client, "save_message", side_effect=mock_save_msg):
                with patch.object(dripzoid_client, "get_product_by_id", side_effect=mock_get_prod):
                    with patch.object(groq_client, "chat_completions", side_effect=mock_groq_t2):
                        r2 = run_coro(run_agent_chat(prompt="Tell me more about the first one", customer=self.customer, conversation_id="conv-mt"))
        self.assertIn("tee-1", t2_sys[0])
        self.assertIsNone(r2.pending_confirmation)

        # Turn 3: Add size M Black to cart -> pending_confirmation created -> confirm executes once
        t3_groq = iter([
            {"choices": [{"message": {"role": "assistant", "content": "", "tool_calls": [{"id": "c3", "function": {"name": "add_to_cart", "arguments": json.dumps({"product_id": "tee-1", "quantity": 1, "selected_size": "m", "selected_color": "black"})}}]}}]},
            {"choices": [{"message": {"role": "assistant", "content": "Please confirm adding Spider Printed Sweat T-Shirt (M, Black) to your cart."}}]},
        ])
        with patch.object(dripzoid_client, "get_conversation_messages", side_effect=mock_get_msgs):
            with patch.object(dripzoid_client, "save_message", side_effect=mock_save_msg):
                with patch.object(dripzoid_client, "get_product_by_id", side_effect=mock_get_prod):
                    with patch.object(dripzoid_client, "get_cart", side_effect=mock_get_cart):
                        with patch.object(groq_client, "chat_completions", side_effect=lambda **kw: next(t3_groq)):
                            r3 = run_coro(run_agent_chat(prompt="Add size M black to my cart", customer=self.customer, conversation_id="conv-mt"))

        self.assertEqual(len(add_calls), 0)
        self.assertIsNotNone(r3.pending_confirmation)
        self.assertEqual(r3.pending_confirmation.arguments, {"product_id": "tee-1", "quantity": 1, "selected_size": "M", "selected_color": "Black"})

        with patch.object(dripzoid_client, "get_product_by_id", side_effect=mock_get_prod):
            with patch.object(dripzoid_client, "get_cart", side_effect=mock_get_cart):
                with patch.object(dripzoid_client, "add_to_cart", side_effect=mock_add_cart):
                    confirmed = run_coro(
                        agent_confirm(
                            AgentConfirmRequest(
                                confirmation_id=r3.pending_confirmation.confirmation_id,
                                conversation_id="conv-mt",
                            ),
                            customer=self.customer,
                        )
                    )
        self.assertEqual(confirmed.status, "executed")
        self.assertEqual(len(add_calls), 1)


if __name__ == "__main__":
    unittest.main()
