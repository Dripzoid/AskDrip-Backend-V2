import copy
import json
import logging
import unittest
from unittest.mock import MagicMock, patch

from app.agent.confirmations import confirmation_store
from app.agent.memory import conversation_item_context, customer_memory
from app.agent.orchestrator import run_agent_chat
from app.agent.policy import ALL_REGISTERED_TOOLS
from app.agent.tools import TOOL_ARG_MODELS, get_openai_tool_schemas
from app.core.auth import AuthenticatedCustomer
from app.core.config import settings
from app.data_refining import (
    TokenBudgetManager,
    classify_request_intent,
    estimate_schemas_tokens,
    estimate_tokens,
    get_estimator_metadata,
    optimize_conversation_history,
    select_relevant_context,
)
from app.integrations.dripzoid_client import dripzoid_client
from app.integrations.groq_client import groq_client
from tests.test_v2_security_and_auth import run_coro


class _MetricsCaptureHandler(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(record.getMessage())


class TestV2Phase3HistoryAndContextOptimizer(unittest.TestCase):
    def setUp(self) -> None:
        confirmation_store.clear()
        conversation_item_context.clear_all()
        customer_memory.clear_all()
        self.customer = AuthenticatedCustomer(
            user_id="cust-p3-1",
            email="phase3@dripzoid.com",
            raw_token="eyJhbGciOiJIUzI1NiJ9.phase3secret.sig",
            auth_method="jwt_bearer",
        )

    def tearDown(self) -> None:
        confirmation_store.clear()
        conversation_item_context.clear_all()
        customer_memory.clear_all()

    def test_a_history_optimization_preserves_pairs_drops_noise_and_is_deterministic(self):
        long_bloat_desc = "Detailed verbose styling explanation. " * 20
        raw_history = [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "Hey there! How can I help today?"},
            # Old superseded search turn with tool call & raw tool payload
            {"role": "user", "content": "Show old jackets"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": "call_old_sp", "function": {"name": "search_products", "arguments": "{}"}}],
            },
            {
                "role": "tool",
                "tool_call_id": "call_old_sp",
                "content": json.dumps({
                    "status": "success",
                    "count": 1,
                    "products": [{"id": "jkt-1", "name": "Old Jacket", "price": 2499, "images": ["https://cdn/old.png"], "jwt": "leak"}],
                }),
            },
            {"role": "assistant", "content": "Here is Old Jacket. " + long_bloat_desc},
            # Orphaned tool message that must never pass through
            {"role": "tool", "tool_call_id": "orphan_call_999", "content": json.dumps({"bad": "orphan"})},
            # Active order + confirmation context turn
            {"role": "user", "content": "Show hoodies"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": "call_new_sp", "function": {"name": "search_products", "arguments": "{}"}}],
            },
            {
                "role": "tool",
                "tool_call_id": "call_new_sp",
                "content": json.dumps({
                    "status": "success",
                    "count": 1,
                    "products": [{"id": "hoodie-9", "name": "Black Boxy Hoodie", "price": 1799, "images": ["https://cdn/h9.png"], "sizes": ["M"], "stock": 4}],
                }),
            },
            {"role": "assistant", "content": "Please confirm adding Black Boxy Hoodie to your cart."},
        ]

        res1 = optimize_conversation_history(
            raw_history,
            current_prompt="Yes confirm that hoodie",
            max_estimated_tokens=900,
            active_confirmation_summary="Add 1x Black Boxy Hoodie",
            model="openai/gpt-oss-120b",
        )
        res2 = optimize_conversation_history(
            raw_history,
            current_prompt="Yes confirm that hoodie",
            max_estimated_tokens=900,
            active_confirmation_summary="Add 1x Black Boxy Hoodie",
            model="openai/gpt-oss-120b",
        )

        # Deterministic output
        self.assertEqual(res1.selected_messages, res2.selected_messages)
        self.assertLess(res1.selected_bytes, res1.raw_bytes)
        self.assertLess(res1.selected_estimated_tokens, res1.raw_estimated_tokens)
        self.assertGreaterEqual(res1.omitted_count, 3)

        serialized = json.dumps(res1.selected_messages)
        # Orphaned tool & redundant greeting & superseded search omitted cleanly
        self.assertNotIn("orphan_call_999", serialized)
        self.assertNotIn("Hey there! How can I help today?", serialized)
        self.assertNotIn("Old Jacket", serialized)
        # Preserved hoodie turn had raw images/jwt scrubbed inside historical tool message
        self.assertIn("hoodie-9", serialized)
        self.assertNotIn("https://cdn/h9.png", serialized)
        self.assertNotIn("leak", serialized)

        # Verify tool_calls pairing integrity
        tool_call_ids_present: set[str] = set()
        for msg in res1.selected_messages:
            if msg.get("role") == "assistant" and msg.get("tool_calls"):
                for tc in msg["tool_calls"]:
                    tool_call_ids_present.add(tc["id"])
            if msg.get("role") == "tool":
                self.assertIn(msg["tool_call_id"], tool_call_ids_present)

    def test_b_intent_context_selection_prioritizes_domain_and_protects_ids(self):
        prods = [{"id": "p-1", "name": "Spider Tee", "price": 599, "sizes": ["M"], "colors": ["Black"]}]
        cart = [{"cart_id": "cart-1", "product_id": "p-1", "name": "Spider Tee", "size": "M", "color": "Black", "quantity": 1, "price": 599}]
        wl = [{"product_id": "p-wl-1", "name": "Olive Cargo", "price": 1499}]
        orders = [{"order_id": "ord-1", "order_number": "DRIP-20261202-001", "status": "Shipped", "shipment_status": "In Transit", "total_amount": 1998}]

        # Order intent -> critical_lines has order, tight budget omits unrelated product/cart/wishlist
        self.assertEqual(classify_request_intent("Where is my order DRIP-20261202-001?"), "order")
        ord_sel = select_relevant_context(
            prompt="Where is my order DRIP-20261202-001?",
            recent_products=prods,
            recent_cart_items=cart,
            recent_wishlist_items=wl,
            recent_orders=orders,
            max_estimated_tokens=60,
            model="openai/gpt-oss-120b",
        )
        self.assertIn("DRIP-20261202-001", ord_sel.formatted_text)
        self.assertIn("ord-1", ord_sel.formatted_text)
        self.assertGreater(ord_sel.omitted_count, 0)
        self.assertNotIn("Olive Cargo", ord_sel.formatted_text)

        # Product intent -> critical_lines has product IDs
        self.assertEqual(classify_request_intent("Tell me more about the first hoodie"), "product")
        prod_sel = select_relevant_context(
            prompt="Tell me more about the first hoodie",
            recent_products=prods,
            recent_orders=orders,
            max_estimated_tokens=60,
        )
        self.assertIn("p-1", prod_sel.formatted_text)
        self.assertNotIn("DRIP-20261202-001", prod_sel.formatted_text)

        # Cart intent -> critical_lines has cart_id
        self.assertEqual(classify_request_intent("Update my cart quantity to 2"), "cart")
        cart_sel = select_relevant_context(
            prompt="Update my cart quantity to 2",
            recent_cart_items=cart,
            recent_orders=orders,
            max_estimated_tokens=70,
        )
        self.assertIn("cart-1", cart_sel.formatted_text)

        # General fashion request
        self.assertEqual(classify_request_intent("What matches sage green for college?"), "general_fashion")

    def test_c_model_aware_estimation_and_dynamic_request_budget_overflow(self):
        meta_oss = get_estimator_metadata("openai/gpt-oss-120b")
        meta_llama = get_estimator_metadata("llama-3.3-70b-versatile")
        self.assertTrue(meta_oss["is_estimate"])
        self.assertEqual(meta_oss["family"], "openai_oss")
        self.assertEqual(meta_llama["family"], "llama")
        self.assertEqual(estimate_tokens("hello world", model="openai/gpt-oss-120b"), estimate_tokens("hello world", model="openai/gpt-oss-120b"))

        mgr = TokenBudgetManager(max_estimated_tokens=2200, model="openai/gpt-oss-120b")
        schemas = get_openai_tool_schemas()
        alloc = mgr.allocate_request_budget(
            system_prompt="You are AskDrip.",
            current_user_prompt="Show tees",
            tool_schemas=schemas,
            history_messages=[
                {"role": "user", "content": "Old message " * 80},
                {"role": "assistant", "content": "Recent reply"},
            ],
            entity_context_lines=["- Optional order line " + ("x" * 300)],
            critical_entity_lines=["- Last shown products: #1: id=p-crit-1, name=Tee"],
            reserved_completion_tokens=400,
            max_history_tokens=300,
            max_entity_context_tokens=150,
        )
        self.assertTrue(alloc.is_estimate)
        self.assertFalse(alloc.mandatory_overflow)
        self.assertIn("p-crit-1", alloc.selected_entity_context)
        self.assertGreater(alloc.history_omitted_count, 0)

        # Mandatory content exceeding configured tiny budget -> explicit overflow reported cleanly
        tiny_mgr = TokenBudgetManager(max_estimated_tokens=600, model="openai/gpt-oss-120b")
        overflow = tiny_mgr.allocate_request_budget(
            system_prompt="Mandatory system prompt " * 30,
            current_user_prompt="Find tees",
            tool_schemas=schemas,
            reserved_completion_tokens=400,
        )
        self.assertTrue(overflow.budget_overflow)
        self.assertTrue(overflow.mandatory_overflow)
        self.assertEqual(overflow.overflow_reason, "mandatory_prompt_exceeds_budget")

    def test_d_tool_schema_optimization_preserves_contracts_and_reduces_size(self):
        compact_schemas = get_openai_tool_schemas()
        self.assertEqual({s["function"]["name"] for s in compact_schemas}, ALL_REGISTERED_TOOLS)

        raw_uncompacted_bytes = 0
        for name, model in TOOL_ARG_MODELS.items():
            raw_schema = {"type": "function", "function": {"name": name, "description": name, "parameters": model.model_json_schema()}}
            raw_uncompacted_bytes += len(json.dumps(raw_schema, separators=(",", ":")).encode("utf-8"))

        compact_bytes = len(json.dumps(compact_schemas, separators=(",", ":")).encode("utf-8"))
        self.assertLess(compact_bytes, raw_uncompacted_bytes)
        self.assertGreater(estimate_schemas_tokens(compact_schemas, model="openai/gpt-oss-120b"), 0)

        by_name = {s["function"]["name"]: s["function"] for s in compact_schemas}
        sp_props = by_name["search_products"]["parameters"]["properties"]
        self.assertEqual(by_name["search_products"]["parameters"]["required"], ["query"])
        self.assertEqual(sp_props["limit"]["minimum"], 1)
        self.assertEqual(sp_props["limit"]["maximum"], 20)
        self.assertEqual(by_name["add_to_cart"]["parameters"]["required"], ["product_id"])
        self.assertEqual(by_name["update_cart"]["parameters"]["required"], ["cart_id", "quantity"])

    def test_e_orchestrator_context_optimization_provider_usage_and_overflow_handling(self):
        handler = _MetricsCaptureHandler()
        metrics_logger = logging.getLogger("app.agent.metrics")
        metrics_logger.addHandler(handler)
        old_level = metrics_logger.level
        metrics_logger.setLevel(logging.INFO)

        captured_messages: list[list[dict]] = []
        search_calls = 0

        async def mock_get_msgs(token, *, conversation_id):
            return [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "Welcome to AskDrip!"},
                {"role": "user", "content": "Show hoodies"},
                {"role": "assistant", "content": "Found Spider Hoodie (prod-h1)."},
            ]

        async def mock_save(**kwargs):
            return {"success": True}

        async def mock_search(**kwargs):
            nonlocal search_calls
            search_calls += 1
            return [
                {
                    "id": "prod-t1",
                    "name": "Graphic Oversized Tee",
                    "price": 699,
                    "images": ["https://cdn.dripzoid.com/t1.png"],
                    "sizes": ["M", "L"],
                    "sizeStock": {"M": 5, "L": 3},
                    "stock": 8,
                    "semanticScore": 0.93,
                }
            ]

        groq_turns = iter([
            {
                "choices": [{
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [{"id": "call_s1", "function": {"name": "search_products", "arguments": json.dumps({"query": "graphic tee"})}}],
                    }
                }],
                "usage": {"prompt_tokens": 1800, "completion_tokens": 22, "total_tokens": 1822},
            },
            {
                "choices": [{
                    "message": {
                        "role": "assistant",
                        "content": "Here is the Graphic Oversized Tee for ₹699.",
                    }
                }],
                "usage": {"prompt_tokens": 1950, "completion_tokens": 18, "total_tokens": 1968},
            },
        ])

        async def mock_groq_post(url, json=None, headers=None):
            captured_messages.append(copy.deepcopy(json["messages"]))
            payload = next(groq_turns)
            resp = MagicMock()
            resp.status_code = 200
            resp.json.return_value = payload
            return resp

        mock_http = MagicMock()
        mock_http.is_closed = False
        mock_http.post = mock_groq_post

        try:
            with patch.object(settings, "GROQ_API_KEY", "gsk_test_dummy"):
                with patch.object(groq_client, "_client", mock_http):
                    with patch.object(dripzoid_client, "get_conversation_messages", side_effect=mock_get_msgs):
                        with patch.object(dripzoid_client, "save_message", side_effect=mock_save):
                            with patch.object(dripzoid_client, "search_products", side_effect=mock_search):
                                res = run_coro(
                                    run_agent_chat(
                                        prompt="Show graphic tees",
                                        customer=self.customer,
                                        conversation_id="conv-p3-opt",
                                    )
                                )

            # Also verify overflow returns explicit error without calling Groq
            with patch.object(settings, "MAX_CONTEXT_TOKENS", 600):
                with patch.object(dripzoid_client, "get_conversation_messages", return_value=[]):
                    res_overflow = run_coro(
                        run_agent_chat(
                            prompt="Show graphic tees",
                            customer=self.customer,
                            conversation_id="conv-p3-overflow",
                        )
                    )
        finally:
            metrics_logger.removeHandler(handler)
            metrics_logger.setLevel(old_level)

        self.assertTrue(res.success)
        self.assertEqual(search_calls, 1)
        self.assertEqual(res.products[0]["images"], ["https://cdn.dripzoid.com/t1.png"])

        # Old redundant greeting omitted in Groq messages
        sent_history_text = json.dumps(captured_messages[0][1:-1])
        self.assertNotIn("Welcome to AskDrip!", sent_history_text)
        self.assertIn("Spider Hoodie", sent_history_text)

        # Overflow response handled safely
        self.assertFalse(res_overflow.success)
        self.assertIn("budget", res_overflow.error.lower())

        chat_logs = [
            json.loads(m.split("V2 agent chat metrics: ", 1)[1])
            for m in handler.messages
            if m.startswith("V2 agent chat metrics: ")
        ]
        self.assertEqual(len(chat_logs), 2)
        m_ok = chat_logs[0]
        ctx_opt = m_ok["context_optimization"]
        self.assertTrue(ctx_opt["is_estimate"])
        self.assertEqual(ctx_opt["raw_history_messages"], 4)
        self.assertEqual(ctx_opt["selected_history_messages"], 2)
        self.assertEqual(ctx_opt["history_omitted_count"], 2)
        self.assertEqual(ctx_opt["tool_schema_count"], 15)
        self.assertEqual(ctx_opt["actual_groq_prompt_tokens"], 3750)
        self.assertEqual(ctx_opt["actual_groq_completion_tokens"], 40)
        self.assertFalse(ctx_opt["budget_overflow"])

        m_ov = chat_logs[1]
        self.assertTrue(m_ov["context_optimization"]["budget_overflow"])
        for leak in ("phase3secret", "phase3@dripzoid.com", "Show graphic tees", "prod-t1"):
            self.assertNotIn(leak, json.dumps(m_ok))


if __name__ == "__main__":
    unittest.main()
