import asyncio
import json
import logging
import time
import unittest
from unittest.mock import patch

import httpx
from fastapi import HTTPException

from app.agent.confirmations import confirmation_store
from app.agent.memory import conversation_item_context, customer_memory
from app.agent.orchestrator import run_agent_chat
from app.agent.tools import (
    execute_automatic_tool,
    execute_confirmed_action,
    prepare_confirmation_request,
    validate_tool_args,
)
from app.core.auth import AuthenticatedCustomer
from app.core.config import settings
from app.core.rate_limit import rate_limiter
from app.integrations.dripzoid_client import (
    DripzoidClient,
    DripzoidUpstreamError,
    dripzoid_client,
)
from app.integrations.groq_client import groq_client
from app.main import app
from tests.test_v2_security_and_auth import make_hs256_jwt, run_coro


class _ListHandler(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(record.getMessage())


def _fake_response(status_code: int, body):
    req = httpx.Request("GET", "https://dripzoid.test/api")
    return httpx.Response(status_code=status_code, json=body, request=req)


class TestV2CartWishlistAndHITL(unittest.TestCase):
    def setUp(self) -> None:
        confirmation_store.clear()
        conversation_item_context.clear_all()
        customer_memory.clear_all()
        self.customer = AuthenticatedCustomer(
            user_id="cust-cw-1",
            email="shopper.cw@dripzoid.com",
            raw_token="secret.jwt.token.cw1",
            auth_method="jwt_bearer",
        )

    def tearDown(self) -> None:
        confirmation_store.clear()
        conversation_item_context.clear_all()
        customer_memory.clear_all()

    def test_view_cart_and_view_wishlist_read_only_and_malformed_upstream(self):
        async def mock_cart(token):
            return [
                {
                    "cart_id": "cart-10",
                    "product_id": "prod-1",
                    "quantity": 2,
                    "selectedSize": "M",
                    "selectedColor": "Black",
                    "name": "Heavyweight Hoodie",
                    "price": "1499.50",
                    "images": ["https://cdn.example/h.jpg"],
                    "stock": 5,
                }
            ]

        async def mock_wishlist(token):
            return [
                {
                    "id": "wl-row-1",
                    "product_id": "prod-2",
                    "name": "Olive Cargo Pants",
                    "price": 1799,
                    "images": [],
                    "created_at": "2026-12-01T10:00:00Z",
                }
            ]

        with patch.object(dripzoid_client, "get_cart", side_effect=mock_cart):
            cart_res = run_coro(execute_automatic_tool("view_cart", validate_tool_args("view_cart", {}), self.customer))
        self.assertEqual(cart_res["status"], "success")
        self.assertEqual(cart_res["item_count"], 2)
        self.assertEqual(cart_res["subtotal"], 2999.0)
        self.assertEqual(cart_res["items"][0]["cart_id"], "cart-10")

        with patch.object(dripzoid_client, "get_wishlist", side_effect=mock_wishlist):
            wl_res = run_coro(execute_automatic_tool("view_wishlist", validate_tool_args("view_wishlist", {}), self.customer))
        self.assertEqual(wl_res["status"], "success")
        self.assertEqual(wl_res["count"], 1)
        self.assertEqual(wl_res["items"][0]["product_id"], "prod-2")

        # Malformed numeric cart fields from upstream must not crash with uncaught ValueError
        async def mock_bad_cart(token):
            return [
                {
                    "cart_id": "cart-bad",
                    "product_id": "prod-1",
                    "quantity": "not-a-number",
                    "price": 999,
                    "stock": 2,
                }
            ]

        with patch.object(dripzoid_client, "get_cart", side_effect=mock_bad_cart):
            bad_res = run_coro(execute_automatic_tool("view_cart", validate_tool_args("view_cart", {}), self.customer))
        self.assertEqual(bad_res["status"], "unavailable")
        self.assertIn("Malformed", bad_res["error"])

    def test_dripzoid_client_rejects_malformed_cart_and_wishlist_shapes(self):
        client = DripzoidClient()

        async def _fake_bad_cart_request(method, path, **kwargs):
            return {"unexpected": "dict-instead-of-list"}

        with patch.object(client, "_request", side_effect=_fake_bad_cart_request):
            with self.assertRaises(DripzoidUpstreamError):
                run_coro(client.get_cart("tok"))
            with self.assertRaises(DripzoidUpstreamError):
                run_coro(client.get_wishlist("tok"))

        async def _fake_list_with_non_dict(method, path, **kwargs):
            return ["not-a-dict"]

        with patch.object(client, "_request", side_effect=_fake_list_with_non_dict):
            with self.assertRaises(DripzoidUpstreamError):
                run_coro(client.get_cart("tok"))

        async def _fake_non_dict_mutation(method, path, **kwargs):
            return ["unexpected-list"]

        with patch.object(client, "_request", side_effect=_fake_non_dict_mutation):
            with self.assertRaises(DripzoidUpstreamError):
                run_coro(client.add_to_cart("tok", product_id="p1", quantity=1))
            with self.assertRaises(DripzoidUpstreamError):
                run_coro(client.remove_from_wishlist("tok", product_id="p1"))

    def test_add_to_cart_variant_canonicalization_cumulative_stock_and_validations(self):
        product = {
            "id": "hoodie-1",
            "name": "Dripzoid Hoodie",
            "price": 1999,
            "colors": ["Black", "Olive"],
            "sizes": ["S", "M", "L"],
            "sizeStock": {"S": 0, "M": 3, "L": 2},
            "stock": 5,
        }

        async def mock_get_product(pid):
            return product

        async def mock_empty_cart(token):
            return []

        with patch.object(dripzoid_client, "get_product_by_id", side_effect=mock_get_product):
            with patch.object(dripzoid_client, "get_cart", side_effect=mock_empty_cart):
                # Missing color when multiple colors exist -> rejected
                with self.assertRaises(Exception) as ctx_color:
                    run_coro(
                        prepare_confirmation_request(
                            tool_name="add_to_cart",
                            validated_args=validate_tool_args("add_to_cart", {"product_id": "hoodie-1", "selected_size": "M", "quantity": 1}),
                            customer=self.customer,
                            conversation_id="conv-c",
                        )
                    )
                self.assertEqual(ctx_color.exception.error_code, "missing_variant")

                # Out-of-stock size S -> rejected
                with self.assertRaises(Exception) as ctx_oos:
                    run_coro(
                        prepare_confirmation_request(
                            tool_name="add_to_cart",
                            validated_args=validate_tool_args("add_to_cart", {"product_id": "hoodie-1", "selected_size": "S", "selected_color": "Black", "quantity": 1}),
                            customer=self.customer,
                            conversation_id="conv-c",
                        )
                    )
                self.assertEqual(ctx_oos.exception.error_code, "out_of_stock")

                # Canonicalize lowercase inputs 'm' & 'black' -> 'M' & 'Black'
                cfm = run_coro(
                    prepare_confirmation_request(
                        tool_name="add_to_cart",
                        validated_args=validate_tool_args("add_to_cart", {"product_id": "hoodie-1", "selected_size": "m", "selected_color": "black", "quantity": 2}),
                        customer=self.customer,
                        conversation_id="conv-c",
                    )
                )
                self.assertEqual(cfm.arguments["selected_size"], "M")
                self.assertEqual(cfm.arguments["selected_color"], "Black")

        # Duplicate item in cart consumes stock: already 2x size M Black in cart, stock=3 -> adding 2 fails, adding 1 succeeds with disclosure
        async def mock_cart_with_two(token):
            return [
                {
                    "cart_id": "cart-existing-1",
                    "product_id": "hoodie-1",
                    "quantity": 2,
                    "selectedSize": "M",
                    "selectedColor": "Black",
                    "name": "Dripzoid Hoodie",
                    "price": 1999,
                    "stock": 3,
                }
            ]

        with patch.object(dripzoid_client, "get_product_by_id", side_effect=mock_get_product):
            with patch.object(dripzoid_client, "get_cart", side_effect=mock_cart_with_two):
                with self.assertRaises(Exception) as ctx_cumul:
                    run_coro(
                        prepare_confirmation_request(
                            tool_name="add_to_cart",
                            validated_args=validate_tool_args("add_to_cart", {"product_id": "hoodie-1", "selected_size": "M", "selected_color": "Black", "quantity": 2}),
                            customer=self.customer,
                            conversation_id="conv-c",
                        )
                    )
                self.assertEqual(ctx_cumul.exception.error_code, "insufficient_stock")
                self.assertIn("already have 2 in your cart", str(ctx_cumul.exception))

                cfm_merge = run_coro(
                    prepare_confirmation_request(
                        tool_name="add_to_cart",
                        validated_args=validate_tool_args("add_to_cart", {"product_id": "hoodie-1", "selected_size": "M", "selected_color": "Black", "quantity": 1}),
                        customer=self.customer,
                        conversation_id="conv-c",
                    )
                )
                self.assertIn("currently 2 in cart; new total quantity: 3", cfm_merge.action_summary)

    def test_update_and_remove_cart_item_validations_and_revalidation(self):
        cart_row = {
            "cart_id": "cart-99",
            "product_id": "prod-99",
            "quantity": 1,
            "selectedSize": "L",
            "selectedColor": "Navy",
            "name": "Navy Cargo",
            "price": 1599,
            "stock": 3,
        }

        async def mock_cart_present(token):
            return [cart_row]

        async def mock_cart_gone(token):
            return []

        async def mock_cart_price_changed(token):
            return [{**cart_row, "price": 1899}]

        with patch.object(dripzoid_client, "get_cart", side_effect=mock_cart_present):
            # Passing product_id instead of cart_id gives helpful error
            with self.assertRaises(Exception) as ctx_hint:
                run_coro(
                    prepare_confirmation_request(
                        tool_name="update_cart",
                        validated_args=validate_tool_args("update_cart", {"cart_id": "prod-99", "quantity": 2}),
                        customer=self.customer,
                        conversation_id="conv-u",
                    )
                )
            self.assertEqual(ctx_hint.exception.status_code, 404)
            self.assertIn("view_cart", str(ctx_hint.exception))

            # Update proposal succeeds for valid cart_id & stock
            cfm_upd = run_coro(
                prepare_confirmation_request(
                    tool_name="update_cart",
                    validated_args=validate_tool_args("update_cart", {"cart_id": "cart-99", "quantity": 3}),
                    customer=self.customer,
                    conversation_id="conv-u",
                )
            )
            cfm_rem = run_coro(
                prepare_confirmation_request(
                    tool_name="remove_from_cart",
                    validated_args=validate_tool_args("remove_from_cart", {"cart_id": "cart-99"}),
                    customer=self.customer,
                    conversation_id="conv-u",
                )
            )

        # Price change at confirm -> 409, PUT not called
        claimed_upd = confirmation_store.claim_for_execution(
            confirmation_id=cfm_upd.confirmation_id,
            user_id=self.customer.user_id,
            conversation_id="conv-u",
        )
        update_called = False

        async def mock_update_cart(token, *, cart_id, quantity):
            nonlocal update_called
            update_called = True
            return {"updated": True}

        with patch.object(dripzoid_client, "get_cart", side_effect=mock_cart_price_changed):
            with patch.object(dripzoid_client, "update_cart_item", side_effect=mock_update_cart):
                with self.assertRaises(Exception) as ctx_drift:
                    run_coro(execute_confirmed_action(confirmation=claimed_upd, customer=self.customer))
        self.assertEqual(ctx_drift.exception.status_code, 409)
        self.assertFalse(update_called)

        # Item already removed before remove_from_cart confirm -> 404, DELETE not called
        claimed_rem = confirmation_store.claim_for_execution(
            confirmation_id=cfm_rem.confirmation_id,
            user_id=self.customer.user_id,
            conversation_id="conv-u",
        )
        delete_called = False

        async def mock_delete_cart(token, *, cart_id):
            nonlocal delete_called
            delete_called = True
            return {"deleted": True}

        with patch.object(dripzoid_client, "get_cart", side_effect=mock_cart_gone):
            with patch.object(dripzoid_client, "remove_cart_item", side_effect=mock_delete_cart):
                with self.assertRaises(Exception) as ctx_gone:
                    run_coro(execute_confirmed_action(confirmation=claimed_rem, customer=self.customer))
        self.assertEqual(ctx_gone.exception.status_code, 404)
        self.assertFalse(delete_called)

    def test_wishlist_duplicate_guard_price_check_and_remove_existence_check(self):
        async def mock_prod(pid):
            return {"id": "prod-wl-1", "name": "Graphic Tee", "price": 899}

        async def mock_prod_price_changed(pid):
            return {"id": "prod-wl-1", "name": "Graphic Tee", "price": 999}

        async def mock_wl_empty(token):
            return []

        async def mock_wl_present(token):
            return [{"id": "wl-row-9", "product_id": "prod-wl-1", "name": "Graphic Tee", "price": 899}]

        # Already in wishlist -> 409 already_in_wishlist
        with patch.object(dripzoid_client, "get_product_by_id", side_effect=mock_prod):
            with patch.object(dripzoid_client, "get_wishlist", side_effect=mock_wl_present):
                with self.assertRaises(Exception) as ctx_dup:
                    run_coro(
                        prepare_confirmation_request(
                            tool_name="add_to_wishlist",
                            validated_args=validate_tool_args("add_to_wishlist", {"product_id": "prod-wl-1"}),
                            customer=self.customer,
                            conversation_id="conv-w",
                        )
                    )
                self.assertEqual(ctx_dup.exception.error_code, "already_in_wishlist")

        # Add proposal succeeds when wishlist empty; if price drifts before confirm -> 409
        with patch.object(dripzoid_client, "get_product_by_id", side_effect=mock_prod):
            with patch.object(dripzoid_client, "get_wishlist", side_effect=mock_wl_empty):
                cfm_add = run_coro(
                    prepare_confirmation_request(
                        tool_name="add_to_wishlist",
                        validated_args=validate_tool_args("add_to_wishlist", {"product_id": "prod-wl-1"}),
                        customer=self.customer,
                        conversation_id="conv-w",
                    )
                )
        claimed_add = confirmation_store.claim_for_execution(
            confirmation_id=cfm_add.confirmation_id,
            user_id=self.customer.user_id,
            conversation_id="conv-w",
        )
        with patch.object(dripzoid_client, "get_product_by_id", side_effect=mock_prod_price_changed):
            with self.assertRaises(Exception) as ctx_wl_price:
                run_coro(execute_confirmed_action(confirmation=claimed_add, customer=self.customer))
        self.assertEqual(ctx_wl_price.exception.error_code, "price_changed")

        # Remove wishlist: checks wishlist, resolves product name, rejects row ID confusion, rejects stale removal
        with patch.object(dripzoid_client, "get_wishlist", side_effect=mock_wl_present):
            with self.assertRaises(Exception) as ctx_row:
                run_coro(
                    prepare_confirmation_request(
                        tool_name="remove_from_wishlist",
                        validated_args=validate_tool_args("remove_from_wishlist", {"product_id": "wl-row-9"}),
                        customer=self.customer,
                        conversation_id="conv-w",
                    )
                )
            self.assertEqual(ctx_row.exception.status_code, 404)
            self.assertIn("prod-wl-1", str(ctx_row.exception))

            cfm_rem = run_coro(
                prepare_confirmation_request(
                    tool_name="remove_from_wishlist",
                    validated_args=validate_tool_args("remove_from_wishlist", {"product_id": "prod-wl-1"}),
                    customer=self.customer,
                    conversation_id="conv-w",
                )
            )
            self.assertIn("Graphic Tee", cfm_rem.action_summary)

        claimed_rem = confirmation_store.claim_for_execution(
            confirmation_id=cfm_rem.confirmation_id,
            user_id=self.customer.user_id,
            conversation_id="conv-w",
        )
        with patch.object(dripzoid_client, "get_wishlist", side_effect=mock_wl_empty):
            with self.assertRaises(Exception) as ctx_rem_gone:
                run_coro(execute_confirmed_action(confirmation=claimed_rem, customer=self.customer))
        self.assertEqual(ctx_rem_gone.exception.status_code, 404)

    def test_multi_turn_context_isolation_and_text_confirmation_cannot_bypass(self):
        captured_prompts: list[tuple[str, str]] = []
        turn = 0

        async def mock_get_msgs(token, *, conversation_id):
            return [{"role": "user", "content": "Show hoodies"}, {"role": "assistant", "content": "Found 1 hoodie."}] if turn > 0 else []

        async def mock_save(**kwargs):
            return {"success": True}

        async def mock_search(**kwargs):
            return [
                {
                    "id": "prod-ctx-1",
                    "name": "Streetwear Hoodie",
                    "price": 1799,
                    "colors": ["Black"],
                    "sizes": ["M", "L"],
                    "sizeStock": {"M": 4, "L": 3},
                    "stock": 7,
                }
            ]

        async def mock_groq(**kwargs):
            nonlocal turn
            turn += 1
            captured_prompts.append((kwargs["messages"][0]["content"], kwargs["messages"][-1]["content"]))
            if turn == 1:
                return {
                    "choices": [{
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [{
                                "id": "call_s",
                                "function": {"name": "search_products", "arguments": json.dumps({"query": "hoodie"})},
                            }],
                        }
                    }]
                }
            return {"choices": [{"message": {"role": "assistant", "content": "Here is the Streetwear Hoodie."}}]}

        with patch.object(dripzoid_client, "get_conversation_messages", side_effect=mock_get_msgs):
            with patch.object(dripzoid_client, "save_message", side_effect=mock_save):
                with patch.object(dripzoid_client, "search_products", side_effect=mock_search):
                    with patch.object(groq_client, "chat_completions", side_effect=mock_groq):
                        run_coro(run_agent_chat(prompt="Find hoodies", customer=self.customer, conversation_id="conv-ctx-1"))

        async def mock_groq_turn2(**kwargs):
            captured_prompts.append((kwargs["messages"][0]["content"], kwargs["messages"][-1]["content"]))
            return {"choices": [{"message": {"role": "assistant", "content": "Please use the confirmation prompt to confirm adding Streetwear Hoodie."}}]}

        other_customer = AuthenticatedCustomer(user_id="cust-other", email="other@dripzoid.com", raw_token="tok2", auth_method="jwt_bearer")

        with patch.object(dripzoid_client, "get_conversation_messages", side_effect=mock_get_msgs):
            with patch.object(dripzoid_client, "save_message", side_effect=mock_save):
                with patch.object(groq_client, "chat_completions", side_effect=mock_groq_turn2):
                    add_called = False

                    async def fail_if_called(*args, **kwargs):
                        nonlocal add_called
                        add_called = True
                        return {}

                    with patch.object(dripzoid_client, "add_to_cart", side_effect=fail_if_called):
                        res2 = run_coro(run_agent_chat(prompt="Yes confirm adding it", customer=self.customer, conversation_id="conv-ctx-1"))
                        self.assertFalse(add_called)
                        self.assertIsNone(res2.pending_confirmation)

                    # Different conversation & different customer must not see conv-ctx-1 products
                    run_coro(run_agent_chat(prompt="Add first one", customer=self.customer, conversation_id="conv-other"))
                    run_coro(run_agent_chat(prompt="Add first one", customer=other_customer, conversation_id="conv-ctx-1"))

        same_conv_system = captured_prompts[-3][0]
        other_conv_system = captured_prompts[-2][0]
        other_user_system = captured_prompts[-1][0]
        self.assertIn("prod-ctx-1", same_conv_system)
        self.assertNotIn("prod-ctx-1", other_conv_system)
        self.assertNotIn("prod-ctx-1", other_user_system)


class TestV2HITLASGIAndTelemetry(unittest.IsolatedAsyncioTestCase):
    JWT_SECRET = "hitl-asgi-jwt-secret"

    async def asyncSetUp(self):
        confirmation_store.clear()
        conversation_item_context.clear_all()
        rate_limiter.reset()
        self.client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")
        self.token_a = make_hs256_jwt(
            {"id": "user-a", "email": "a@dripzoid.com", "exp": time.time() + 600},
            self.JWT_SECRET,
        )
        self.token_b = make_hs256_jwt(
            {"id": "user-b", "email": "b@dripzoid.com", "exp": time.time() + 600},
            self.JWT_SECRET,
        )

    async def asyncTearDown(self):
        confirmation_store.clear()
        conversation_item_context.clear_all()
        rate_limiter.reset()
        await self.client.aclose()

    async def test_hitl_security_boundaries_concurrency_and_non_pii_metrics(self):
        handler = _ListHandler()
        metrics_logger = logging.getLogger("app.agent.metrics")
        metrics_logger.addHandler(handler)
        old_level = metrics_logger.level
        metrics_logger.setLevel(logging.INFO)

        try:
            with patch.object(settings, "JWT_SECRET", self.JWT_SECRET):
                # 1. Cross-user confirm (403) and cancel (403), cross-conversation (400), expired (410)
                cfm1 = confirmation_store.create(
                    user_id="user-a",
                    conversation_id="conv-a1",
                    tool_name="update_cart",
                    action_summary="Update Qty",
                    arguments={"cart_id": "cart-1", "quantity": 2},
                    expected_price=999.0,
                    available_stock=5,
                )

                r_cross_user = await self.client.post(
                    "/api/v2/agent/confirm",
                    headers={"Authorization": f"Bearer {self.token_b}", "X-Request-ID": "req-cross-user"},
                    json={"confirmation_id": cfm1.confirmation_id, "conversation_id": "conv-a1"},
                )
                self.assertEqual(r_cross_user.status_code, 403)

                r_cross_cancel = await self.client.post(
                    "/api/v2/agent/cancel",
                    headers={"Authorization": f"Bearer {self.token_b}"},
                    json={"confirmation_id": cfm1.confirmation_id, "conversation_id": "conv-a1"},
                )
                self.assertEqual(r_cross_cancel.status_code, 403)

                r_cross_conv = await self.client.post(
                    "/api/v2/agent/confirm",
                    headers={"Authorization": f"Bearer {self.token_a}"},
                    json={"confirmation_id": cfm1.confirmation_id, "conversation_id": "conv-wrong"},
                )
                self.assertEqual(r_cross_conv.status_code, 400)

                # Cancel then confirm -> 409
                r_cancel = await self.client.post(
                    "/api/v2/agent/cancel",
                    headers={"Authorization": f"Bearer {self.token_a}", "X-Request-ID": "req-cancel-1"},
                    json={"confirmation_id": cfm1.confirmation_id, "conversation_id": "conv-a1"},
                )
                self.assertEqual(r_cancel.status_code, 200)
                self.assertEqual(r_cancel.json()["status"], "cancelled")

                r_confirm_after_cancel = await self.client.post(
                    "/api/v2/agent/confirm",
                    headers={"Authorization": f"Bearer {self.token_a}"},
                    json={"confirmation_id": cfm1.confirmation_id, "conversation_id": "conv-a1"},
                )
                self.assertEqual(r_confirm_after_cancel.status_code, 409)

                # Expired confirmation -> 410
                cfm_exp = confirmation_store.create(
                    user_id="user-a",
                    conversation_id="conv-a1",
                    tool_name="remove_from_wishlist",
                    action_summary="Remove Tee",
                    arguments={"product_id": "prod-1"},
                    ttl_seconds=0,
                )
                r_exp = await self.client.post(
                    "/api/v2/agent/confirm",
                    headers={"Authorization": f"Bearer {self.token_a}", "X-Request-ID": "req-exp-1"},
                    json={"confirmation_id": cfm_exp.confirmation_id, "conversation_id": "conv-a1"},
                )
                self.assertEqual(r_exp.status_code, 410)

                # Blank conversation_id -> 422
                r_blank = await self.client.post(
                    "/api/v2/agent/confirm",
                    headers={"Authorization": f"Bearer {self.token_a}"},
                    json={"confirmation_id": cfm1.confirmation_id, "conversation_id": "   "},
                )
                self.assertEqual(r_blank.status_code, 422)

                # Concurrent confirm -> exactly 1 succeeds (200), 1 rejected (409), mutation runs once
                cfm_conc = confirmation_store.create(
                    user_id="user-a",
                    conversation_id="conv-a1",
                    tool_name="update_cart",
                    action_summary="Update Qty",
                    arguments={"cart_id": "cart-1", "quantity": 2},
                    expected_price=999.0,
                    available_stock=5,
                )
                update_calls = 0

                async def slow_cart(token):
                    await asyncio.sleep(0.05)
                    return [{"cart_id": "cart-1", "product_id": "p1", "quantity": 1, "name": "Tee", "price": 999, "stock": 5}]

                async def mock_upd(token, *, cart_id, quantity):
                    nonlocal update_calls
                    update_calls += 1
                    return {"updated": True}

                with patch.object(dripzoid_client, "get_cart", side_effect=slow_cart):
                    with patch.object(dripzoid_client, "update_cart_item", side_effect=mock_upd):
                        res_a, res_b = await asyncio.gather(
                            self.client.post(
                                "/api/v2/agent/confirm",
                                headers={"Authorization": f"Bearer {self.token_a}", "X-Request-ID": "req-conc-1"},
                                json={"confirmation_id": cfm_conc.confirmation_id, "conversation_id": "conv-a1"},
                            ),
                            self.client.post(
                                "/api/v2/agent/confirm",
                                headers={"Authorization": f"Bearer {self.token_a}", "X-Request-ID": "req-conc-2"},
                                json={"confirmation_id": cfm_conc.confirmation_id, "conversation_id": "conv-a1"},
                            ),
                        )

                codes = sorted([res_a.status_code, res_b.status_code])
                self.assertEqual(codes, [200, 409])
                self.assertEqual(update_calls, 1)

                # Confirm then cancel -> 409
                r_cancel_after_exec = await self.client.post(
                    "/api/v2/agent/cancel",
                    headers={"Authorization": f"Bearer {self.token_a}"},
                    json={"confirmation_id": cfm_conc.confirmation_id, "conversation_id": "conv-a1"},
                )
                self.assertEqual(r_cancel_after_exec.status_code, 409)

            # Verify structured non-PII confirmation telemetry logs
            conf_events = [
                json.loads(msg.split("V2 confirmation metrics: ", 1)[1])
                for msg in handler.messages
                if msg.startswith("V2 confirmation metrics: ")
            ]
            self.assertGreaterEqual(len(conf_events), 7)
            outcomes = {(e["action"], e["outcome"], e.get("reason_code")) for e in conf_events}
            self.assertIn(("confirm", "rejected", "forbidden"), outcomes)
            self.assertIn(("cancel", "cancelled", None), outcomes)
            self.assertIn(("confirm", "expired", "expired"), outcomes)
            self.assertIn(("confirm", "executed", None), outcomes)

            joined_logs = "\n".join(handler.messages)
            self.assertNotIn(self.token_a, joined_logs)
            self.assertNotIn(self.token_b, joined_logs)
            self.assertNotIn("a@dripzoid.com", joined_logs)
        finally:
            metrics_logger.removeHandler(handler)
            metrics_logger.setLevel(old_level)


if __name__ == "__main__":
    unittest.main()
