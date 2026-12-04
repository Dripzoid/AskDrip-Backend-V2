import json
import time
import unittest
from unittest.mock import patch

import httpx

from app.agent.confirmations import confirmation_store
from app.core.config import settings
from app.core.rate_limit import rate_limiter
from app.integrations.dripzoid_client import DripzoidNotFoundError, dripzoid_client
from app.integrations.groq_client import groq_client
from app.main import app
from tests.test_v2_security_and_auth import make_hs256_jwt


class TestV2AgentASGI(unittest.IsolatedAsyncioTestCase):
    JWT_SECRET = "asgi-test-jwt-secret"

    async def asyncSetUp(self):
        confirmation_store.clear()
        rate_limiter.reset()
        self.transport = httpx.ASGITransport(app=app)
        self.client = httpx.AsyncClient(transport=self.transport, base_url="http://test")
        self.token = make_hs256_jwt(
            {"id": "asgi-user-1", "email": "asgi@dripzoid.com", "isAdmin": False, "sessionId": "s1", "exp": time.time() + 600},
            self.JWT_SECRET,
        )

    async def asyncTearDown(self):
        rate_limiter.reset()
        confirmation_store.clear()
        await self.client.aclose()

    async def test_v2_status_and_cors_and_request_id(self):
        resp = await self.client.get(
            "/api/v2/agent/status",
            headers={"Origin": "https://dripzoid.yuvatejasainadh.me"},
        )
        self.assertEqual(resp.status_code, 200)
        self.assertIn("x-request-id", resp.headers)
        self.assertEqual(resp.headers.get("access-control-allow-origin"), "https://dripzoid.yuvatejasainadh.me")
        body = resp.json()
        self.assertTrue(body["success"])
        self.assertIn("search_products", body["registered_tools"])

        # Disallowed origin must NOT receive Access-Control-Allow-Origin
        bad_cors = await self.client.get(
            "/api/v2/agent/status",
            headers={"Origin": "https://evil-attacker.example"},
        )
        self.assertEqual(bad_cors.status_code, 200)
        self.assertIsNone(bad_cors.headers.get("access-control-allow-origin"))

    async def test_v2_protected_routes_require_jwt_401(self):
        with patch.object(settings, "JWT_SECRET", self.JWT_SECRET):
            r_conv = await self.client.get("/api/v2/agent/conversations")
            self.assertEqual(r_conv.status_code, 401)

            r_conv_id = await self.client.get("/api/v2/agent/conversations/conv-1")
            self.assertEqual(r_conv_id.status_code, 401)

            r_confirm = await self.client.post(
                "/api/v2/agent/confirm",
                json={"confirmation_id": "cfm_12345678", "conversation_id": "conv-1"},
            )
            self.assertEqual(r_confirm.status_code, 401)

            r_cancel = await self.client.post(
                "/api/v2/agent/cancel",
                json={"confirmation_id": "cfm_12345678", "conversation_id": "conv-1"},
            )
            self.assertEqual(r_cancel.status_code, 401)

            # Malformed token on /chat must return 401 (never silently fall back to guest)
            r_bad_chat = await self.client.post(
                "/api/v2/agent/chat",
                headers={"Authorization": "Bearer invalid.jwt.sig"},
                json={"prompt": "Show shirts"},
            )
            self.assertEqual(r_bad_chat.status_code, 401)

    async def test_v2_validation_422_and_rate_limit_429(self):
        r_blank = await self.client.post("/api/v2/agent/chat", json={"prompt": "   "})
        self.assertEqual(r_blank.status_code, 422)

        rate_limiter.reset()
        with patch.object(rate_limiter, "max_requests", 1):
            r1 = await self.client.post("/api/v2/agent/chat", json={"prompt": "hello"})
            self.assertEqual(r1.status_code, 200)
            r2 = await self.client.post("/api/v2/agent/chat", json={"prompt": "hello"})
            self.assertEqual(r2.status_code, 429)
            self.assertIn("retry-after", r2.headers)

    async def test_v2_full_authenticated_chat_confirm_and_replay_409_via_asgi(self):
        async def mock_create_conv(token, *, title):
            return {"id": "conv-asgi-1", "title": title}

        async def mock_save_msg(**kwargs):
            return {"success": True}

        async def mock_get_prod(pid):
            return {
                "id": "shirt-1",
                "name": "Dripzoid Black Shirt",
                "price": 1299,
                "colors": ["Black"],
                "sizes": ["M"],
                "sizeStock": {"M": 5},
                "stock": 5,
            }

        async def mock_add_cart(token, **kwargs):
            return {"id": "cart-asgi-1", "created": True}

        async def mock_get_cart(token):
            return []

        groq_turns = iter([
            {
                "choices": [{
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [{
                            "id": "call_add",
                            "function": {
                                "name": "add_to_cart",
                                "arguments": json.dumps({
                                    "product_id": "shirt-1",
                                    "quantity": 1,
                                    "selected_size": "M",
                                    "selected_color": "Black",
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
                        "content": "Please confirm adding Dripzoid Black Shirt (Size M) at ₹1299.00.",
                    }
                }]
            },
        ])

        with patch.object(settings, "JWT_SECRET", self.JWT_SECRET):
            with patch.object(dripzoid_client, "create_conversation", side_effect=mock_create_conv):
                with patch.object(dripzoid_client, "save_message", side_effect=mock_save_msg):
                    with patch.object(dripzoid_client, "get_product_by_id", side_effect=mock_get_prod):
                        with patch.object(dripzoid_client, "get_cart", side_effect=mock_get_cart):
                            with patch.object(groq_client, "chat_completions", side_effect=lambda **kw: next(groq_turns)):
                                chat_resp = await self.client.post(
                                    "/api/v2/agent/chat",
                                    headers={"Authorization": f"Bearer {self.token}"},
                                    json={"prompt": "Add shirt-1 size M black to my cart"},
                                )
            self.assertEqual(chat_resp.status_code, 200)
            chat_body = chat_resp.json()
            self.assertTrue(chat_body["success"])
            self.assertEqual(chat_body["conversation_id"], "conv-asgi-1")
            self.assertIsNotNone(chat_body["pending_confirmation"])
            cfm_id = chat_body["pending_confirmation"]["confirmation_id"]

            # Confirm execution via HTTP POST /api/v2/agent/confirm
            with patch.object(dripzoid_client, "get_product_by_id", side_effect=mock_get_prod):
                with patch.object(dripzoid_client, "get_cart", side_effect=mock_get_cart):
                    with patch.object(dripzoid_client, "add_to_cart", side_effect=mock_add_cart):
                        confirm_resp = await self.client.post(
                            "/api/v2/agent/confirm",
                            headers={"Authorization": f"Bearer {self.token}"},
                            json={"confirmation_id": cfm_id, "conversation_id": "conv-asgi-1"},
                        )
            self.assertEqual(confirm_resp.status_code, 200)
            self.assertEqual(confirm_resp.json()["status"], "executed")

            # Replay via HTTP -> 409 Conflict
            replay_resp = await self.client.post(
                "/api/v2/agent/confirm",
                headers={"Authorization": f"Bearer {self.token}"},
                json={"confirmation_id": cfm_id, "conversation_id": "conv-asgi-1"},
            )
            self.assertEqual(replay_resp.status_code, 409)

            # Conversation ownership 404 propagated cleanly
            async def mock_not_found(token, *, conversation_id):
                raise DripzoidNotFoundError("Conversation not found")

            with patch.object(dripzoid_client, "get_conversation_messages", side_effect=mock_not_found):
                conv_resp = await self.client.get(
                    "/api/v2/agent/conversations/other-conv",
                    headers={"Authorization": f"Bearer {self.token}"},
                )
            self.assertEqual(conv_resp.status_code, 404)


if __name__ == "__main__":
    unittest.main()
