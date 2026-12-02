import base64
import hashlib
import hmac
import json
import time
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi import HTTPException
from pydantic import ValidationError
from starlette.requests import Request

from app.agent.confirmations import ConfirmationError, ConfirmationStore
from app.agent.memory import CustomerMemoryStore
from app.api.v1.routes.chat import chat
from app.api.v1.routes.health import health_check
from app.core.auth import AuthenticatedCustomer, verify_customer_request, verify_hs256_jwt
from app.core.config import Settings, settings
from app.core.embedding_cache import cache
from app.core.logging import redact_sensitive
from app.core.rate_limit import InMemoryRateLimiter
from app.schemas.agent import AgentChatRequest
from app.schemas.chat import ChatRequest
from app.services.greeting_service import is_greeting


def run_coro(coro):
    """Execute zero-socket mocked coroutines without Windows ProactorEventLoop socketpair."""
    try:
        coro.send(None)
    except StopIteration as stop:
        return stop.value
    raise AssertionError("Coroutine suspended unexpectedly on real I/O")


def make_hs256_jwt(payload: dict, secret: str, header: dict | None = None) -> str:
    hdr = header or {"alg": "HS256", "typ": "JWT"}
    h_b64 = base64.urlsafe_b64encode(json.dumps(hdr).encode()).rstrip(b"=").decode()
    p_b64 = base64.urlsafe_b64encode(json.dumps(payload).encode()).rstrip(b"=").decode()
    signing = f"{h_b64}.{p_b64}".encode("ascii")
    sig = base64.urlsafe_b64encode(hmac.new(secret.encode(), signing, hashlib.sha256).digest()).rstrip(b"=").decode()
    return f"{h_b64}.{p_b64}.{sig}"


def make_request(headers: dict[str, str] | None = None, cookies: dict[str, str] | None = None) -> Request:
    raw_headers = [(k.lower().encode(), v.encode()) for k, v in (headers or {}).items()]
    if cookies:
        cookie_str = "; ".join(f"{k}={v}" for k, v in cookies.items())
        raw_headers.append((b"cookie", cookie_str.encode()))
    scope = {
        "type": "http",
        "method": "POST",
        "path": "/api/v2/agent/chat",
        "headers": raw_headers,
        "client": ("127.0.0.1", 12345),
    }
    return Request(scope)


class TestV2SecurityAndP0Fixes(unittest.TestCase):

    def test_jwt_verification_valid_and_spoof_rejections(self):
        secret = "test-jwt-secret-123"
        valid_token = make_hs256_jwt({"id": "user-1", "email": "a@b.com", "exp": time.time() + 300}, secret)
        decoded = verify_hs256_jwt(valid_token, secret)
        self.assertEqual(decoded["id"], "user-1")

        # Expired token
        expired = make_hs256_jwt({"id": "user-1", "exp": time.time() - 10}, secret)
        with self.assertRaises(ValueError):
            verify_hs256_jwt(expired, secret)

        # Wrong secret
        with self.assertRaises(ValueError):
            verify_hs256_jwt(valid_token, "wrong-secret")

        # Algorithm confusion (alg=none)
        alg_none = make_hs256_jwt({"id": "user-1"}, secret, header={"alg": "none", "typ": "JWT"})
        with self.assertRaises(ValueError):
            verify_hs256_jwt(alg_none, secret)

    def test_request_identity_extraction_bearer_and_cookie(self):
        secret = "shared-dripzoid-secret"
        token = make_hs256_jwt({"id": "cust-99", "email": "c@dripzoid.com", "exp": time.time() + 600}, secret)

        with patch.object(settings, "JWT_SECRET", secret):
            req_bearer = make_request(headers={"Authorization": f"Bearer {token}"})
            customer = verify_customer_request(req_bearer, required=True)
            self.assertEqual(customer.user_id, "cust-99")
            self.assertEqual(customer.auth_method, "jwt_bearer")

            req_cookie = make_request(cookies={"token": token})
            customer_cookie = verify_customer_request(req_cookie, required=True)
            self.assertEqual(customer_cookie.user_id, "cust-99")
            self.assertEqual(customer_cookie.auth_method, "jwt_cookie")

            # Missing token when required -> 401
            with self.assertRaises(HTTPException) as ctx:
                verify_customer_request(make_request(), required=True)
            self.assertEqual(ctx.exception.status_code, 401)

    def test_v1_route_rejects_user_id_spoofing_when_authenticated(self):
        customer = AuthenticatedCustomer(user_id="real-user", raw_token="tok")
        req = ChatRequest(userId="victim-user", conversationId="conv-1", prompt="Recommend a hoodie")
        with self.assertRaises(HTTPException) as ctx:
            run_coro(chat(req, customer=customer))
        self.assertEqual(ctx.exception.status_code, 403)

    def test_v1_route_does_not_persist_fallback_error_as_assistant_message(self):
        saved_calls = []

        async def mock_save(**kwargs):
            saved_calls.append(kwargs)

        async def mock_gen(_prompt):
            return {
                "response": "Sorry, AskDrip AI is currently unavailable. Please try again.",
                "products": [],
                "is_fallback": True,
            }

        req = ChatRequest(userId="u1", conversationId="c1", prompt="black hoodie")
        with patch.object(settings, "ENVIRONMENT", "development"), patch.object(settings, "JWT_SECRET", None):
            with patch("app.api.v1.routes.chat.save_message", side_effect=mock_save):
                with patch("app.api.v1.routes.chat.generate_chat_response", side_effect=mock_gen):
                    resp = run_coro(chat(req, customer=None))

        self.assertTrue(resp["success"])
        self.assertEqual(len(saved_calls), 1)
        self.assertEqual(saved_calls[0]["role"], "user")

    def test_greeting_substring_regression_fixed(self):
        self.assertFalse(is_greeting("white shirt"))
        self.assertFalse(is_greeting("black chinos"))
        self.assertFalse(is_greeting("high waist jeans"))
        self.assertFalse(is_greeting("your style"))
        self.assertTrue(is_greeting("hi"))
        self.assertTrue(is_greeting("Hello AskDrip!"))
        self.assertTrue(is_greeting("hey there"))

    def test_health_check_accurate_kb_status(self):
        orig_kb = cache.kb_vectors
        orig_products = cache.products
        try:
            cache.kb_vectors = {"/chat": [], "/outfit": [], "/color": [], "/recommendation": []}
            cache.products = {}
            resp = health_check()
            self.assertFalse(resp["data"]["knowledge_bases"]["loaded"])
            self.assertEqual(resp["data"]["knowledge_bases"]["count"], 0)
            self.assertFalse(resp["data"]["product_vectors"]["loaded"])

            cache.kb_vectors = {"/chat": {"texts": ["a", "b"]}, "/outfit": {"texts": ["c"]}}
            cache.products = {"p1": {"name": "Tee"}}
            resp2 = health_check()
            self.assertTrue(resp2["data"]["knowledge_bases"]["loaded"])
            self.assertEqual(resp2["data"]["knowledge_bases"]["count"], 3)
            self.assertTrue(resp2["data"]["product_vectors"]["loaded"])
        finally:
            cache.kb_vectors = orig_kb
            cache.products = orig_products

    def test_rate_limiter_enforces_limit(self):
        limiter = InMemoryRateLimiter(max_requests=2, window_seconds=60)
        self.assertEqual(limiter.check("ip:1.2.3.4")[0], True)
        self.assertEqual(limiter.check("ip:1.2.3.4")[0], True)
        allowed, retry_after = limiter.check("ip:1.2.3.4")
        self.assertFalse(allowed)
        self.assertGreaterEqual(retry_after, 1)

    def test_cors_strips_wildcard_in_production(self):
        s = Settings(
            ENVIRONMENT="production",
            SECRET_KEY="super-secure-production-random-key-12345",
            ALLOWED_ORIGINS=["*"],
        )
        origins = s.effective_allowed_origins()
        self.assertNotIn("*", origins)
        self.assertIn("https://dripzoid.yuvatejasainadh.me", origins)

    def test_log_redaction_masks_tokens_and_keys(self):
        raw = "Failed header Authorization: Bearer eyJhbGciOiJIUzI1NiJ9.abc.def key=gsk_1234567890abcdef"
        masked = redact_sensitive(raw)
        self.assertNotIn("eyJhbGciOiJIUzI1NiJ9", masked)
        self.assertNotIn("gsk_1234567890abcdef", masked)

    def test_input_validation_rejects_blank_and_oversized_prompts(self):
        with self.assertRaises(ValidationError):
            AgentChatRequest(prompt="   ")
        with self.assertRaises(ValidationError):
            AgentChatRequest(prompt="x" * (settings.MAX_PROMPT_LENGTH + 1))

    def test_customer_memory_isolation_and_sensitive_rejection(self):
        mem = CustomerMemoryStore()
        mem.update_from_message("user-a", "I prefer oversized black hoodies, size L, under 1500")
        mem.update_from_message("user-a", "My card 4111222233334444 cvv 123 upi pin 9999")
        mem.update_from_message("user-b", "I prefer white shirts, size M")

        ctx_a = mem.format_prompt_context("user-a")
        ctx_b = mem.format_prompt_context("user-b")
        self.assertIn("black", ctx_a)
        self.assertIn("L", ctx_a)
        self.assertIn("1500", ctx_a)
        self.assertNotIn("4111", ctx_a)
        self.assertNotIn("black", ctx_b)
        self.assertIn("M", ctx_b)

        mem.update_from_message("user-a", "forget my color preference")
        self.assertNotIn("black", mem.format_prompt_context("user-a"))

    def test_confirmation_lifecycle_expiry_replay_and_ownership(self):
        store = ConfirmationStore()

        # Expired confirmation
        expired = store.create(
            user_id="u1",
            conversation_id="c1",
            tool_name="add_to_cart",
            action_summary="Add hoodie",
            arguments={"product_id": "p1", "quantity": 1},
            ttl_seconds=-1,
        )
        with self.assertRaises(ConfirmationError) as ctx_exp:
            store.claim_for_execution(confirmation_id=expired.confirmation_id, user_id="u1", conversation_id="c1")
        self.assertEqual(ctx_exp.exception.status_code, 410)

        # Valid -> Claim -> Execute -> Replay blocked
        valid = store.create(
            user_id="u1",
            conversation_id="c1",
            tool_name="add_to_cart",
            action_summary="Add hoodie",
            arguments={"product_id": "p1", "quantity": 1},
            ttl_seconds=300,
        )
        # Wrong customer -> 403
        with self.assertRaises(ConfirmationError) as ctx_user:
            store.claim_for_execution(confirmation_id=valid.confirmation_id, user_id="u2", conversation_id="c1")
        self.assertEqual(ctx_user.exception.status_code, 403)

        # Wrong conversation -> 400
        with self.assertRaises(ConfirmationError) as ctx_conv:
            store.claim_for_execution(confirmation_id=valid.confirmation_id, user_id="u1", conversation_id="c2")
        self.assertEqual(ctx_conv.exception.status_code, 400)

        claimed = store.claim_for_execution(confirmation_id=valid.confirmation_id, user_id="u1", conversation_id="c1")
        store.mark_executed(claimed.confirmation_id)

        # Replay -> 409
        with self.assertRaises(ConfirmationError) as ctx_rep:
            store.claim_for_execution(confirmation_id=valid.confirmation_id, user_id="u1", conversation_id="c1")
        self.assertEqual(ctx_rep.exception.status_code, 409)


if __name__ == "__main__":
    unittest.main()
