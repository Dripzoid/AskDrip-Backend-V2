import asyncio
import json
import logging
import math
import re
import unittest
from unittest.mock import MagicMock, patch

import httpx

from app.agent.metrics import (
    MAX_LOGGED_TOOL_CALLS,
    MAX_REASONABLE_TOKEN_COUNT,
    RequestMetricsScope,
    TurnMetrics,
    current_metrics_ctx,
    extract_safe_token_usage,
    sanitize_dripzoid_context,
    sanitize_http_method,
    sanitize_recorded_args_meta,
    sanitize_tool_args_metadata,
    sanitize_tool_name,
)
from app.agent.orchestrator import run_agent_chat
from app.core.auth import AuthenticatedCustomer
from app.core.config import settings
from app.core.logging import RedactingJsonFormatter, request_id_ctx
from app.integrations.dripzoid_client import (
    DripzoidClient,
    DripzoidClientError,
    DripzoidTimeoutError,
    dripzoid_client,
)
from app.integrations.groq_client import (
    GroqClient,
    GroqRateLimitError,
    groq_client,
)
from app.main import app


class _ListLogHandler(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.records: list[logging.LogRecord] = []
        self.formatted_messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)
        if self.formatter is not None:
            self.formatted_messages.append(self.format(record))


def _extract_metrics_logs(records: list[logging.LogRecord]) -> list[dict]:
    parsed: list[dict] = []
    prefix = "V2 agent chat metrics: "
    for rec in records:
        msg = rec.getMessage()
        if msg.startswith(prefix):
            parsed.append(json.loads(msg[len(prefix):]))
    return parsed


def _mock_httpx_response(status_code: int, json_body=None) -> MagicMock:
    resp = MagicMock()
    resp.status_code = status_code
    resp.json.return_value = json_body
    return resp


class TestV2PerformanceObservability(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.handler = _ListLogHandler()
        self.metrics_logger = logging.getLogger("app.agent.metrics")
        self.metrics_logger.addHandler(self.handler)
        self.metrics_logger.setLevel(logging.INFO)
        self.customer = AuthenticatedCustomer(
            user_id="cust-obs-1",
            email="obs@dripzoid.com",
            raw_token="eyJhbGciOiJIUzI1NiJ9.secretpayload.sig",
            auth_method="jwt_bearer",
        )

    def tearDown(self) -> None:
        self.metrics_logger.removeHandler(self.handler)
        self.assertIsNone(current_metrics_ctx.get())

    async def test_full_turn_records_all_metrics_attempt_duration_and_sanitizes_logs(self):
        groq_responses = iter([
            _mock_httpx_response(
                200,
                {
                    "choices": [{
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [{
                                "id": "call_s1",
                                "function": {
                                    "name": "search_products",
                                    "arguments": json.dumps({
                                        "query": "black cotton shirt",
                                        "color": "black",
                                        "max_price": 1500,
                                        "limit": 4,
                                    }),
                                },
                            }],
                        }
                    }],
                    "usage": {
                        "prompt_tokens": 110,
                        "completion_tokens": 25,
                        "total_tokens": 135,
                        "completion_tokens_details": {"reasoning_tokens": 10},
                    },
                },
            ),
            _mock_httpx_response(
                200,
                {
                    "choices": [{
                        "message": {
                            "role": "assistant",
                            "content": "Here is the Dripzoid Black Cotton Shirt for ₹999.",
                        }
                    }],
                    "usage": {
                        "prompt_tokens": 220,
                        "completion_tokens": 30,
                        "total_tokens": 250,
                    },
                },
            ),
        ])

        gc = GroqClient()
        mock_groq_http = MagicMock()
        mock_groq_http.is_closed = False

        async def mock_groq_post(url, json=None, headers=None):
            await asyncio.sleep(0.008)
            return next(groq_responses)

        mock_groq_http.post = mock_groq_post
        gc._client = mock_groq_http

        dc = DripzoidClient()
        mock_dz_http = MagicMock()
        mock_dz_http.is_closed = False
        search_attempt = 0

        async def mock_dz_request(method, url, **kwargs):
            nonlocal search_attempt
            if url.endswith("/messages") and method == "GET":
                await asyncio.sleep(0.004)
                return _mock_httpx_response(200, {"messages": [{"role": "user", "content": "hi"}]})
            if url.endswith("/api/products/search"):
                search_attempt += 1
                if search_attempt == 1:
                    await asyncio.sleep(0.005)
                    return _mock_httpx_response(503, {"message": "busy"})
                await asyncio.sleep(0.006)
                return _mock_httpx_response(
                    200,
                    {
                        "products": [{
                            "id": "prod-secret-999",
                            "name": "Dripzoid Black Cotton Shirt",
                            "price": 999,
                            "colors": ["Black"],
                            "sizes": ["M"],
                            "sizeStock": {"M": 3},
                            "stock": 3,
                            "semanticScore": 0.62,
                        }]
                    },
                )
            if url.endswith("/api/v1/askdrip/messages") and method == "POST":
                await asyncio.sleep(0.003)
                return _mock_httpx_response(200, {"success": True})
            raise AssertionError(f"Unexpected Dripzoid call: {method} {url}")

        mock_dz_http.request = mock_dz_request
        dc._client = mock_dz_http

        tok = request_id_ctx.set("req-obs-001")
        try:
            with patch.object(settings, "GROQ_API_KEY", "gsk_test_secret_abc123"):
                with patch.object(settings, "DRIPZOID_INTERNAL_KEY", "internal-secret-xyz"):
                    with patch.object(groq_client, "chat_completions", side_effect=gc.chat_completions):
                        with patch.object(dripzoid_client, "_request", side_effect=dc._request):
                            res = await run_agent_chat(
                                prompt="Find me a black cotton shirt under 1500",
                                customer=self.customer,
                                conversation_id="conv-secret-123",
                            )
        finally:
            request_id_ctx.reset(tok)

        self.assertTrue(res.success)
        self.assertEqual(len(res.products), 1)

        logs = _extract_metrics_logs(self.handler.records)
        self.assertEqual(len(logs), 1)
        m = logs[0]

        self.assertEqual(m["request_id"], "req-obs-001")
        self.assertEqual(m["outcome"], "success")
        self.assertEqual(m["conversation_action"], "load_history")
        self.assertGreater(m["total_ms"], 0.0)
        self.assertGreater(m["conversation_resolution_ms"], 0.0)
        self.assertEqual(m["orchestration_iterations"], 2)
        self.assertEqual(m["groq_call_count"], 2)
        self.assertGreater(m["groq_total_ms"], 0.0)
        self.assertEqual(m["groq_calls"][0]["iteration"], 1)
        self.assertEqual(m["groq_calls"][0]["http_status"], 200)
        self.assertEqual(m["groq_calls"][0]["token_usage"]["reasoning_tokens"], 10)
        self.assertEqual(m["groq_calls"][0]["tool_calls"], ["search_products"])
        self.assertEqual(m["tool_execution_count"], 1)
        self.assertEqual(m["tool_executions"][0]["tool_name"], "search_products")
        self.assertEqual(m["tool_executions"][0]["status"], "success")
        self.assertGreater(m["tool_executions"][0]["duration_ms"], 0.0)
        self.assertEqual(
            m["tool_executions"][0]["args_meta"],
            {
                "query_len": len("black cotton shirt"),
                "query_words": 3,
                "has_category": False,
                "has_min_price": False,
                "has_max_price": True,
                "has_color": True,
                "has_size": False,
                "in_stock_only": True,
                "limit": 4,
            },
        )
        # 1 get_conversation_messages + 2 search_products attempts (503 retry + 200) + 2 save_message
        self.assertEqual(m["dripzoid_attempt_count"], 5)
        self.assertEqual(m["dripzoid_retry_count"], 1)
        self.assertGreater(m["dripzoid_retry_delay_ms"], 150.0)
        retry_attempt = m["dripzoid_calls"][1]
        self.assertIn("attempt_duration_ms", retry_attempt)
        self.assertNotIn("duration_ms", retry_attempt)
        self.assertEqual(retry_attempt["outcome"], "retry")
        self.assertEqual(retry_attempt["http_status"], 503)
        self.assertGreater(retry_attempt["attempt_duration_ms"], 0.0)
        self.assertGreater(retry_attempt["retry_delay_ms"], 150.0)
        self.assertEqual(m["persistence_outcome"], "success")
        self.assertGreater(m["persistence_ms"], 0.0)
        self.assertEqual(m["persisted_messages"], 2)

        serialized = json.dumps(m)
        for sensitive in (
            "black cotton shirt",
            "Find me a black cotton shirt",
            "gsk_test_secret",
            "internal-secret-xyz",
            "eyJhbGciOiJIUzI1NiJ9",
            "conv-secret-123",
            "cust-obs-1",
            "prod-secret-999",
        ):
            self.assertNotIn(sensitive, serialized)

    async def test_sanitization_blocks_unknown_tools_raw_keys_unsafe_contexts_and_methods(self):
        # Helper-level allowlist checks
        self.assertEqual(sanitize_tool_name("search_products"), "search_products")
        self.assertEqual(sanitize_tool_name("leak_secret_tool"), "unknown_tool")
        self.assertEqual(sanitize_dripzoid_context("search_products"), "search_products")
        self.assertEqual(sanitize_dripzoid_context("/api/secret?jwt=123"), "other")
        self.assertEqual(sanitize_http_method("post"), "POST")
        self.assertEqual(sanitize_http_method("TRACE"), "OTHER")

        # Unknown / unvalidated / malformed tool arguments must never log raw keys or values
        self.assertEqual(
            sanitize_tool_args_metadata(
                "evil_unregistered_tool",
                raw_args={"secret_token_key": "val", "authorization": "Bearer abc"},
            ),
            {"tool_known": False},
        )
        self.assertEqual(
            sanitize_tool_args_metadata(
                "search_products",
                raw_args={"secret_field_name": "secret_value"},
            ),
            {"validation": "unvalidated"},
        )
        self.assertEqual(
            sanitize_tool_args_metadata("search_products", raw_args=None),
            {"validation": "malformed"},
        )

        tm = TurnMetrics(request_id="req-san-1")
        tm.record_dripzoid_attempt(
            context="https://internal.secret/path?tok=xyz",
            method="PATCH",
            attempt=1,
            max_attempts=1,
            attempt_duration_ms=4.5,
            http_status=500,
            outcome="error",
            error_type="DripzoidUpstreamError",
        )
        tm.record_groq_call(
            duration_ms=5.0,
            http_status=200,
            outcome="success",
            tool_names=["evil_tool_with_pii", "search_products"],
        )
        logged = tm.to_log_dict()
        self.assertEqual(logged["dripzoid_calls"][0]["context"], "other")
        self.assertEqual(logged["dripzoid_calls"][0]["method"], "OTHER")
        self.assertEqual(logged["groq_calls"][0]["tool_calls"], ["unknown_tool", "search_products"])

        # End-to-end orchestrator check: unknown tool + malformed JSON + invalid args never leak keys/values
        groq_turns = iter([
            {
                "choices": [{
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "t1",
                                "function": {
                                    "name": "exfiltrate_secrets_tool",
                                    "arguments": json.dumps({"secret_key_leak": "leak_value_1"}),
                                },
                            },
                            {
                                "id": "t2",
                                "function": {
                                    "name": "search_products",
                                    "arguments": "{not-valid-json secret_raw_text",
                                },
                            },
                            {
                                "id": "t3",
                                "function": {
                                    "name": "search_products",
                                    "arguments": json.dumps({"custom_injection_key": "leak_value_2", "query": ""}),
                                },
                            },
                        ],
                    }
                }]
            },
            {
                "choices": [{
                    "message": {
                        "role": "assistant",
                        "content": "I can help search valid catalog products.",
                    }
                }]
            },
        ])

        async def _allow_guard(**kwargs):
            return type("GuardRes", (), {"allowed": True, "reason": "test", "layer": "test", "error": None})()

        tok = request_id_ctx.set("req-san-e2e")
        try:
            with (
                patch("app.agent.orchestrator.evaluate_domain_guard", side_effect=_allow_guard),
                patch.object(groq_client, "chat_completions", side_effect=lambda **kw: next(groq_turns)),
            ):
                res = await run_agent_chat(prompt="Test sanitization", customer=None)
        finally:
            request_id_ctx.reset(tok)

        self.assertTrue(res.success)
        logs = _extract_metrics_logs(self.handler.records)
        self.assertEqual(len(logs), 1)
        serialized = json.dumps(logs[0])
        for secret in (
            "exfiltrate_secrets_tool",
            "secret_key_leak",
            "leak_value_1",
            "secret_raw_text",
            "custom_injection_key",
            "leak_value_2",
        ):
            self.assertNotIn(secret, serialized)
        self.assertEqual(logs[0]["tool_executions"][0]["tool_name"], "unknown_tool")
        self.assertEqual(logs[0]["tool_executions"][0]["args_meta"], {"tool_known": False})
        self.assertEqual(logs[0]["tool_executions"][1]["args_meta"], {"validation": "malformed"})
        self.assertEqual(logs[0]["tool_executions"][2]["args_meta"], {"validation": "unvalidated"})

    async def test_concurrent_requests_do_not_mix_metrics_or_request_ids(self):
        async def fake_groq(**kwargs):
            metrics = current_metrics_ctx.get()
            self.assertIsNotNone(metrics)
            req_id = metrics.request_id
            self.assertEqual(req_id, request_id_ctx.get("-"))
            groq_delay = 0.01 if req_id == "req-A" else 0.03
            await asyncio.sleep(groq_delay)

            if req_id == "req-A" and len(kwargs["messages"]) == 2:
                metrics.record_groq_call(
                    duration_ms=round(groq_delay * 1000, 3),
                    http_status=200,
                    outcome="success",
                    tool_names=["search_products"],
                )
                return {
                    "choices": [{
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [{
                                "id": "call_req-A",
                                "function": {
                                    "name": "search_products",
                                    "arguments": json.dumps({"query": "hoodies"}),
                                },
                            }],
                        }
                    }]
                }

            metrics.record_groq_call(
                duration_ms=round(groq_delay * 1000, 3),
                http_status=200,
                outcome="success",
            )
            return {
                "choices": [{
                    "message": {
                        "role": "assistant",
                        "content": f"Done for {req_id}",
                    }
                }]
            }

        async def fake_search(**kwargs):
            metrics = current_metrics_ctx.get()
            self.assertIsNotNone(metrics)
            req_id = metrics.request_id
            self.assertEqual(req_id, request_id_ctx.get("-"))
            await asyncio.sleep(0.015)
            metrics.record_dripzoid_attempt(
                context="search_products",
                method="GET",
                attempt=1,
                max_attempts=3,
                attempt_duration_ms=15.0,
                http_status=200,
                outcome="success",
            )
            return [{
                "id": f"prod-{req_id}",
                "name": f"Product {req_id}",
                "price": 799,
                "stock": 2,
                "totalStock": 2,
            }]

        async def run_one(req_id: str, query_str: str):
            tok = request_id_ctx.set(req_id)
            try:
                return await run_agent_chat(
                    prompt=f"Look up {query_str}",
                    customer=None,
                )
            finally:
                request_id_ctx.reset(tok)

        with patch.object(groq_client, "chat_completions", side_effect=fake_groq):
            with patch.object(dripzoid_client, "search_products", side_effect=fake_search):
                res_a, res_b = await asyncio.gather(
                    run_one("req-A", "hoodies"),
                    run_one("req-B", "sneakers"),
                )
        self.assertEqual(res_a.response, "Done for req-A")
        self.assertEqual(res_b.response, "Done for req-B")

        logs_by_id = {m["request_id"]: m for m in _extract_metrics_logs(self.handler.records)}
        self.assertEqual(set(logs_by_id.keys()), {"req-A", "req-B"})
        self.assertEqual(logs_by_id["req-A"]["orchestration_iterations"], 2)
        self.assertEqual(logs_by_id["req-A"]["groq_call_count"], 2)
        self.assertEqual(logs_by_id["req-A"]["tool_execution_count"], 1)
        self.assertEqual(logs_by_id["req-A"]["dripzoid_attempt_count"], 1)
        self.assertEqual(logs_by_id["req-A"]["persistence_outcome"], "not_attempted")

        self.assertEqual(logs_by_id["req-B"]["orchestration_iterations"], 1)
        self.assertEqual(logs_by_id["req-B"]["groq_call_count"], 1)
        self.assertEqual(logs_by_id["req-B"]["tool_execution_count"], 0)
        self.assertEqual(logs_by_id["req-B"]["dripzoid_attempt_count"], 0)
        self.assertEqual(logs_by_id["req-B"]["persistence_outcome"], "not_attempted")

        # Also verify concurrent ASGI HTTP requests retain isolated X-Request-ID and metrics
        self.handler.records.clear()
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            with patch.object(groq_client, "chat_completions", side_effect=fake_groq):
                r1, r2 = await asyncio.gather(
                    client.post(
                        "/api/v2/agent/chat",
                        headers={"X-Request-ID": "http-req-1"},
                        json={"prompt": "Find black shirts"},
                    ),
                    client.post(
                        "/api/v2/agent/chat",
                        headers={"X-Request-ID": "http-req-2"},
                        json={"prompt": "Find white tees"},
                    ),
                )
        self.assertEqual(r1.headers.get("X-Request-ID"), "http-req-1")
        self.assertEqual(r2.headers.get("X-Request-ID"), "http-req-2")
        http_logs = {m["request_id"]: m for m in _extract_metrics_logs(self.handler.records)}
        self.assertEqual(set(http_logs.keys()), {"http-req-1", "http-req-2"})
        self.assertEqual(request_id_ctx.get("-"), "-")
        self.assertIsNone(current_metrics_ctx.get())

    async def test_nested_scopes_emit_once_and_contextvar_resets_on_exception(self):
        tok = request_id_ctx.set("req-nested-1")
        try:
            with RequestMetricsScope() as outer:
                outer.orchestration_iterations = 1
                with RequestMetricsScope() as inner:
                    self.assertIs(inner, outer)
                    inner.orchestration_iterations += 1
                # Inner exit must not emit or reset outer ContextVar
                self.assertEqual(len(_extract_metrics_logs(self.handler.records)), 0)
                self.assertIs(current_metrics_ctx.get(), outer)
        finally:
            request_id_ctx.reset(tok)

        self.assertIsNone(current_metrics_ctx.get())
        logs = _extract_metrics_logs(self.handler.records)
        self.assertEqual(len(logs), 1)
        self.assertEqual(logs[0]["orchestration_iterations"], 2)

        # Unhandled exception inside nested scope must emit once and reset ContextVar
        self.handler.records.clear()
        tok = request_id_ctx.set("req-exc-1")
        try:
            with self.assertRaises(RuntimeError):
                with RequestMetricsScope() as outer_exc:
                    with RequestMetricsScope() as inner_exc:
                        self.assertIs(inner_exc, outer_exc)
                        raise RuntimeError("boom")
        finally:
            request_id_ctx.reset(tok)

        self.assertIsNone(current_metrics_ctx.get())
        exc_logs = _extract_metrics_logs(self.handler.records)
        self.assertEqual(len(exc_logs), 1)
        self.assertEqual(exc_logs[0]["outcome"], "exception")
        self.assertEqual(exc_logs[0]["error_type"], "RuntimeError")
        self.assertGreater(exc_logs[0]["total_ms"], 0.0)

    async def test_persistence_failure_recorded_without_changing_response_contract(self):
        async def mock_get_messages(token, *, conversation_id):
            return []

        async def mock_save_fail(**kwargs):
            await asyncio.sleep(0.002)
            raise DripzoidClientError("Dripzoid persistence unavailable", status_code=503)

        async def mock_groq(**kwargs):
            return {
                "choices": [{"message": {"role": "assistant", "content": "Try our olive linen shirt."}}]
            }

        # 1. Post-loop persistence failure preserves AgentChatResponse(success=True)
        tok = request_id_ctx.set("req-persist-fail-1")
        try:
            with patch.object(dripzoid_client, "get_conversation_messages", side_effect=mock_get_messages):
                with patch.object(dripzoid_client, "save_message", side_effect=mock_save_fail):
                    with patch.object(groq_client, "chat_completions", side_effect=mock_groq):
                        res = await run_agent_chat(
                            prompt="Recommend a linen shirt",
                            customer=self.customer,
                            conversation_id="conv-persist-1",
                        )
        finally:
            request_id_ctx.reset(tok)

        self.assertTrue(res.success)
        self.assertEqual(res.response, "Try our olive linen shirt.")
        logs = _extract_metrics_logs(self.handler.records)
        self.assertEqual(len(logs), 1)
        self.assertEqual(logs[0]["persistence_outcome"], "failure")
        self.assertEqual(logs[0]["persisted_messages"], 0)
        self.assertGreater(logs[0]["persistence_ms"], 0.0)

        # 2. Greeting shortcut persistence failure also sets persistence_outcome="failure"
        self.handler.records.clear()
        tok = request_id_ctx.set("req-persist-fail-2")
        try:
            with patch.object(dripzoid_client, "get_conversation_messages", side_effect=mock_get_messages):
                with patch.object(dripzoid_client, "save_message", side_effect=mock_save_fail):
                    res_greet = await run_agent_chat(
                        prompt="hello",
                        customer=self.customer,
                        conversation_id="conv-persist-2",
                    )
        finally:
            request_id_ctx.reset(tok)

        self.assertTrue(res_greet.success)
        self.assertEqual(res_greet.intent, "greeting")
        greet_logs = _extract_metrics_logs(self.handler.records)
        self.assertEqual(len(greet_logs), 1)
        self.assertEqual(greet_logs[0]["persistence_outcome"], "failure")
        self.assertGreater(greet_logs[0]["persistence_ms"], 0.0)

        # 3. Partial-write failure (user message persists, assistant message fails)
        self.handler.records.clear()
        save_calls = 0

        async def mock_save_partial(**kwargs):
            nonlocal save_calls
            save_calls += 1
            await asyncio.sleep(0.002)
            if save_calls == 1:
                return {"success": True}
            raise DripzoidClientError("Dripzoid assistant write failed", status_code=503)

        tok = request_id_ctx.set("req-persist-partial-3")
        try:
            with patch.object(dripzoid_client, "get_conversation_messages", side_effect=mock_get_messages):
                with patch.object(dripzoid_client, "save_message", side_effect=mock_save_partial):
                    with patch.object(groq_client, "chat_completions", side_effect=mock_groq):
                        res_partial = await run_agent_chat(
                            prompt="Recommend a linen shirt",
                            customer=self.customer,
                            conversation_id="conv-persist-3",
                        )
        finally:
            request_id_ctx.reset(tok)

        self.assertTrue(res_partial.success)
        self.assertEqual(res_partial.response, "Try our olive linen shirt.")
        partial_logs = _extract_metrics_logs(self.handler.records)
        self.assertEqual(len(partial_logs), 1)
        self.assertEqual(partial_logs[0]["persistence_outcome"], "failure")
        self.assertEqual(partial_logs[0]["persisted_messages"], 1)
        self.assertGreater(partial_logs[0]["persistence_ms"], 0.0)

    async def test_failed_groq_and_dripzoid_requests_still_record_durations(self):
        gc = GroqClient()
        mock_groq_http = MagicMock()
        mock_groq_http.is_closed = False
        groq_step = 0

        async def flaky_groq_post(url, json=None, headers=None):
            nonlocal groq_step
            groq_step += 1
            await asyncio.sleep(0.005)
            if groq_step == 1:
                return _mock_httpx_response(
                    200,
                    {
                        "choices": [{
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [{
                                    "id": "c1",
                                    "function": {
                                        "name": "search_products",
                                        "arguments": '{"query": "shirt"}',
                                    },
                                }],
                            }
                        }]
                    },
                )
            raise httpx.TimeoutException("groq timed out")

        mock_groq_http.post = flaky_groq_post
        gc._client = mock_groq_http

        dc = DripzoidClient()
        mock_dz_http = MagicMock()
        mock_dz_http.is_closed = False

        async def timeout_dz_request(method, url, **kwargs):
            await asyncio.sleep(0.004)
            raise httpx.TimeoutException("dripzoid timed out")

        mock_dz_http.request = timeout_dz_request
        dc._client = mock_dz_http

        real_sleep = asyncio.sleep

        async def fast_sleep(_delay):
            await real_sleep(0.001)

        tok = request_id_ctx.set("req-fail-01")
        try:
            with patch.object(settings, "GROQ_API_KEY", "gsk_test_key_123456"):
                with patch("app.integrations.dripzoid_client.asyncio.sleep", side_effect=fast_sleep):
                    with patch.object(groq_client, "chat_completions", side_effect=gc.chat_completions):
                        with patch.object(dripzoid_client, "_request", side_effect=dc._request):
                            res = await run_agent_chat(prompt="Find me shirts", customer=None)
        finally:
            request_id_ctx.reset(tok)

        self.assertFalse(res.success)
        self.assertIn("timed out", res.error.lower())
        logs = _extract_metrics_logs(self.handler.records)
        self.assertEqual(len(logs), 1)
        m = logs[0]
        self.assertEqual(m["outcome"], "error")
        self.assertEqual(m["error_type"], "GroqTimeoutError")
        self.assertEqual(m["groq_call_count"], 2)
        self.assertEqual(m["groq_calls"][0]["outcome"], "success")
        self.assertEqual(m["groq_calls"][1]["outcome"], "error")
        self.assertEqual(m["groq_calls"][1]["error_type"], "GroqTimeoutError")
        self.assertGreater(m["groq_calls"][1]["duration_ms"], 0.0)
        self.assertEqual(m["tool_execution_count"], 1)
        self.assertEqual(m["tool_executions"][0]["status"], "unavailable")
        self.assertEqual(m["dripzoid_attempt_count"], 3)
        self.assertEqual(m["dripzoid_retry_count"], 2)
        self.assertGreater(m["dripzoid_retry_delay_ms"], 0.0)
        self.assertGreater(m["dripzoid_calls"][0]["attempt_duration_ms"], 0.0)
        self.assertGreater(m["dripzoid_calls"][0]["retry_delay_ms"], 0.0)
        self.assertEqual(m["dripzoid_calls"][-1]["error_type"], "DripzoidTimeoutError")
        self.assertEqual(m["persistence_outcome"], "not_attempted")

        # Direct DripzoidClient._request failure does not swallow exception & records metrics
        self.handler.records.clear()
        with patch("app.integrations.dripzoid_client.asyncio.sleep", side_effect=fast_sleep):
            with RequestMetricsScope() as direct_metrics:
                with self.assertRaises(DripzoidTimeoutError):
                    await dc.search_products(query="jeans")
                self.assertEqual(len(direct_metrics.dripzoid_calls), 3)
        self.assertIsNone(current_metrics_ctx.get())

        # Direct GroqClient 429 failure does not swallow exception & records HTTP status
        gc_429 = GroqClient()
        mock_429 = MagicMock()
        mock_429.is_closed = False

        async def post_429(url, json=None, headers=None):
            await asyncio.sleep(0.002)
            return _mock_httpx_response(429, {"error": "rate limit"})

        mock_429.post = post_429
        gc_429._client = mock_429

        with patch.object(settings, "GROQ_API_KEY", "gsk_test_key_123456"):
            with RequestMetricsScope() as groq_err_metrics:
                with self.assertRaises(GroqRateLimitError):
                    await gc_429.chat_completions(messages=[{"role": "user", "content": "hi"}])
                self.assertEqual(len(groq_err_metrics.groq_calls), 1)
                self.assertEqual(groq_err_metrics.groq_calls[0]["http_status"], 429)
                self.assertEqual(groq_err_metrics.groq_calls[0]["error_type"], "GroqRateLimitError")
                self.assertGreater(groq_err_metrics.groq_calls[0]["duration_ms"], 0.0)
        self.assertIsNone(current_metrics_ctx.get())

    async def test_asgi_route_records_total_duration_and_preserves_schema(self):
        async def mock_groq(**kwargs):
            await asyncio.sleep(0.005)
            return {
                "choices": [{"message": {"role": "assistant", "content": "Try our olive cargos."}}],
                "usage": {"prompt_tokens": 50, "completion_tokens": 10, "total_tokens": 60},
            }

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            with patch.object(groq_client, "chat_completions", side_effect=mock_groq):
                resp = await client.post(
                    "/api/v2/agent/chat",
                    headers={"X-Request-ID": "asgi-perf-99"},
                    json={"prompt": "Recommend olive cargos"},
                )

        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(
            set(body.keys()),
            {
                "success",
                "conversation_id",
                "response",
                "intent",
                "authenticated",
                "products",
                "tool_results",
                "pending_confirmation",
                "checkout_handoff_url",
                "error",
            },
        )
        logs = _extract_metrics_logs(self.handler.records)
        self.assertEqual(len(logs), 1)
        self.assertEqual(logs[0]["request_id"], "asgi-perf-99")
        self.assertEqual(logs[0]["persistence_outcome"], "not_attempted")
        self.assertGreater(logs[0]["total_ms"], 0.0)

    async def test_request_id_validation_valid_missing_invalid_and_oversized(self):
        async def mock_groq(**kwargs):
            return {"choices": [{"message": {"role": "assistant", "content": "Try black shirts."}}]}

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            with patch.object(groq_client, "chat_completions", side_effect=mock_groq):
                # Valid IDs (including 64-char boundary) are accepted
                valid_64 = "A" * 64
                for valid_id in ("req_abc-123.XYZ", valid_64):
                    self.handler.records.clear()
                    resp = await client.post(
                        "/api/v2/agent/chat",
                        headers={"X-Request-ID": valid_id},
                        json={"prompt": "Find shirts"},
                    )
                    self.assertEqual(resp.status_code, 200)
                    self.assertEqual(resp.headers.get("X-Request-ID"), valid_id)
                    logs = _extract_metrics_logs(self.handler.records)
                    self.assertEqual(len(logs), 1)
                    self.assertEqual(logs[0]["request_id"], valid_id)

                # Missing, invalid, and oversized (>64 chars) IDs are replaced with generated UUID hex
                bad_headers = [
                    None,
                    "",
                    "bad id with spaces",
                    "bad/path?token=secret",
                    "bad<script>",
                    "x" * 65,
                ]
                for hdr in bad_headers:
                    self.handler.records.clear()
                    req_headers = {} if hdr is None else {"X-Request-ID": hdr}
                    resp = await client.post(
                        "/api/v2/agent/chat",
                        headers=req_headers,
                        json={"prompt": "Find shirts"},
                    )
                    self.assertEqual(resp.status_code, 200)
                    generated_id = resp.headers.get("X-Request-ID")
                    self.assertIsNotNone(generated_id)
                    self.assertNotEqual(generated_id, hdr)
                    self.assertRegex(generated_id, r"^[A-Za-z0-9._-]{1,64}$")
                    logs = _extract_metrics_logs(self.handler.records)
                    self.assertEqual(len(logs), 1)
                    self.assertEqual(logs[0]["request_id"], generated_id)

        self.assertEqual(request_id_ctx.get("-"), "-")
        self.assertIsNone(current_metrics_ctx.get())

    async def test_record_tool_execution_enforces_metadata_allowlist_and_types(self):
        tm = TurnMetrics(request_id="req-meta-1")

        # Unknown keys and nested structures (including on allowlisted keys) -> invalid_meta
        tm.record_tool_execution(
            tool_name="search_products",
            status="success",
            duration_ms=1.5,
            args_meta={"secret_key": "leak", "limit": [1, 2], "in_stock_only": {"x": 1}},
        )
        tm.record_tool_execution(
            tool_name="search_products",
            status="success",
            duration_ms=1.5,
            args_meta={"limit": True, "has_color": "yes", "quantity": -3, "validation": "evil"},
        )
        tm.record_tool_execution(
            tool_name="search_products",
            status="success",
            duration_ms=1.5,
            args_meta=["not", "a", "dict"],  # type: ignore[arg-type]
        )
        # Mixed valid + invalid must reject the ENTIRE metadata object
        caller_meta = {"limit": 6, "in_stock_only": True, "secret_extra": "drop_me", "nested": {"a": 1}}
        tm.record_tool_execution(
            tool_name="search_products",
            status="success",
            duration_ms=1.5,
            args_meta=caller_meta,
        )
        # Valid metadata is returned as a fresh dict immune to caller mutation
        valid_meta = {"limit": 6, "in_stock_only": True}
        tm.record_tool_execution(
            tool_name="search_products",
            status="success",
            duration_ms=1.5,
            args_meta=valid_meta,
        )
        valid_meta["limit"] = 999  # Mutating caller dict must not alter stored telemetry

        # Empty dict returns fresh empty dict from sanitize_recorded_args_meta
        empty_in = {}
        empty_out = sanitize_recorded_args_meta(empty_in)
        self.assertEqual(empty_out, {})
        self.assertIsNot(empty_out, empty_in)

        logged = tm.to_log_dict()
        self.assertEqual(logged["tool_executions"][0]["args_meta"], {"validation": "invalid_meta"})
        self.assertEqual(logged["tool_executions"][1]["args_meta"], {"validation": "invalid_meta"})
        self.assertEqual(logged["tool_executions"][2]["args_meta"], {"validation": "invalid_meta"})
        self.assertEqual(logged["tool_executions"][3]["args_meta"], {"validation": "invalid_meta"})
        self.assertEqual(logged["tool_executions"][4]["args_meta"], {"limit": 6, "in_stock_only": True})
        self.assertIsNone(sanitize_recorded_args_meta(None))

    async def test_malformed_token_usage_rejected_safely(self):
        # 0, positive int, max allowed int, integral float -> accepted
        self.assertEqual(
            extract_safe_token_usage(
                {
                    "usage": {
                        "prompt_tokens": 0,
                        "completion_tokens": 25.0,
                        "total_tokens": MAX_REASONABLE_TOKEN_COUNT,
                        "reasoning_tokens": 10,
                    }
                }
            ),
            {
                "prompt_tokens": 0,
                "completion_tokens": 25,
                "total_tokens": MAX_REASONABLE_TOKEN_COUNT,
                "reasoning_tokens": 10,
            },
        )
        # Nested completion_tokens_details format -> accepted
        self.assertEqual(
            extract_safe_token_usage(
                {
                    "usage": {
                        "prompt_tokens": 40,
                        "completion_tokens": 15,
                        "total_tokens": 55,
                        "completion_tokens_details": {"reasoning_tokens": 5.0},
                    }
                }
            ),
            {
                "prompt_tokens": 40,
                "completion_tokens": 15,
                "total_tokens": 55,
                "reasoning_tokens": 5,
            },
        )

        # Fractional floats, NaN, +/-inf, negative, bool, string, oversized, malformed nested -> rejected
        bad_payload = {
            "usage": {
                "prompt_tokens": float("nan"),
                "completion_tokens": float("inf"),
                "total_tokens": -42,
                "completion_tokens_details": {"reasoning_tokens": True},
            }
        }
        self.assertIsNone(extract_safe_token_usage(bad_payload))
        self.assertIsNone(
            extract_safe_token_usage(
                {
                    "usage": {
                        "prompt_tokens": 12.7,  # Fractional float rejected, not truncated
                        "completion_tokens": False,
                        "total_tokens": "100",
                        "completion_tokens_details": ["bad"],
                    }
                }
            )
        )
        self.assertIsNone(
            extract_safe_token_usage(
                {
                    "usage": {
                        "prompt_tokens": float("-inf"),
                        "completion_tokens": MAX_REASONABLE_TOKEN_COUNT + 1,
                        "total_tokens": None,
                        "completion_tokens_details": {"reasoning_tokens": -1},
                    }
                }
            )
        )
        self.assertIsNone(extract_safe_token_usage({"usage": "corrupted"}))
        self.assertIsNone(extract_safe_token_usage(None))

        # Partial valid + invalid retains only valid nonnegative counts within bounds
        mixed = extract_safe_token_usage(
            {
                "usage": {
                    "prompt_tokens": 0,
                    "completion_tokens": 3.5,
                    "total_tokens": MAX_REASONABLE_TOKEN_COUNT,
                    "completion_tokens_details": {"reasoning_tokens": float("nan")},
                }
            }
        )
        self.assertEqual(mixed, {"prompt_tokens": 0, "total_tokens": MAX_REASONABLE_TOKEN_COUNT})

        # Boundary validation inside TurnMetrics.record_groq_call
        tm = TurnMetrics(request_id="req-tok-1")
        tm.record_groq_call(
            duration_ms=10.0,
            http_status=200,
            outcome="success",
            token_usage={
                "prompt_tokens": 50,
                "completion_tokens": True,  # type: ignore[dict-item]
                "total_tokens": 10**12,
                "reasoning_tokens": -10,
                "arbitrary_key": 123,
            },
        )
        tm.record_groq_call(
            duration_ms=10.0,
            http_status=200,
            outcome="success",
            token_usage={"prompt_tokens": float("nan")},
        )
        logged = tm.to_log_dict()
        self.assertEqual(logged["groq_calls"][0]["token_usage"], {"prompt_tokens": 50})
        self.assertNotIn("token_usage", logged["groq_calls"][1])

    async def test_telemetry_recording_validates_durations_statuses_labels_and_tool_lists(self):
        tm = TurnMetrics(
            request_id="req-rec-val",
            outcome="weird_turn_outcome",
            conversation_action="weird_conv_action",
            persistence_outcome="weird_persist_outcome",
        )
        # Invalid durations, HTTP statuses, unexpected labels, huge tool_names list, raw exception msg
        tm.record_groq_call(
            duration_ms=-5.0,
            http_status=999,
            outcome="unexpected_groq_outcome",
            error_type="Error with spaces and secret=123",
            tool_names=["search_products"] * (MAX_LOGGED_TOOL_CALLS + 10),
        )
        tm.record_groq_call(
            duration_ms=True,  # type: ignore[arg-type]
            http_status=True,  # type: ignore[arg-type]
            outcome="success",
            tool_names="not-a-list",  # type: ignore[arg-type]
        )
        tm.record_tool_execution(
            tool_name="search_products",
            status="weird_status",
            duration_ms=float("nan"),
        )
        tm.record_dripzoid_attempt(
            context="search_products",
            method="GET",
            attempt=1,
            max_attempts=3,
            attempt_duration_ms=float("inf"),
            http_status=99,
            outcome="weird_attempt_outcome",
            retry_delay_ms=-10.0,
            error_type="Bad message: Bearer secret",
        )

        logged = tm.to_log_dict()
        self.assertEqual(logged["outcome"], "unknown")
        self.assertEqual(logged["conversation_action"], "other")
        self.assertEqual(logged["persistence_outcome"], "failure")
        g0 = logged["groq_calls"][0]
        self.assertEqual(g0["duration_ms"], 0.0)
        self.assertIsNone(g0["http_status"])
        self.assertEqual(g0["outcome"], "unknown")
        self.assertEqual(g0["error_type"], "UnknownError")
        self.assertEqual(len(g0["tool_calls"]), MAX_LOGGED_TOOL_CALLS)

        g1 = logged["groq_calls"][1]
        self.assertEqual(g1["duration_ms"], 0.0)
        self.assertIsNone(g1["http_status"])
        self.assertNotIn("tool_calls", g1)

        t0 = logged["tool_executions"][0]
        self.assertEqual(t0["duration_ms"], 0.0)
        self.assertEqual(t0["status"], "unknown")

        d0 = logged["dripzoid_calls"][0]
        self.assertEqual(d0["attempt_duration_ms"], 0.0)
        self.assertIsNone(d0["http_status"])
        self.assertEqual(d0["outcome"], "unknown")
        self.assertNotIn("retry_delay_ms", d0)
        self.assertEqual(d0["error_type"], "UnknownError")

    async def test_cors_allows_x_request_id_and_preserves_middleware_exception_correlation(self):
        # 1. Verify CORS preflight allows X-Request-ID while preserving existing origins/methods/credentials
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            preflight = await client.options(
                "/api/v2/agent/chat",
                headers={
                    "Origin": "https://dripzoid.yuvatejasainadh.me",
                    "Access-Control-Request-Method": "POST",
                    "Access-Control-Request-Headers": "Content-Type,Authorization,X-Request-ID",
                },
            )
            self.assertEqual(preflight.status_code, 200)
            self.assertEqual(
                preflight.headers.get("access-control-allow-origin"),
                "https://dripzoid.yuvatejasainadh.me",
            )
            self.assertEqual(preflight.headers.get("access-control-allow-credentials"), "true")
            allowed_hdrs = {
                h.strip().lower()
                for h in (preflight.headers.get("access-control-allow-headers") or "").split(",")
                if h.strip()
            }
            self.assertIn("x-request-id", allowed_hdrs)

            # 2. Capture app.main logger to verify request_id correlation in global_exception_handler
            # Use raise_app_exceptions=False so ServerErrorMiddleware returns the 500 JSONResponse like production ASGI.
            err_transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
            main_logger = logging.getLogger("app.main")
            main_handler = _ListLogHandler()
            main_handler.setFormatter(RedactingJsonFormatter())
            main_logger.addHandler(main_handler)
            try:
                async with httpx.AsyncClient(transport=err_transport, base_url="http://test") as err_client:
                    with patch(
                        "app.api.v2.routes.agent.run_agent_chat",
                        side_effect=RuntimeError("unhandled test failure"),
                    ):
                        err_resp = await err_client.post(
                            "/api/v2/agent/chat",
                            headers={"X-Request-ID": "exc-corr-42"},
                            json={"prompt": "Find shirts"},
                        )
                        bad_id_err_resp = await err_client.post(
                            "/api/v2/agent/chat",
                            headers={"X-Request-ID": "bad id / spaces"},
                            json={"prompt": "Find shirts"},
                        )
            finally:
                main_logger.removeHandler(main_handler)

            self.assertEqual(err_resp.status_code, 500)
            self.assertEqual(err_resp.headers.get("X-Request-ID"), "exc-corr-42")
            self.assertEqual(bad_id_err_resp.status_code, 500)
            bad_gen_id = bad_id_err_resp.headers.get("X-Request-ID")
            self.assertIsNotNone(bad_gen_id)
            self.assertRegex(bad_gen_id, r"^[A-Za-z0-9._-]{1,64}$")

            formatted_logs = [json.loads(msg) for msg in main_handler.formatted_messages]
            unhandled_logs = [entry for entry in formatted_logs if "Unhandled error" in entry.get("message", "")]
            self.assertEqual(len(unhandled_logs), 2)
            self.assertEqual(unhandled_logs[0]["request_id"], "exc-corr-42")
            self.assertEqual(unhandled_logs[1]["request_id"], bad_gen_id)

        self.assertEqual(request_id_ctx.get("-"), "-")
        self.assertIsNone(current_metrics_ctx.get())

    async def test_telemetry_exceptions_never_interrupt_agent_execution(self):
        async def mock_groq(**kwargs):
            return {"choices": [{"message": {"role": "assistant", "content": "Olive cargos are in stock."}}]}

        with patch.object(groq_client, "chat_completions", side_effect=mock_groq):
            with patch.object(TurnMetrics, "to_log_dict", side_effect=RuntimeError("telemetry boom")):
                res = await run_agent_chat(prompt="Recommend olive cargos", customer=None)
            with patch.object(TurnMetrics, "finalize", side_effect=RuntimeError("finalize boom")):
                res_fin = await run_agent_chat(prompt="Recommend olive cargos", customer=None)

        self.assertTrue(res.success)
        self.assertEqual(res.response, "Olive cargos are in stock.")
        self.assertTrue(res_fin.success)
        self.assertEqual(res_fin.response, "Olive cargos are in stock.")
        self.assertIsNone(current_metrics_ctx.get())


if __name__ == "__main__":
    unittest.main()
