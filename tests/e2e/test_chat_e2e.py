import unittest
from unittest.mock import AsyncMock, patch, MagicMock
import httpx
from app.main import app


class TestChatE2E(unittest.IsolatedAsyncioTestCase):

    @patch("app.services.dripzoid_service.DripzoidService.save_message", new_callable=AsyncMock)
    @patch("app.services.chat_service.retrieve_context", return_value="Oversized tees pair with baggy jeans.")
    @patch("app.services.chat_service.validate_fashion_prompt", return_value=True)
    @patch("app.services.ai_service.validate_fashion_prompt", return_value=True)
    @patch("app.services.assistant_service.search_products_from_keywords", return_value=[{"name": "Dripzoid Baggy Jeans", "semanticScore": 0.92}])
    async def test_chat_successful_e2e_flow(self, mock_search, mock_ai_guard, mock_chat_guard, mock_rag, mock_save):
        mock_ai_response = {
            "id": "chatcmpl-e2e",
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "Pair an oversized graphic tee with black baggy jeans and clean white sneakers."
                    }
                }
            ]
        }
        mock_http_resp = MagicMock()
        mock_http_resp.status_code = 200
        mock_http_resp.json.return_value = mock_ai_response
        mock_http_resp.raise_for_status = MagicMock()

        saved_messages = []

        async def capture_save_message(*args, **kwargs):
            saved_messages.append(kwargs)
            return {"status": "saved"}

        mock_save.side_effect = capture_save_message

        original_post = httpx.AsyncClient.post

        async def selective_post(self_client, url, *args, **kwargs):
            if "ask-ai" in str(url) or "chat/completions" in str(url):
                return mock_http_resp
            return await original_post(self_client, url, *args, **kwargs)

        with patch("httpx.AsyncClient.post", side_effect=selective_post, autospec=True):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                payload = {
                    "userId": "e2e-user-123",
                    "conversationId": "e2e-conv-456",
                    "prompt": "Recommend a casual streetwear outfit for college"
                }
                response = await client.post("/api/v1/chat", json=payload)

                self.assertEqual(response.status_code, 200)
                body = response.json()

                # Verify Response Envelope
                self.assertTrue(body.get("success"))
                self.assertEqual(body.get("route"), "/api/v1/chat/")
                self.assertIsNotNone(body.get("response_time"))

                data = body.get("data", {})
                self.assertEqual(data.get("conversationId"), "e2e-conv-456")
                self.assertEqual(data.get("prompt"), "Recommend a casual streetwear outfit for college")
                self.assertEqual(data.get("response"), "Pair an oversized graphic tee with black baggy jeans and clean white sneakers.")
                self.assertIsInstance(data.get("products"), list)
                self.assertEqual(len(data.get("products")), 1)
                self.assertEqual(data.get("products")[0]["name"], "Dripzoid Baggy Jeans")

                # Verify Persistence Ordering: User message first, then assistant message
                self.assertEqual(len(saved_messages), 2)
                self.assertEqual(saved_messages[0]["role"], "user")
                self.assertEqual(saved_messages[0]["content"], payload["prompt"])
                self.assertEqual(saved_messages[1]["role"], "assistant")
                self.assertEqual(saved_messages[1]["content"], data["response"])

    async def test_chat_missing_required_fields_returns_422(self):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            # Missing prompt
            payload = {
                "userId": "e2e-user-123",
                "conversationId": "e2e-conv-456"
            }
            response = await client.post("/api/v1/chat", json=payload)
            self.assertEqual(response.status_code, 422)

    @patch("app.services.dripzoid_service.DripzoidService.save_message", new_callable=AsyncMock)
    @patch("app.services.chat_service.retrieve_context", return_value="Fashion context")
    @patch("app.services.chat_service.validate_fashion_prompt", return_value=True)
    @patch("app.services.ai_service.validate_fashion_prompt", return_value=True)
    @patch("app.services.assistant_service.search_products_from_keywords", return_value=[])
    async def test_chat_ai_timeout_returns_sanitized_fallback(self, mock_search, mock_ai_guard, mock_chat_guard, mock_rag, mock_save):
        original_post = httpx.AsyncClient.post

        async def selective_timeout(self_client, url, *args, **kwargs):
            if "ask-ai" in str(url) or "chat/completions" in str(url):
                raise httpx.TimeoutException("Connection timed out to upstream AI")
            return await original_post(self_client, url, *args, **kwargs)

        with patch("httpx.AsyncClient.post", side_effect=selective_timeout, autospec=True):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                payload = {
                    "userId": "e2e-user-123",
                    "conversationId": "e2e-conv-456",
                    "prompt": "Recommend a casual streetwear outfit for college"
                }
                response = await client.post("/api/v1/chat", json=payload)

                self.assertEqual(response.status_code, 200)
                body = response.json()
                self.assertTrue(body.get("success"))
                self.assertIn("high latency", body.get("data", {}).get("response", ""))


if __name__ == "__main__":
    unittest.main()
