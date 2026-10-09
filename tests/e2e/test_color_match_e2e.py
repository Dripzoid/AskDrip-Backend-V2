import unittest
from unittest.mock import AsyncMock, patch, MagicMock
import httpx
from app.main import app


class TestColorMatchE2E(unittest.IsolatedAsyncioTestCase):

    @patch("app.services.dripzoid_service.DripzoidService.save_message", new_callable=AsyncMock)
    @patch("app.services.color_service.retrieve_context", return_value="Beige -> Black, Olive, White")
    @patch("app.services.color_service.validate_fashion_prompt", return_value=True)
    @patch("app.services.ai_service.validate_fashion_prompt", return_value=True)
    @patch("app.services.assistant_service.search_products_from_keywords", return_value=[{"name": "Dripzoid Beige Cargo", "semanticScore": 0.85}])
    async def test_color_match_successful_e2e_flow(self, mock_search, mock_ai_guard, mock_color_guard, mock_rag, mock_save):
        mock_ai_response = {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "Beige pairs naturally with black, olive green, and crisp white."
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
                    "userId": "user-color-1",
                    "conversationId": "conv-color-1",
                    "prompt": "What colors pair best with beige cargos?"
                }
                response = await client.post("/api/v1/color-match", json=payload)

                self.assertEqual(response.status_code, 200)
                body = response.json()

                self.assertTrue(body.get("success"))
                self.assertEqual(body.get("route"), "/api/v1/color-match/")
                data = body.get("data", {})
                self.assertEqual(data.get("conversationId"), "conv-color-1")
                self.assertIn("Beige", data.get("response", ""))
                self.assertEqual(len(data.get("products", [])), 1)

                # Message persistence verification
                self.assertEqual(len(saved_messages), 2)
                self.assertEqual(saved_messages[0]["role"], "user")
                self.assertEqual(saved_messages[1]["role"], "assistant")


if __name__ == "__main__":
    unittest.main()
