import unittest
from unittest.mock import AsyncMock, patch, MagicMock
import httpx
from app.main import app


class TestOutfitE2E(unittest.IsolatedAsyncioTestCase):

    @patch("app.services.dripzoid_service.DripzoidService.save_message", new_callable=AsyncMock)
    @patch("app.services.outfit_service.retrieve_context", return_value="Outfit rules: neutral colors for airport looks.")
    @patch("app.services.outfit_service.validate_fashion_prompt", return_value=True)
    @patch("app.services.ai_service.validate_fashion_prompt", return_value=True)
    @patch("app.services.assistant_service.search_products_from_keywords", return_value=[{"name": "Dripzoid Oversized Hoodie", "semanticScore": 0.88}])
    async def test_outfit_successful_e2e_flow(self, mock_search, mock_ai_guard, mock_outfit_guard, mock_rag, mock_save):
        mock_ai_response = {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "For a comfortable airport outfit, style an oversized grey hoodie with black cargos and chunky sneakers."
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
                    "userId": "user-outfit-1",
                    "conversationId": "conv-outfit-1",
                    "prompt": "Suggest a comfortable airport outfit"
                }
                response = await client.post("/api/v1/outfit", json=payload)

                self.assertEqual(response.status_code, 200)
                body = response.json()

                self.assertTrue(body.get("success"))
                self.assertEqual(body.get("route"), "/api/v1/outfit/")
                data = body.get("data", {})
                self.assertEqual(data.get("conversationId"), "conv-outfit-1")
                self.assertIn("airport outfit", data.get("response", ""))
                self.assertEqual(len(data.get("products", [])), 1)

                # Message persistence verification
                self.assertEqual(len(saved_messages), 2)
                self.assertEqual(saved_messages[0]["role"], "user")
                self.assertEqual(saved_messages[1]["role"], "assistant")


if __name__ == "__main__":
    unittest.main()
