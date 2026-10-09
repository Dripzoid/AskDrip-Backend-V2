import unittest
from unittest.mock import patch, MagicMock, AsyncMock
import numpy as np

from app.core.config import settings
from app.core.embedding_cache import cache
from app.services.kb_embedding_service import load_kb_vectors
from app.services.product_embedding_service import load_product_vectors
from app.services.embedding_service import generate_embedding
from app.services.dripzoid_service import DripzoidService


class TestDripzoidServicesUrlConfig(unittest.IsolatedAsyncioTestCase):

    def test_load_kb_vectors_uses_configured_settings_url(self):
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "vectors": [
                {
                    "route": "/chat",
                    "fact_text": "Sample fashion fact",
                    "embedding": [0.1, 0.2, 0.3],
                }
            ]
        }
        mock_response.raise_for_status = MagicMock()

        with patch.object(settings, "DRIPZOID_API_URL", "https://drz.yuvatejasainadh.me"):
            with patch("requests.get", return_value=mock_response) as mock_get:
                load_kb_vectors()

                mock_get.assert_called_once_with(
                    "https://drz.yuvatejasainadh.me/api/vectors/kb",
                    timeout=120,
                )
                self.assertIn("/chat", cache.kb_vectors)
                self.assertEqual(len(cache.kb_vectors["/chat"]["texts"]), 1)

    def test_load_kb_vectors_normalizes_trailing_slash(self):
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"vectors": []}
        mock_response.raise_for_status = MagicMock()

        with patch.object(settings, "DRIPZOID_API_URL", "https://drz.yuvatejasainadh.me/"):
            with patch("requests.get", return_value=mock_response) as mock_get:
                load_kb_vectors()

                mock_get.assert_called_once_with(
                    "https://drz.yuvatejasainadh.me/api/vectors/kb",
                    timeout=120,
                )

    def test_load_product_vectors_uses_configured_settings_url(self):
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "vectors": [
                {
                    "product_id": "prod_1",
                    "product": {"name": "Dripzoid Cargo", "price": 1200},
                    "embedding": [0.4, 0.5, 0.6],
                }
            ]
        }
        mock_response.raise_for_status = MagicMock()

        with patch.object(settings, "DRIPZOID_API_URL", "https://drz.yuvatejasainadh.me"):
            with patch("requests.get", return_value=mock_response) as mock_get:
                load_product_vectors()

                mock_get.assert_called_once_with(
                    "https://drz.yuvatejasainadh.me/api/vectors/products",
                    timeout=120,
                )
                self.assertIn("prod_1", cache.products)

    def test_generate_embedding_uses_configured_settings_url(self):
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"embedding": [0.1, 0.2, 0.3]}
        mock_response.raise_for_status = MagicMock()

        with patch.object(settings, "DRIPZOID_API_URL", "https://drz.yuvatejasainadh.me"):
            with patch("requests.post", return_value=mock_response) as mock_post:
                embedding = generate_embedding("streetwear outfit")

                mock_post.assert_called_once_with(
                    "https://drz.yuvatejasainadh.me/api/embed",
                    json={"text": "streetwear outfit"},
                    timeout=30,
                )
                self.assertEqual(embedding, [0.1, 0.2, 0.3])

    async def test_dripzoid_service_create_conversation_uses_settings_url(self):
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {"id": "conv_123", "title": "New Chat"}
        mock_resp.raise_for_status = MagicMock()

        with patch.object(settings, "DRIPZOID_API_URL", "https://drz.yuvatejasainadh.me"):
            with patch.object(settings, "DRIPZOID_INTERNAL_KEY", "internal-secret-key"):
                with patch("httpx.AsyncClient.post", new_callable=AsyncMock) as mock_post:
                    mock_post.return_value = mock_resp

                    result = await DripzoidService.create_conversation("user_1", "Test Title")

                    mock_post.assert_called_once()
                    call_url = mock_post.call_args[0][0]
                    headers = mock_post.call_args.kwargs["headers"]

                    self.assertEqual(call_url, "https://drz.yuvatejasainadh.me/api/v1/askdrip/conversations")
                    self.assertEqual(headers["X-Internal-Key"], "internal-secret-key")
                    self.assertEqual(headers["X-User-Id"], "user_1")
                    self.assertEqual(result["id"], "conv_123")

    async def test_dripzoid_service_save_message_uses_settings_url(self):
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {"success": True}
        mock_resp.raise_for_status = MagicMock()

        with patch.object(settings, "DRIPZOID_API_URL", "https://drz.yuvatejasainadh.me"):
            with patch.object(settings, "DRIPZOID_INTERNAL_KEY", "internal-secret-key"):
                with patch("httpx.AsyncClient.post", new_callable=AsyncMock) as mock_post:
                    mock_post.return_value = mock_resp

                    result = await DripzoidService.save_message(
                        user_id="user_1",
                        conversation_id="conv_123",
                        role="user",
                        content="Hi AskDrip",
                    )

                    mock_post.assert_called_once()
                    call_url = mock_post.call_args[0][0]
                    headers = mock_post.call_args.kwargs["headers"]

                    self.assertEqual(call_url, "https://drz.yuvatejasainadh.me/api/v1/askdrip/messages")
                    self.assertEqual(headers["X-Internal-Key"], "internal-secret-key")
                    self.assertEqual(headers["X-User-Id"], "user_1")
                    self.assertTrue(result["success"])

    async def test_dripzoid_service_get_messages_uses_settings_url(self):
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {"messages": []}
        mock_resp.raise_for_status = MagicMock()

        with patch.object(settings, "DRIPZOID_API_URL", "https://drz.yuvatejasainadh.me"):
            with patch.object(settings, "DRIPZOID_INTERNAL_KEY", "internal-secret-key"):
                with patch("httpx.AsyncClient.get", new_callable=AsyncMock) as mock_get:
                    mock_get.return_value = mock_resp

                    result = await DripzoidService.get_messages("user_1", "conv_123")

                    mock_get.assert_called_once()
                    call_url = mock_get.call_args[0][0]
                    headers = mock_get.call_args.kwargs["headers"]

                    self.assertEqual(
                        call_url,
                        "https://drz.yuvatejasainadh.me/api/v1/askdrip/conversations/conv_123/messages",
                    )
                    self.assertEqual(headers["X-Internal-Key"], "internal-secret-key")
                    self.assertEqual(headers["X-User-Id"], "user_1")
                    self.assertEqual(result["messages"], [])


if __name__ == "__main__":
    unittest.main()
