import unittest
from unittest.mock import AsyncMock, patch, MagicMock
import httpx
import time

from app.main import app


class TestEndpointMatrix(unittest.IsolatedAsyncioTestCase):

    async def asyncSetUp(self):
        self.transport = httpx.ASGITransport(app=app)
        self.client = httpx.AsyncClient(transport=self.transport, base_url="http://test")

    async def asyncTearDown(self):
        await self.client.aclose()

    async def test_root_endpoint_success(self):
        t0 = time.time()
        resp = await self.client.get("/")
        elapsed = time.time() - t0

        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data.get("message"), "AskDrip SDK Running")
        self.assertLess(elapsed, 1.0)

    async def test_health_endpoint_success(self):
        t0 = time.time()
        resp = await self.client.get("/api/v1/health")
        elapsed = time.time() - t0

        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertTrue(data.get("success"))
        self.assertEqual(data.get("route"), "/api/v1/health/")
        self.assertEqual(data.get("data", {}).get("status"), "healthy")
        self.assertEqual(data.get("data", {}).get("service"), "AskDrip")
        self.assertLess(elapsed, 1.0)

    @patch("app.services.dripzoid_service.DripzoidService.save_message", new_callable=AsyncMock)
    @patch("app.services.assistant_service.search_products_from_keywords", return_value=[{"name": "Dripzoid Baggy Jeans", "semanticScore": 0.92}])
    @patch("app.services.chat_service.validate_fashion_prompt", return_value=True)
    @patch("app.services.ai_service.validate_fashion_prompt", return_value=True)
    @patch("app.services.chat_service.retrieve_context", return_value="Fashion Context")
    async def test_chat_endpoint_success(self, mock_rag, mock_ai_guard, mock_chat_guard, mock_search, mock_save):
        mock_response_data = {
            "choices": [{"message": {"role": "assistant", "content": "Pair with baggy jeans."}}]
        }
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = mock_response_data
        mock_resp.raise_for_status = MagicMock()

        original_post = httpx.AsyncClient.post
        async def selective_post(self_client, url, *args, **kwargs):
            if "ask-ai" in str(url) or "chat/completions" in str(url):
                return mock_resp
            return await original_post(self_client, url, *args, **kwargs)

        with patch("httpx.AsyncClient.post", side_effect=selective_post, autospec=True):
            t0 = time.time()
            resp = await self.client.post(
                "/api/v1/chat",
                json={
                    "userId": "usr_100",
                    "conversationId": "conv_100",
                    "prompt": "Recommend casual streetwear for college",
                },
            )
            elapsed = time.time() - t0

            self.assertEqual(resp.status_code, 200)
            data = resp.json()
            self.assertTrue(data.get("success"))
            self.assertEqual(data.get("route"), "/api/v1/chat/")
            self.assertEqual(data["data"]["conversationId"], "conv_100")
            self.assertIn("baggy jeans", data["data"]["response"].lower())
            self.assertEqual(len(data["data"]["products"]), 1)
            self.assertLess(elapsed, 2.0)

    async def test_chat_endpoint_missing_prompt(self):
        resp = await self.client.post(
            "/api/v1/chat",
            json={"userId": "usr_100", "conversationId": "conv_100"},
        )
        self.assertEqual(resp.status_code, 422)
        errors = resp.json().get("detail", [])
        self.assertTrue(any("prompt" in err.get("loc", []) for err in errors))

    async def test_chat_endpoint_missing_user_id(self):
        resp = await self.client.post(
            "/api/v1/chat",
            json={"conversationId": "conv_100", "prompt": "test prompt"},
        )
        self.assertEqual(resp.status_code, 422)
        errors = resp.json().get("detail", [])
        self.assertTrue(any("userId" in err.get("loc", []) for err in errors))

    async def test_chat_endpoint_missing_conversation_id(self):
        resp = await self.client.post(
            "/api/v1/chat",
            json={"userId": "usr_100", "prompt": "test prompt"},
        )
        self.assertEqual(resp.status_code, 422)
        errors = resp.json().get("detail", [])
        self.assertTrue(any("conversationId" in err.get("loc", []) for err in errors))

    @patch("app.services.dripzoid_service.DripzoidService.save_message", new_callable=AsyncMock)
    @patch("app.services.assistant_service.search_products_from_keywords", return_value=[{"name": "Dripzoid Oversized Hoodie", "semanticScore": 0.88}])
    @patch("app.services.outfit_service.validate_fashion_prompt", return_value=True)
    @patch("app.services.ai_service.validate_fashion_prompt", return_value=True)
    @patch("app.services.outfit_service.retrieve_context", return_value="Outfit Context")
    async def test_outfit_endpoint_success(self, mock_rag, mock_ai_guard, mock_outfit_guard, mock_search, mock_save):
        mock_response_data = {
            "choices": [{"message": {"role": "assistant", "content": "Style an oversized hoodie."}}]
        }
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = mock_response_data
        mock_resp.raise_for_status = MagicMock()

        original_post = httpx.AsyncClient.post
        async def selective_post(self_client, url, *args, **kwargs):
            if "ask-ai" in str(url) or "chat/completions" in str(url):
                return mock_resp
            return await original_post(self_client, url, *args, **kwargs)

        with patch("httpx.AsyncClient.post", side_effect=selective_post, autospec=True):
            t0 = time.time()
            resp = await self.client.post(
                "/api/v1/outfit",
                json={
                    "userId": "usr_200",
                    "conversationId": "conv_200",
                    "prompt": "Suggest a comfortable airport outfit",
                },
            )
            elapsed = time.time() - t0

            self.assertEqual(resp.status_code, 200)
            data = resp.json()
            self.assertTrue(data.get("success"))
            self.assertEqual(data.get("route"), "/api/v1/outfit/")
            self.assertEqual(data["data"]["conversationId"], "conv_200")
            self.assertIn("hoodie", data["data"]["response"].lower())
            self.assertLess(elapsed, 2.0)

    async def test_outfit_endpoint_empty_payload(self):
        resp = await self.client.post("/api/v1/outfit", json={})
        self.assertEqual(resp.status_code, 422)

    @patch("app.services.dripzoid_service.DripzoidService.save_message", new_callable=AsyncMock)
    @patch("app.services.assistant_service.search_products_from_keywords", return_value=[{"name": "Dripzoid Beige Cargo", "semanticScore": 0.85}])
    @patch("app.services.color_service.validate_fashion_prompt", return_value=True)
    @patch("app.services.ai_service.validate_fashion_prompt", return_value=True)
    @patch("app.services.color_service.retrieve_context", return_value="Color Context")
    async def test_color_match_endpoint_success(self, mock_rag, mock_ai_guard, mock_color_guard, mock_search, mock_save):
        mock_response_data = {
            "choices": [{"message": {"role": "assistant", "content": "Beige pairs with olive and black."}}]
        }
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = mock_response_data
        mock_resp.raise_for_status = MagicMock()

        original_post = httpx.AsyncClient.post
        async def selective_post(self_client, url, *args, **kwargs):
            if "ask-ai" in str(url) or "chat/completions" in str(url):
                return mock_resp
            return await original_post(self_client, url, *args, **kwargs)

        with patch("httpx.AsyncClient.post", side_effect=selective_post, autospec=True):
            t0 = time.time()
            resp = await self.client.post(
                "/api/v1/color-match",
                json={
                    "userId": "usr_300",
                    "conversationId": "conv_300",
                    "prompt": "What colors pair best with beige cargos?",
                },
            )
            elapsed = time.time() - t0

            self.assertEqual(resp.status_code, 200)
            data = resp.json()
            self.assertTrue(data.get("success"))
            self.assertEqual(data.get("route"), "/api/v1/color-match/")
            self.assertEqual(data["data"]["conversationId"], "conv_300")
            self.assertIn("beige", data["data"]["response"].lower())
            self.assertLess(elapsed, 2.0)

    async def test_color_match_endpoint_invalid_payload(self):
        resp = await self.client.post(
            "/api/v1/color-match",
            json={"userId": None, "conversationId": 123},
        )
        self.assertEqual(resp.status_code, 422)

    @patch("app.services.dripzoid_service.DripzoidService.save_message", new_callable=AsyncMock)
    @patch("app.services.assistant_service.search_products_from_keywords", return_value=[{"name": "Dripzoid Bomber Jacket", "semanticScore": 0.90}])
    @patch("app.services.recommendation_service.validate_fashion_prompt", return_value=True)
    @patch("app.services.ai_service.validate_fashion_prompt", return_value=True)
    @patch("app.services.recommendation_service.retrieve_context", return_value="Rec Context")
    async def test_recommendation_endpoint_success(self, mock_rag, mock_ai_guard, mock_rec_guard, mock_search, mock_save):
        mock_response_data = {
            "choices": [{"message": {"role": "assistant", "content": "I recommend the Dripzoid bomber jacket."}}]
        }
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = mock_response_data
        mock_resp.raise_for_status = MagicMock()

        original_post = httpx.AsyncClient.post
        async def selective_post(self_client, url, *args, **kwargs):
            if "ask-ai" in str(url) or "chat/completions" in str(url):
                return mock_resp
            return await original_post(self_client, url, *args, **kwargs)

        with patch("httpx.AsyncClient.post", side_effect=selective_post, autospec=True):
            t0 = time.time()
            resp = await self.client.post(
                "/api/v1/recommendation",
                json={
                    "userId": "usr_400",
                    "conversationId": "conv_400",
                    "prompt": "Recommend a jacket for college",
                },
            )
            elapsed = time.time() - t0

            self.assertEqual(resp.status_code, 200)
            data = resp.json()
            self.assertTrue(data.get("success"))
            self.assertEqual(data.get("route"), "/api/v1/recommendation/")
            self.assertEqual(data["data"]["conversationId"], "conv_400")
            self.assertIn("jacket", data["data"]["response"].lower())
            self.assertLess(elapsed, 2.0)

    async def test_recommendation_endpoint_missing_fields(self):
        resp = await self.client.post(
            "/api/v1/recommendation",
            json={"userId": "usr_400"},
        )
        self.assertEqual(resp.status_code, 422)

    async def test_method_not_allowed_chat_get(self):
        resp = await self.client.get("/api/v1/chat")
        self.assertEqual(resp.status_code, 405)

    async def test_method_not_allowed_outfit_get(self):
        resp = await self.client.get("/api/v1/outfit")
        self.assertEqual(resp.status_code, 405)

    async def test_method_not_allowed_color_match_get(self):
        resp = await self.client.get("/api/v1/color-match")
        self.assertEqual(resp.status_code, 405)

    async def test_method_not_allowed_recommendation_get(self):
        resp = await self.client.get("/api/v1/recommendation")
        self.assertEqual(resp.status_code, 405)

    async def test_method_not_allowed_health_post(self):
        resp = await self.client.post("/api/v1/health", json={})
        self.assertEqual(resp.status_code, 405)

    async def test_non_existent_route_404(self):
        resp = await self.client.get("/api/v1/non-existent-endpoint")
        self.assertEqual(resp.status_code, 404)


if __name__ == "__main__":
    unittest.main()
