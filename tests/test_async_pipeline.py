import unittest
from unittest.mock import AsyncMock, patch, MagicMock
import httpx

from app.core.config import settings
from app.schemas.chat import ChatRequest
from app.schemas.common import PromptRequest
from app.services.ai_service import generate_ai_response
from app.services.assistant_service import generate_assistant_response
from app.services.chat_service import generate_chat_response
from app.services.outfit_service import generate_outfit_response
from app.services.color_service import generate_color_match_response
from app.services.recommendation_service import generate_recommendation_response
from app.api.v1.routes.chat import chat
from app.api.v1.routes.outfit import outfit
from app.api.v1.routes.color import color_match
from app.api.v1.routes.recommendation import recommendation
from app.api.v1.routes.health import health_check


class TestAIService(unittest.IsolatedAsyncioTestCase):

    async def test_greeting_detection_returns_greeting(self):
        res = await generate_ai_response("hello")
        self.assertIsInstance(res, str)
        self.assertTrue(len(res) > 0)
        self.assertNotIn("unavailable", res.lower())

    @patch("app.services.ai_service.validate_fashion_prompt", return_value=False)
    async def test_domain_guard_rejection(self, mock_guard):
        res = await generate_ai_response("what is quantum physics?")
        self.assertIsInstance(res, str)
        self.assertIn("specialize in fashion", res)

    @patch("app.services.ai_service.validate_fashion_prompt", return_value=True)
    async def test_successful_aws_ai_response(self, mock_guard):
        mock_response_data = {
            "id": "chatcmpl-test",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": "A white oversized t-shirt pairs great with black cargos and sneakers."
                    },
                    "finish_reason": "stop"
                }
            ]
        }

        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = mock_response_data
        mock_resp.raise_for_status = MagicMock()

        with patch("httpx.AsyncClient.post", new_callable=AsyncMock) as mock_post:
            mock_post.return_value = mock_resp

            res = await generate_ai_response("recommend a casual outfit")
            self.assertEqual(res, "A white oversized t-shirt pairs great with black cargos and sneakers.")
            
            # Verify request payload & endpoint
            mock_post.assert_called_once()
            call_args, call_kwargs = mock_post.call_args
            self.assertTrue(call_args[0].endswith("/v1/chat/completions"))
            self.assertIn("json", call_kwargs)
            self.assertEqual(call_kwargs["json"]["model"], "local-model")
            self.assertEqual(len(call_kwargs["json"]["messages"]), 2)
            self.assertEqual(call_kwargs["json"]["messages"][0]["role"], "system")
            self.assertEqual(call_kwargs["json"]["messages"][1]["role"], "user")

    @patch("app.services.ai_service.validate_fashion_prompt", return_value=True)
    async def test_bearer_auth_header_when_api_key_configured(self, mock_guard):
        mock_response_data = {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "Great look."
                    }
                }
            ]
        }
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = mock_response_data
        mock_resp.raise_for_status = MagicMock()

        with patch.object(settings, "AWS_AI_API_KEY", "test-secret-key"):
            with patch("httpx.AsyncClient.post", new_callable=AsyncMock) as mock_post:
                mock_post.return_value = mock_resp

                res = await generate_ai_response("Recommend a stylish streetwear outfit for college")
                self.assertEqual(res, "Great look.")
                headers = mock_post.call_args.kwargs["headers"]
                self.assertEqual(headers["Authorization"], "Bearer test-secret-key")

    @patch("app.services.ai_service.validate_fashion_prompt", return_value=True)
    async def test_bearer_auth_header_absent_when_none(self, mock_guard):
        mock_response_data = {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "Great look."
                    }
                }
            ]
        }
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = mock_response_data
        mock_resp.raise_for_status = MagicMock()

        with patch.object(settings, "AWS_AI_API_KEY", None):
            with patch("httpx.AsyncClient.post", new_callable=AsyncMock) as mock_post:
                mock_post.return_value = mock_resp

                res = await generate_ai_response("Recommend a stylish streetwear outfit for college")
                self.assertEqual(res, "Great look.")
                headers = mock_post.call_args.kwargs["headers"]
                self.assertNotIn("Authorization", headers)

    @patch("app.services.ai_service.validate_fashion_prompt", return_value=True)
    async def test_aws_ai_timeout_fallback(self, mock_guard):
        with patch("httpx.AsyncClient.post", new_callable=AsyncMock) as mock_post:
            mock_post.side_effect = httpx.TimeoutException("Connection timed out")

            res = await generate_ai_response("recommend a streetwear outfit")
            self.assertIn("high latency", res)

    @patch("app.services.ai_service.validate_fashion_prompt", return_value=True)
    async def test_aws_ai_http_500_error_fallback(self, mock_guard):
        mock_resp = MagicMock()
        mock_resp.status_code = 500

        with patch("httpx.AsyncClient.post", new_callable=AsyncMock) as mock_post:
            mock_post.side_effect = httpx.HTTPStatusError("Internal Server Error", request=MagicMock(), response=mock_resp)

            res = await generate_ai_response("recommend a streetwear outfit")
            self.assertIn("currently unavailable", res)

    @patch("app.services.ai_service.validate_fashion_prompt", return_value=True)
    async def test_aws_ai_http_401_error_fallback(self, mock_guard):
        mock_resp = MagicMock()
        mock_resp.status_code = 401

        with patch("httpx.AsyncClient.post", new_callable=AsyncMock) as mock_post:
            mock_post.side_effect = httpx.HTTPStatusError("Unauthorized", request=MagicMock(), response=mock_resp)

            res = await generate_ai_response("recommend a streetwear outfit")
            self.assertIn("currently unavailable", res)

    @patch("app.services.ai_service.validate_fashion_prompt", return_value=True)
    async def test_aws_ai_connection_error_fallback(self, mock_guard):
        with patch("httpx.AsyncClient.post", new_callable=AsyncMock) as mock_post:
            mock_post.side_effect = httpx.ConnectError("Connection refused")

            res = await generate_ai_response("recommend a streetwear outfit")
            self.assertIn("currently unavailable", res)

    @patch("app.services.ai_service.validate_fashion_prompt", return_value=True)
    async def test_aws_ai_malformed_response_fallback(self, mock_guard):
        mock_resp = MagicMock()
        mock_resp.json.return_value = {"choices": []}
        mock_resp.raise_for_status = MagicMock()

        with patch("httpx.AsyncClient.post", new_callable=AsyncMock) as mock_post:
            mock_post.return_value = mock_resp

            res = await generate_ai_response("recommend a streetwear outfit")
            self.assertIn("couldn't generate a fashion recommendation", res)


class TestServicesAsyncPipeline(unittest.IsolatedAsyncioTestCase):

    @patch("app.services.assistant_service.generate_ai_response", new_callable=AsyncMock)
    @patch("app.services.assistant_service.search_products_from_keywords", return_value=[{"name": "Black Cargo", "semanticScore": 0.85}])
    async def test_generate_assistant_response(self, mock_search, mock_ai):
        mock_ai.return_value = "Oversized hoodie with cargo pants."

        result = await generate_assistant_response("I need an outfit")
        self.assertIsInstance(result, dict)
        self.assertEqual(result["response"], "Oversized hoodie with cargo pants.")
        self.assertEqual(len(result["products"]), 1)
        self.assertEqual(result["products"][0]["name"], "Black Cargo")

    @patch("app.services.chat_service.validate_fashion_prompt", return_value=True)
    @patch("app.services.chat_service.retrieve_context", return_value="Fashion Context")
    @patch("app.services.chat_service.generate_assistant_response", new_callable=AsyncMock)
    async def test_generate_chat_response(self, mock_assist, mock_rag, mock_guard):
        mock_assist.return_value = {"response": "Chat AI response", "products": []}

        res = await generate_chat_response("Recommend streetwear")
        self.assertEqual(res["response"], "Chat AI response")

    @patch("app.services.outfit_service.validate_fashion_prompt", return_value=True)
    @patch("app.services.outfit_service.retrieve_context", return_value="Outfit Context")
    @patch("app.services.outfit_service.generate_assistant_response", new_callable=AsyncMock)
    async def test_generate_outfit_response(self, mock_assist, mock_rag, mock_guard):
        mock_assist.return_value = {"response": "Outfit AI response", "products": []}

        res = await generate_outfit_response("Outfit for party")
        self.assertEqual(res["response"], "Outfit AI response")

    @patch("app.services.color_service.validate_fashion_prompt", return_value=True)
    @patch("app.services.color_service.retrieve_context", return_value="Color Context")
    @patch("app.services.color_service.generate_assistant_response", new_callable=AsyncMock)
    async def test_generate_color_match_response(self, mock_assist, mock_rag, mock_guard):
        mock_assist.return_value = {"response": "Color AI response", "products": []}

        res = await generate_color_match_response("What matches beige?")
        self.assertEqual(res["response"], "Color AI response")

    @patch("app.services.recommendation_service.validate_fashion_prompt", return_value=True)
    @patch("app.services.recommendation_service.retrieve_context", return_value="Rec Context")
    @patch("app.services.recommendation_service.generate_assistant_response", new_callable=AsyncMock)
    async def test_generate_recommendation_response(self, mock_assist, mock_rag, mock_guard):
        mock_assist.return_value = {"response": "Rec AI response", "products": []}

        res = await generate_recommendation_response("Recommend college wear")
        self.assertEqual(res["response"], "Rec AI response")


class TestRouteHandlers(unittest.IsolatedAsyncioTestCase):

    @patch("app.api.v1.routes.chat.save_message", new_callable=AsyncMock)
    @patch("app.api.v1.routes.chat.generate_chat_response", new_callable=AsyncMock)
    async def test_chat_route_success(self, mock_gen, mock_save):
        mock_gen.return_value = {"response": "Test chat answer", "products": []}

        req = ChatRequest(userId="user123", conversationId="conv123", prompt="Casual outfit")
        resp = await chat(req)

        self.assertTrue(resp["success"])
        self.assertEqual(resp["route"], "/api/v1/chat/")
        self.assertEqual(resp["data"]["response"], "Test chat answer")
        self.assertEqual(resp["data"]["conversationId"], "conv123")
        self.assertEqual(mock_save.call_count, 2)  # user + assistant

    @patch("app.api.v1.routes.chat.save_message", new_callable=AsyncMock)
    @patch("app.api.v1.routes.chat.generate_chat_response", new_callable=AsyncMock)
    async def test_chat_route_error_handling(self, mock_gen, mock_save):
        mock_gen.side_effect = RuntimeError("Generation failed")

        req = ChatRequest(userId="user123", conversationId="conv123", prompt="Casual outfit")
        resp = await chat(req)

        self.assertFalse(resp["success"])
        self.assertEqual(resp["route"], "/api/v1/chat/")
        self.assertIn("Generation failed", resp["message"])

    @patch("app.api.v1.routes.outfit.save_message", new_callable=AsyncMock)
    @patch("app.api.v1.routes.outfit.generate_outfit_response", new_callable=AsyncMock)
    async def test_outfit_route_success(self, mock_gen, mock_save):
        mock_gen.return_value = {"response": "Test outfit answer", "products": []}

        req = PromptRequest(userId="user123", conversationId="conv123", prompt="Party fit")
        resp = await outfit(req)

        self.assertTrue(resp["success"])
        self.assertEqual(resp["route"], "/api/v1/outfit/")
        self.assertEqual(resp["data"]["response"], "Test outfit answer")
        self.assertEqual(mock_save.call_count, 2)

    @patch("app.api.v1.routes.color.save_message", new_callable=AsyncMock)
    @patch("app.api.v1.routes.color.generate_color_match_response", new_callable=AsyncMock)
    async def test_color_match_route_success(self, mock_gen, mock_save):
        mock_gen.return_value = {"response": "Test color match answer", "products": []}

        req = PromptRequest(userId="user123", conversationId="conv123", prompt="What goes with green?")
        resp = await color_match(req)

        self.assertTrue(resp["success"])
        self.assertEqual(resp["route"], "/api/v1/color-match/")
        self.assertEqual(resp["data"]["response"], "Test color match answer")
        self.assertEqual(mock_save.call_count, 2)

    @patch("app.api.v1.routes.recommendation.save_message", new_callable=AsyncMock)
    @patch("app.api.v1.routes.recommendation.generate_recommendation_response", new_callable=AsyncMock)
    async def test_recommendation_route_success(self, mock_gen, mock_save):
        mock_gen.return_value = {"response": "Test recommendation answer", "products": []}

        req = PromptRequest(userId="user123", conversationId="conv123", prompt="Recommend winter jackets")
        resp = await recommendation(req)

        self.assertTrue(resp["success"])
        self.assertEqual(resp["route"], "/api/v1/recommendation/")
        self.assertEqual(resp["data"]["response"], "Test recommendation answer")
        self.assertEqual(mock_save.call_count, 2)

    def test_health_route(self):
        resp = health_check()
        self.assertTrue(resp["success"])
        self.assertEqual(resp["route"], "/api/v1/health/")
        self.assertEqual(resp["data"]["status"], "healthy")


if __name__ == "__main__":
    unittest.main()
