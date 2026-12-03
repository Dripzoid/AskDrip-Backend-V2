import logging
import time
from typing import Any

import httpx

from app.agent.metrics import current_metrics_ctx, extract_safe_token_usage
from app.core.config import settings

logger = logging.getLogger(__name__)


class GroqError(Exception):
    """Base error for Groq LLM integration."""

    def __init__(self, message: str, status_code: int = 502):
        super().__init__(message)
        self.status_code = status_code


class GroqConfigError(GroqError):
    """Raised when GROQ_API_KEY or model configuration is missing."""

    def __init__(self, message: str = "Groq AI service is not configured"):
        super().__init__(message, status_code=503)


class GroqRateLimitError(GroqError):
    """Raised when Groq responds with HTTP 429."""

    def __init__(self, message: str = "AI service is currently rate-limited. Please retry shortly."):
        super().__init__(message, status_code=429)


class GroqTimeoutError(GroqError):
    """Raised when Groq request exceeds timeout."""

    def __init__(self, message: str = "AI service timed out. Please try again."):
        super().__init__(message, status_code=504)


class GroqUpstreamError(GroqError):
    """Raised on Groq 5xx or network/malformed payload failures."""

    def __init__(self, message: str = "AI service is temporarily unavailable. Please try again."):
        super().__init__(message, status_code=502)


class GroqClient:
    """Pooled async OpenAI-compatible Groq chat completions + tool-calling client."""

    def __init__(self) -> None:
        self._client: httpx.AsyncClient | None = None

    def _endpoint(self) -> str:
        base = (settings.GROQ_BASE_URL or "https://api.groq.com/openai/v1").rstrip("/")
        return f"{base}/chat/completions"

    async def startup(self) -> None:
        if self._client is None or self._client.is_closed:
            timeout = httpx.Timeout(timeout=settings.GROQ_TIMEOUT, connect=5.0)
            limits = httpx.Limits(max_connections=30, max_keepalive_connections=15)
            self._client = httpx.AsyncClient(timeout=timeout, limits=limits)

    async def shutdown(self) -> None:
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()
            self._client = None

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            await self.startup()
        assert self._client is not None
        return self._client

    async def chat_completions(
        self,
        *,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str = "auto",
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> dict[str, Any]:
        started_at = time.perf_counter()
        http_status: int | None = None
        outcome = "error"
        error_type: str | None = None
        token_usage: dict[str, int] | None = None
        tool_names: list[str] | None = None

        try:
            api_key = settings.GROQ_API_KEY
            if not api_key:
                raise GroqConfigError("GROQ_API_KEY is not configured")

            payload: dict[str, Any] = {
                "model": settings.GROQ_MODEL,
                "messages": messages,
                "temperature": settings.TEMPERATURE if temperature is None else temperature,
                "max_tokens": max(settings.MAX_NEW_TOKENS, 512) if max_tokens is None else max_tokens,
                "top_p": settings.TOP_P,
            }
            if tools:
                payload["tools"] = tools
                payload["tool_choice"] = tool_choice

            headers = {
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            }

            client = await self._get_client()
            try:
                response = await client.post(self._endpoint(), json=payload, headers=headers)
            except httpx.TimeoutException as exc:
                logger.error("Groq request timed out after %ss", settings.GROQ_TIMEOUT)
                raise GroqTimeoutError() from exc
            except httpx.RequestError as exc:
                logger.error("Groq connection error: %s", type(exc).__name__)
                raise GroqUpstreamError() from exc

            http_status = response.status_code

            if response.status_code == 429:
                logger.warning("Groq rate limit exceeded (HTTP 429)")
                raise GroqRateLimitError()
            if response.status_code in (401, 403):
                logger.error("Groq authentication rejected (HTTP %s)", response.status_code)
                raise GroqConfigError("AI provider authentication failed")
            if response.status_code >= 400:
                logger.error("Groq returned HTTP %s", response.status_code)
                raise GroqUpstreamError()

            try:
                data = response.json()
            except Exception as exc:
                logger.error("Groq returned non-JSON payload")
                raise GroqUpstreamError() from exc

            choices = data.get("choices")
            if not isinstance(choices, list) or not choices:
                logger.error("Groq response missing choices")
                raise GroqUpstreamError()

            first_choice = choices[0]
            if not isinstance(first_choice, dict) or not isinstance(first_choice.get("message"), dict):
                logger.error("Groq response malformed choice message")
                raise GroqUpstreamError()

            token_usage = extract_safe_token_usage(data)
            raw_tool_calls = first_choice["message"].get("tool_calls")
            if isinstance(raw_tool_calls, list) and raw_tool_calls:
                tool_names = [
                    str((tc.get("function") or {}).get("name") or "unknown")
                    for tc in raw_tool_calls
                    if isinstance(tc, dict)
                ]
            outcome = "success"
            return data
        except Exception as exc:
            error_type = type(exc).__name__
            raise
        finally:
            metrics = current_metrics_ctx.get()
            if metrics is not None:
                metrics.record_groq_call(
                    duration_ms=round((time.perf_counter() - started_at) * 1000.0, 3),
                    http_status=http_status,
                    outcome=outcome,
                    error_type=error_type,
                    token_usage=token_usage,
                    tool_names=tool_names,
                )


groq_client = GroqClient()
