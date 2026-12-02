import inspect
import logging
import httpx

from app.core.config import settings
from app.services.guard_service import validate_fashion_prompt
from app.services.greeting_service import (
    is_greeting,
    get_greeting_response,
)

logger = logging.getLogger(__name__)

_FALLBACK_PREFIXES = (
    "Sorry, AskDrip AI is currently",
    "Sorry, I couldn't generate a fashion recommendation",
)


def is_ai_fallback_response(text: str) -> bool:
    """Identify sanitized error fallbacks so routes do not persist them as chat replies."""
    stripped = (text or "").strip()
    return any(stripped.startswith(prefix) for prefix in _FALLBACK_PREFIXES)


async def _maybe_await(value):
    if inspect.isawaitable(value):
        return await value
    return value


async def generate_ai_response(
    prompt: str,
    *,
    skip_guards: bool = False,
) -> str:
    """
    Generate an AI response using the configured OpenAI-compatible
    chat completions endpoint (V1 AWS AI legacy endpoint).
    """
    original_prompt = prompt.strip()

    if not skip_guards:
        if is_greeting(original_prompt):
            return get_greeting_response()

        is_valid = await _maybe_await(validate_fashion_prompt(original_prompt))
        if not is_valid:
            return (
                "I specialize in fashion, "
                "streetwear, styling, outfits, "
                "and Dripzoid products. "
                "Try asking me for outfit "
                "recommendations or fashion advice."
            )

    base_url = settings.AWS_AI_BASE_URL.rstrip("/")
    url = f"{base_url}/v1/chat/completions"

    headers = {
        "Content-Type": "application/json"
    }
    if settings.AWS_AI_API_KEY:
        headers["Authorization"] = f"Bearer {settings.AWS_AI_API_KEY}"

    payload = {
        "model": settings.AWS_AI_MODEL_NAME,
        "messages": [
            {
                "role": "system",
                "content": "You are AskDrip, the official AI fashion assistant of Dripzoid.",
            },
            {
                "role": "user",
                "content": original_prompt,
            },
        ],
        "temperature": settings.TEMPERATURE,
        "max_tokens": settings.MAX_NEW_TOKENS,
        "top_p": settings.TOP_P,
    }

    timeout_config = httpx.Timeout(
        timeout=settings.AWS_AI_TIMEOUT,
        connect=10.0,
    )

    try:
        async with httpx.AsyncClient(timeout=timeout_config) as client:
            response = await client.post(
                url,
                json=payload,
                headers=headers,
            )
            response.raise_for_status()
            data = response.json()

        choices = data.get("choices", [])
        if not choices or not isinstance(choices, list):
            logger.warning("AWS AI response missing choices field")
            return "Sorry, I couldn't generate a fashion recommendation."

        first_choice = choices[0]
        if not isinstance(first_choice, dict):
            logger.warning("Malformed choice item in AWS AI response")
            return "Sorry, I couldn't generate a fashion recommendation."

        message_obj = first_choice.get("message", {})
        generated_text = message_obj.get("content", "")

        if not isinstance(generated_text, str) or not generated_text.strip():
            logger.warning("Empty content in AWS AI response")
            return "Sorry, I couldn't generate a fashion recommendation."

        return generated_text.strip()

    except httpx.TimeoutException:
        logger.error("AWS AI inference request timed out after %s seconds", settings.AWS_AI_TIMEOUT)
        return "Sorry, AskDrip AI is currently experiencing high latency. Please try again."

    except httpx.HTTPStatusError as exc:
        status_code = exc.response.status_code if exc.response is not None else "Unknown"
        logger.error("AWS AI inference returned HTTP error status: %s", status_code)
        return "Sorry, AskDrip AI is currently unavailable. Please try again."

    except httpx.RequestError as exc:
        logger.error("AWS AI connection error: %s", type(exc).__name__)
        return "Sorry, AskDrip AI is currently unavailable. Please try again."

    except Exception as exc:
        logger.error("Unexpected error during AI inference: %s", type(exc).__name__)
        return "Sorry, AskDrip AI is currently unavailable. Please try again."
