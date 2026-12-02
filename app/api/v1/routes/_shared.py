import logging
from time import time
from typing import Awaitable, Callable

from fastapi import HTTPException, status

from app.core.auth import AuthenticatedCustomer
from app.core.config import settings
from app.core.logging import redact_sensitive
from app.utils.response import error_response, success_response

logger = logging.getLogger(__name__)


async def execute_v1_prompt_route(
    *,
    data,
    customer: AuthenticatedCustomer | None,
    route_label: str,
    success_message: str,
    generator_fn: Callable[[str], Awaitable[dict]],
    save_fn: Callable[..., Awaitable],
):
    start_time = time()
    verified_customer = customer if isinstance(customer, AuthenticatedCustomer) else None

    if verified_customer is not None:
        if data.userId != verified_customer.user_id:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Authenticated user does not match requested userId.",
            )
        effective_user_id = verified_customer.user_id
    else:
        if settings.is_production() or settings.JWT_SECRET:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Authentication required.",
            )
        effective_user_id = data.userId

    try:
        await save_fn(
            user_id=effective_user_id,
            conversation_id=data.conversationId,
            role="user",
            content=data.prompt,
        )

        result = await generator_fn(data.prompt)

        if not result.get("is_fallback"):
            await save_fn(
                user_id=effective_user_id,
                conversation_id=data.conversationId,
                role="assistant",
                content=result["response"],
            )

        return success_response(
            message=success_message,
            route=route_label,
            start_time=start_time,
            data={
                "conversationId": data.conversationId,
                "prompt": data.prompt,
                "response": result["response"],
                "products": result["products"],
            },
        )
    except HTTPException:
        raise
    except Exception as exc:
        logger.error("V1 route error route=%s error=%s", route_label, type(exc).__name__)
        safe_message = (
            "An internal error occurred while processing your request."
            if settings.is_production()
            else redact_sensitive(str(exc))
        )
        return error_response(
            message=safe_message,
            route=route_label,
        )
