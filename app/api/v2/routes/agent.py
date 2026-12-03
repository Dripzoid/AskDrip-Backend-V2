import logging
import time

from fastapi import APIRouter, Depends, HTTPException

from app.agent.confirmations import ConfirmationError, confirmation_store
from app.agent.memory import conversation_item_context
from app.agent.metrics import RequestMetricsScope, record_confirmation_lifecycle_event
from app.agent.orchestrator import run_agent_chat
from app.agent.policy import (
    ALL_REGISTERED_TOOLS,
    CONFIRMATION_REQUIRED_TOOLS,
    CUSTOMER_AUTH_REQUIRED_TOOLS,
)
from app.agent.tools import execute_confirmed_action
from app.core.auth import (
    AuthenticatedCustomer,
    get_optional_customer,
    require_authenticated_customer,
)
from app.core.config import settings
from app.core.rate_limit import enforce_rate_limit
from app.integrations.dripzoid_client import (
    DripzoidAuthError,
    DripzoidClientError,
    DripzoidNotFoundError,
    DripzoidValidationError,
    dripzoid_client,
)
from app.schemas.agent import (
    AgentActionResponse,
    AgentCancelRequest,
    AgentChatRequest,
    AgentChatResponse,
    AgentConfirmRequest,
    AgentStatusResponse,
)

logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/agent",
    tags=["Agent V2"],
)


@router.get("/status", response_model=AgentStatusResponse)
def agent_status():
    return AgentStatusResponse(
        service=settings.APP_NAME,
        version=settings.APP_VERSION,
        groq_configured=bool(settings.GROQ_API_KEY),
        groq_model=settings.GROQ_MODEL,
        jwt_auth_configured=bool(settings.JWT_SECRET),
        dripzoid_internal_key_configured=bool(settings.DRIPZOID_INTERNAL_KEY),
        registered_tools=sorted(ALL_REGISTERED_TOOLS),
        confirmation_required_tools=sorted(CONFIRMATION_REQUIRED_TOOLS),
        customer_auth_required_tools=sorted(CUSTOMER_AUTH_REQUIRED_TOOLS),
        max_tool_iterations=settings.AGENT_MAX_TOOL_ITERATIONS,
        confirmation_ttl_seconds=settings.AGENT_CONFIRMATION_TTL_SECONDS,
    )


@router.post(
    "/chat",
    response_model=AgentChatResponse,
    dependencies=[Depends(enforce_rate_limit)],
)
async def agent_chat(
    data: AgentChatRequest,
    customer: AuthenticatedCustomer | None = Depends(get_optional_customer),
):
    with RequestMetricsScope():
        verified_customer = customer if isinstance(customer, AuthenticatedCustomer) else None
        return await run_agent_chat(
            prompt=data.prompt,
            customer=verified_customer,
            conversation_id=data.conversation_id,
            title=data.title,
        )


@router.post(
    "/confirm",
    response_model=AgentActionResponse,
    dependencies=[Depends(enforce_rate_limit)],
)
async def agent_confirm(
    data: AgentConfirmRequest,
    customer: AuthenticatedCustomer = Depends(require_authenticated_customer),
):
    t0 = time.perf_counter()
    try:
        record = confirmation_store.claim_for_execution(
            confirmation_id=data.confirmation_id,
            user_id=customer.user_id,
            conversation_id=data.conversation_id,
        )
    except ConfirmationError as exc:
        record_confirmation_lifecycle_event(
            action="confirm",
            outcome="expired" if exc.status_code == 410 else "rejected",
            reason_code=exc.error_code,
            http_status=exc.status_code,
            duration_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc

    try:
        outcome = await execute_confirmed_action(
            confirmation=record,
            customer=customer,
        )
        confirmation_store.mark_executed(record.confirmation_id)
        conversation_item_context.record_confirmation_state(
            customer.user_id,
            record.conversation_id,
            tool_name=record.tool_name,
            status="executed",
            summary=record.action_summary,
        )
        record_confirmation_lifecycle_event(
            action="confirm",
            outcome="executed",
            tool_name=record.tool_name,
            http_status=200,
            duration_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )
    except ConfirmationError as exc:
        confirmation_store.invalidate(record.confirmation_id)
        record_confirmation_lifecycle_event(
            action="confirm",
            outcome="expired" if exc.status_code == 410 else "rejected",
            tool_name=record.tool_name,
            reason_code=exc.error_code,
            http_status=exc.status_code,
            duration_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
    except DripzoidClientError as exc:
        confirmation_store.invalidate(record.confirmation_id)
        reason_code = (
            "auth_error"
            if isinstance(exc, DripzoidAuthError)
            else "not_found"
            if isinstance(exc, DripzoidNotFoundError)
            else "validation_error"
            if isinstance(exc, DripzoidValidationError)
            else "upstream_error"
        )
        record_confirmation_lifecycle_event(
            action="confirm",
            outcome="upstream_error" if exc.status_code >= 500 else "rejected",
            tool_name=record.tool_name,
            reason_code=reason_code,
            http_status=exc.status_code,
            duration_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
    except Exception as exc:
        confirmation_store.invalidate(record.confirmation_id)
        logger.error("Unexpected confirm error: %s", type(exc).__name__)
        record_confirmation_lifecycle_event(
            action="confirm",
            outcome="error",
            tool_name=record.tool_name,
            reason_code="unexpected_error",
            http_status=500,
            duration_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )
        raise HTTPException(
            status_code=500,
            detail="Failed to execute confirmed action safely.",
        ) from exc

    return AgentActionResponse(
        success=True,
        confirmation_id=record.confirmation_id,
        conversation_id=record.conversation_id,
        status="executed",
        message=f"Executed: {record.action_summary}",
        result=outcome.get("result") or outcome,
        checkout_handoff_url=outcome.get("checkout_handoff_url"),
    )


@router.post(
    "/cancel",
    response_model=AgentActionResponse,
    dependencies=[Depends(enforce_rate_limit)],
)
async def agent_cancel(
    data: AgentCancelRequest,
    customer: AuthenticatedCustomer = Depends(require_authenticated_customer),
):
    t0 = time.perf_counter()
    try:
        record = confirmation_store.cancel(
            confirmation_id=data.confirmation_id,
            user_id=customer.user_id,
            conversation_id=data.conversation_id,
        )
    except ConfirmationError as exc:
        record_confirmation_lifecycle_event(
            action="cancel",
            outcome="expired" if exc.status_code == 410 else "rejected",
            reason_code=exc.error_code,
            http_status=exc.status_code,
            duration_ms=round((time.perf_counter() - t0) * 1000.0, 3),
        )
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc

    conversation_item_context.record_confirmation_state(
        customer.user_id,
        record.conversation_id,
        tool_name=record.tool_name,
        status="cancelled",
        summary=record.action_summary,
    )
    record_confirmation_lifecycle_event(
        action="cancel",
        outcome="cancelled",
        tool_name=record.tool_name,
        http_status=200,
        duration_ms=round((time.perf_counter() - t0) * 1000.0, 3),
    )
    return AgentActionResponse(
        success=True,
        confirmation_id=record.confirmation_id,
        conversation_id=record.conversation_id,
        status="cancelled",
        message=f"Cancelled: {record.action_summary}",
    )


@router.get("/conversations", dependencies=[Depends(enforce_rate_limit)])
async def list_conversations(
    customer: AuthenticatedCustomer = Depends(require_authenticated_customer),
):
    try:
        conversations = await dripzoid_client.get_conversations(customer.raw_token)
        return {
            "success": True,
            "conversations": conversations,
        }
    except DripzoidClientError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc


@router.get(
    "/conversations/{conversation_id}",
    dependencies=[Depends(enforce_rate_limit)],
)
async def get_conversation(
    conversation_id: str,
    customer: AuthenticatedCustomer = Depends(require_authenticated_customer),
):
    try:
        messages = await dripzoid_client.get_conversation_messages(
            customer.raw_token,
            conversation_id=conversation_id,
        )
        return {
            "success": True,
            "conversation_id": conversation_id,
            "messages": messages,
        }
    except DripzoidClientError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
