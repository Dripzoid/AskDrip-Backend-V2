from fastapi import APIRouter, Depends

from app.api.v1.routes._shared import execute_v1_prompt_route
from app.core.auth import AuthenticatedCustomer, get_optional_customer
from app.core.rate_limit import enforce_rate_limit
from app.schemas.chat import ChatRequest
from app.services.chat_service import generate_chat_response
from app.services.message_service import save_message

router = APIRouter(
    prefix="/chat",
    tags=["Chat"],
)


@router.post("", dependencies=[Depends(enforce_rate_limit)])
async def chat(
    data: ChatRequest,
    customer: AuthenticatedCustomer | None = Depends(get_optional_customer),
):
    return await execute_v1_prompt_route(
        data=data,
        customer=customer,
        route_label="/api/v1/chat/",
        success_message="Response generated successfully",
        generator_fn=generate_chat_response,
        save_fn=save_message,
    )
