from fastapi import APIRouter, Depends

from app.api.v1.routes._shared import execute_v1_prompt_route
from app.core.auth import AuthenticatedCustomer, get_optional_customer
from app.core.rate_limit import enforce_rate_limit
from app.schemas.common import PromptRequest
from app.services.message_service import save_message
from app.services.outfit_service import generate_outfit_response

router = APIRouter(
    prefix="/outfit",
    tags=["Outfit"],
)


@router.post("", dependencies=[Depends(enforce_rate_limit)])
async def outfit(
    data: PromptRequest,
    customer: AuthenticatedCustomer | None = Depends(get_optional_customer),
):
    return await execute_v1_prompt_route(
        data=data,
        customer=customer,
        route_label="/api/v1/outfit/",
        success_message="Outfit generated successfully",
        generator_fn=generate_outfit_response,
        save_fn=save_message,
    )
