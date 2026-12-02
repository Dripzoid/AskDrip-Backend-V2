from fastapi import APIRouter, Depends

from app.api.v1.routes._shared import execute_v1_prompt_route
from app.core.auth import AuthenticatedCustomer, get_optional_customer
from app.core.rate_limit import enforce_rate_limit
from app.schemas.common import PromptRequest
from app.services.color_service import generate_color_match_response
from app.services.message_service import save_message

router = APIRouter(
    prefix="/color-match",
    tags=["Color Match"],
)


@router.post("", dependencies=[Depends(enforce_rate_limit)])
async def color_match(
    data: PromptRequest,
    customer: AuthenticatedCustomer | None = Depends(get_optional_customer),
):
    return await execute_v1_prompt_route(
        data=data,
        customer=customer,
        route_label="/api/v1/color-match/",
        success_message="Color match generated successfully",
        generator_fn=generate_color_match_response,
        save_fn=save_message,
    )
