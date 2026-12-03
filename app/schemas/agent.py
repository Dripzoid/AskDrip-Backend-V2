import re
from typing import Any, Literal
from pydantic import BaseModel, Field, field_validator, model_validator

from app.core.config import settings

_SAFE_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,128}$")


def _validate_safe_id(value: str) -> str:
    cleaned = value.strip()
    if not _SAFE_ID_PATTERN.match(cleaned):
        raise ValueError("Identifier contains invalid characters.")
    return cleaned


# =====================================================
# AGENT REST API REQUEST / RESPONSE SCHEMAS
# =====================================================


class AgentChatRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=settings.MAX_PROMPT_LENGTH)
    conversation_id: str | None = Field(default=None, min_length=1, max_length=128)
    title: str | None = Field(default=None, max_length=120)

    @field_validator("prompt")
    @classmethod
    def validate_prompt(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Prompt cannot be blank.")
        return cleaned

    @field_validator("conversation_id")
    @classmethod
    def validate_conv_id(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None


class AgentConfirmRequest(BaseModel):
    confirmation_id: str = Field(..., min_length=8, max_length=128)
    conversation_id: str = Field(..., min_length=1, max_length=128)

    @field_validator("confirmation_id")
    @classmethod
    def validate_confirmation_id(cls, value: str) -> str:
        cleaned = value.strip()
        if len(cleaned) < 8:
            raise ValueError("Invalid confirmation_id.")
        return cleaned

    @field_validator("conversation_id")
    @classmethod
    def validate_conversation_id(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("conversation_id cannot be blank.")
        return cleaned


class AgentCancelRequest(BaseModel):
    confirmation_id: str = Field(..., min_length=8, max_length=128)
    conversation_id: str = Field(..., min_length=1, max_length=128)

    @field_validator("confirmation_id")
    @classmethod
    def validate_confirmation_id(cls, value: str) -> str:
        cleaned = value.strip()
        if len(cleaned) < 8:
            raise ValueError("Invalid confirmation_id.")
        return cleaned

    @field_validator("conversation_id")
    @classmethod
    def validate_conversation_id(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("conversation_id cannot be blank.")
        return cleaned


class PendingConfirmationView(BaseModel):
    confirmation_id: str
    conversation_id: str
    tool_name: str
    action_summary: str
    arguments: dict[str, Any]
    expected_price: float | None = None
    available_stock: int | None = None
    expires_at: float
    status: Literal["pending", "executing", "executed", "cancelled", "expired"]


class ToolExecutionSummary(BaseModel):
    tool_name: str
    status: Literal["success", "confirmation_required", "blocked", "unavailable", "error"]
    summary: str
    data: dict[str, Any] | list[Any] | None = None


class AgentChatResponse(BaseModel):
    success: bool = True
    conversation_id: str | None = None
    response: str
    intent: str
    authenticated: bool
    products: list[dict[str, Any]] = Field(default_factory=list)
    tool_results: list[ToolExecutionSummary] = Field(default_factory=list)
    pending_confirmation: PendingConfirmationView | None = None
    checkout_handoff_url: str | None = None
    error: str | None = None


class AgentActionResponse(BaseModel):
    success: bool
    confirmation_id: str
    conversation_id: str
    status: str
    message: str
    result: dict[str, Any] | None = None
    checkout_handoff_url: str | None = None
    pending_confirmation: PendingConfirmationView | None = None


class AgentStatusResponse(BaseModel):
    success: bool = True
    service: str
    version: str
    groq_configured: bool
    groq_model: str
    jwt_auth_configured: bool
    dripzoid_internal_key_configured: bool
    registered_tools: list[str]
    confirmation_required_tools: list[str]
    customer_auth_required_tools: list[str]
    max_tool_iterations: int
    confirmation_ttl_seconds: int


# =====================================================
# TOOL ARGUMENT SCHEMAS (STRICT PYDANTIC VALIDATION)
# =====================================================


class SearchProductsArgs(BaseModel):
    query: str = Field(..., min_length=1, max_length=200)
    category: str | None = Field(default=None, max_length=60)
    min_price: float | None = Field(default=None, ge=0)
    max_price: float | None = Field(default=None, ge=0)
    color: str | None = Field(default=None, max_length=40)
    size: str | None = Field(default=None, max_length=20)
    in_stock_only: bool = Field(default=True)
    limit: int = Field(default=6, ge=1, le=20)

    @model_validator(mode="after")
    def validate_price_range(self):
        if self.min_price is not None and self.max_price is not None and self.min_price > self.max_price:
            raise ValueError("min_price cannot exceed max_price.")
        return self


class GetProductDetailsArgs(BaseModel):
    product_id: str = Field(..., min_length=1, max_length=128)

    @field_validator("product_id")
    @classmethod
    def check_id(cls, value: str) -> str:
        return _validate_safe_id(value)


class GetFashionRecommendationsArgs(BaseModel):
    query: str = Field(..., min_length=1, max_length=250)
    occasion: str | None = Field(default=None, max_length=60)
    season: str | None = Field(default=None, max_length=40)
    color: str | None = Field(default=None, max_length=40)
    limit: int = Field(default=6, ge=1, le=12)


class ViewCartArgs(BaseModel):
    pass


class AddToCartArgs(BaseModel):
    product_id: str = Field(..., min_length=1, max_length=128)
    quantity: int = Field(default=1, ge=1, le=20)
    selected_size: str | None = Field(default=None, max_length=20)
    selected_color: str | None = Field(default=None, max_length=40)

    @field_validator("product_id")
    @classmethod
    def check_id(cls, value: str) -> str:
        return _validate_safe_id(value)

    @field_validator("selected_size", "selected_color")
    @classmethod
    def normalize_optional_variant(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None


class UpdateCartArgs(BaseModel):
    cart_id: str = Field(..., min_length=1, max_length=128)
    quantity: int = Field(..., ge=1, le=20)

    @field_validator("cart_id")
    @classmethod
    def check_id(cls, value: str) -> str:
        return _validate_safe_id(value)


class RemoveFromCartArgs(BaseModel):
    cart_id: str = Field(..., min_length=1, max_length=128)

    @field_validator("cart_id")
    @classmethod
    def check_id(cls, value: str) -> str:
        return _validate_safe_id(value)


class ViewWishlistArgs(BaseModel):
    pass


class AddToWishlistArgs(BaseModel):
    product_id: str = Field(..., min_length=1, max_length=128)

    @field_validator("product_id")
    @classmethod
    def check_id(cls, value: str) -> str:
        return _validate_safe_id(value)


class RemoveFromWishlistArgs(BaseModel):
    product_id: str = Field(..., min_length=1, max_length=128)

    @field_validator("product_id")
    @classmethod
    def check_id(cls, value: str) -> str:
        return _validate_safe_id(value)


class GetOrderHistoryArgs(BaseModel):
    page: int = Field(default=1, ge=1, le=20)
    limit: int = Field(default=5, ge=1, le=20)
    status: str | None = Field(default=None, max_length=40)


def _validate_order_reference(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = value.strip()
    if not cleaned:
        raise ValueError("Order identifier cannot be blank.")
    if cleaned.lower() in {"latest", "latest_order", "most_recent", "recent"}:
        return "latest"
    return _validate_safe_id(cleaned)


class GetOrderDetailsArgs(BaseModel):
    order_id_or_number: str | None = Field(default=None, max_length=128)

    @field_validator("order_id_or_number")
    @classmethod
    def check_id(cls, value: str | None) -> str | None:
        return _validate_order_reference(value)


class GetOrderStatusArgs(BaseModel):
    order_id_or_number: str | None = Field(default=None, max_length=128)

    @field_validator("order_id_or_number")
    @classmethod
    def check_id(cls, value: str | None) -> str | None:
        return _validate_order_reference(value)


class TrackOrderArgs(BaseModel):
    order_id_or_number: str | None = Field(default=None, max_length=128)

    @field_validator("order_id_or_number")
    @classmethod
    def check_id(cls, value: str | None) -> str | None:
        return _validate_order_reference(value)


class RequestCheckoutHandoffArgs(BaseModel):
    note: str | None = Field(default=None, max_length=200)
