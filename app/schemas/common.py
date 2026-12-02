from typing import Any, Optional
from pydantic import BaseModel, Field, field_validator

from app.core.config import settings


class ApiResponse(BaseModel):
    success: bool
    message: str
    route: Optional[str] = None
    response_time: Optional[str] = None
    data: Optional[Any] = None


class PromptRequest(BaseModel):
    userId: str = Field(..., min_length=1, max_length=128)
    conversationId: str = Field(..., min_length=1, max_length=128)
    prompt: str = Field(..., min_length=1, max_length=settings.MAX_PROMPT_LENGTH)

    @field_validator("userId", "conversationId", "prompt")
    @classmethod
    def strip_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field cannot be blank or whitespace only.")
        return cleaned


class HealthResponse(BaseModel):
    status: str
    app_name: str
    version: str
