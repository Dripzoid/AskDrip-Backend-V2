from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

ProjectionAudience = Literal["llm", "frontend"]
DomainKind = Literal[
    "product_search",
    "product_details",
    "cart",
    "wishlist",
    "order_history",
    "order_details",
    "shipment_tracking",
]


class RefinementError(Exception):
    """Raised when upstream data fails strict normalization or refinement validation."""

    def __init__(self, message: str, *, error_code: str = "refinement_error", field: str | None = None) -> None:
        super().__init__(message)
        self.error_code = error_code
        self.field = field


class ValidationIssue(BaseModel):
    model_config = ConfigDict(frozen=True)

    field: str
    code: str
    message: str


class ValidationOutcome(BaseModel):
    model_config = ConfigDict(frozen=True)

    valid: bool
    issues: list[ValidationIssue] = Field(default_factory=list)
    sanitized: Any | None = None


class RefinedRecord(BaseModel):
    """Explicit separation between immutable raw snapshot and refined projection payload."""

    model_config = ConfigDict(frozen=True)

    domain: DomainKind
    record_id: str | None = None
    raw_snapshot: dict[str, Any]
    refined_data: dict[str, Any]
    dropped_fields: list[str] = Field(default_factory=list)
    redacted_fields: list[str] = Field(default_factory=list)
    critical: bool = False


class ProjectionResult(BaseModel):
    """Outcome of projecting one record for a specific audience ('llm' vs 'frontend')."""

    model_config = ConfigDict(frozen=True)

    domain: DomainKind
    audience: ProjectionAudience
    data: dict[str, Any]
    preserved_fields: list[str] = Field(default_factory=list)
    excluded_fields: list[str] = Field(default_factory=list)
    redacted_fields: list[str] = Field(default_factory=list)
    critical_fields: list[str] = Field(default_factory=list)


class RefinedCollectionProjection(BaseModel):
    """Bounded projection of a collection of records for one target audience."""

    model_config = ConfigDict(frozen=True)

    domain: DomainKind
    audience: ProjectionAudience
    items: list[dict[str, Any]] = Field(default_factory=list)
    total_input_count: int
    included_count: int
    truncated_count: int
    policy_max_items: int


class ToolProjectionOutcome(BaseModel):
    """Unified Phase 2 tool projection result with non-PII size and estimate metadata."""

    model_config = ConfigDict(frozen=True)

    tool_name: str
    domain: str
    audience: ProjectionAudience
    data: dict[str, Any]
    raw_bytes: int
    refined_bytes: int
    estimated_tokens: int
    duration_ms: float
    included_count: int
    omitted_count: int
    truncated_count: int
    omitted_record_ids: list[str] = Field(default_factory=list)
    budget_exceeded_by_critical_only: bool = False
    is_estimate: Literal[True] = True
