import copy
from dataclasses import dataclass
import hashlib
import json
import secrets
import time
from typing import Any, Literal

from app.core.config import settings
from app.schemas.agent import PendingConfirmationView


class ConfirmationError(Exception):
    """Base error for confirmation lifecycle violations."""

    def __init__(
        self,
        message: str,
        status_code: int = 400,
        error_code: str = "confirmation_error",
    ):
        super().__init__(message)
        self.status_code = status_code
        self.error_code = error_code


@dataclass
class PendingConfirmation:
    confirmation_id: str
    user_id: str
    conversation_id: str
    tool_name: str
    action_summary: str
    arguments: dict[str, Any]
    args_hash: str
    expected_price: float | None
    available_stock: int | None
    expires_at: float
    status: Literal["pending", "executing", "executed", "cancelled", "expired"] = "pending"

    def to_view(self) -> PendingConfirmationView:
        return PendingConfirmationView(
            confirmation_id=self.confirmation_id,
            conversation_id=self.conversation_id,
            tool_name=self.tool_name,
            action_summary=self.action_summary,
            arguments=self.arguments,
            expected_price=self.expected_price,
            available_stock=self.available_stock,
            expires_at=self.expires_at,
            status=self.status,
        )


def compute_args_hash(tool_name: str, arguments: dict[str, Any]) -> str:
    canonical = json.dumps({"tool": tool_name, "args": arguments}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class ConfirmationStore:
    """
    Server-side one-time confirmation store bound to (user_id, conversation_id, tool_name, args_hash).
    Note: Process-local in-memory store for single-worker Render deployments; use Redis for multi-worker setups.
    """

    def __init__(self) -> None:
        self._items: dict[str, PendingConfirmation] = {}

    def clear(self) -> None:
        self._items.clear()

    def _prune_expired(self) -> None:
        now = time.time()
        expired_ids = [
            cid for cid, item in self._items.items()
            if item.status == "pending" and now >= item.expires_at
        ]
        for cid in expired_ids:
            self._items[cid].status = "expired"

    def create(
        self,
        *,
        user_id: str,
        conversation_id: str,
        tool_name: str,
        action_summary: str,
        arguments: dict[str, Any],
        expected_price: float | None = None,
        available_stock: int | None = None,
        ttl_seconds: int | None = None,
    ) -> PendingConfirmation:
        self._prune_expired()
        ttl = ttl_seconds if ttl_seconds is not None else settings.AGENT_CONFIRMATION_TTL_SECONDS
        confirmation_id = f"cfm_{secrets.token_urlsafe(16)}"
        record = PendingConfirmation(
            confirmation_id=confirmation_id,
            user_id=user_id,
            conversation_id=conversation_id,
            tool_name=tool_name,
            action_summary=action_summary,
            arguments=copy.deepcopy(arguments),
            args_hash=compute_args_hash(tool_name, arguments),
            expected_price=expected_price,
            available_stock=available_stock,
            expires_at=time.time() + ttl,
            status="pending",
        )
        self._items[confirmation_id] = record
        return record

    def _validate_access(
        self,
        *,
        confirmation_id: str,
        user_id: str,
        conversation_id: str,
    ) -> PendingConfirmation:
        self._prune_expired()
        record = self._items.get(confirmation_id)
        if record is None:
            raise ConfirmationError(
                "Confirmation not found.",
                status_code=404,
                error_code="not_found",
            )

        if record.user_id != user_id:
            raise ConfirmationError(
                "Forbidden: confirmation belongs to another customer.",
                status_code=403,
                error_code="forbidden",
            )

        if record.conversation_id != conversation_id:
            raise ConfirmationError(
                "Confirmation does not match this conversation.",
                status_code=400,
                error_code="conversation_mismatch",
            )

        if record.args_hash != compute_args_hash(record.tool_name, record.arguments):
            raise ConfirmationError(
                "Confirmation payload integrity mismatch.",
                status_code=400,
                error_code="integrity_mismatch",
            )

        if record.status == "expired" or time.time() >= record.expires_at:
            record.status = "expired"
            raise ConfirmationError(
                "Confirmation has expired. Please request the action again.",
                status_code=410,
                error_code="expired",
            )

        if record.status == "cancelled":
            raise ConfirmationError(
                "Confirmation was already cancelled.",
                status_code=409,
                error_code="already_cancelled",
            )

        if record.status == "executed":
            raise ConfirmationError(
                "Confirmation was already executed (replay rejected).",
                status_code=409,
                error_code="already_executed",
            )

        if record.status == "executing":
            raise ConfirmationError(
                "Confirmation is already being executed.",
                status_code=409,
                error_code="in_progress",
            )

        return record

    def claim_for_execution(
        self,
        *,
        confirmation_id: str,
        user_id: str,
        conversation_id: str,
    ) -> PendingConfirmation:
        """Atomically mark pending confirmation as 'executing' to prevent duplicate execution."""
        record = self._validate_access(
            confirmation_id=confirmation_id,
            user_id=user_id,
            conversation_id=conversation_id,
        )
        record.status = "executing"
        return record

    def mark_executed(self, confirmation_id: str) -> None:
        if confirmation_id in self._items:
            self._items[confirmation_id].status = "executed"

    def invalidate(self, confirmation_id: str) -> None:
        if confirmation_id in self._items:
            self._items[confirmation_id].status = "expired"

    def cancel(
        self,
        *,
        confirmation_id: str,
        user_id: str,
        conversation_id: str,
    ) -> PendingConfirmation:
        record = self._validate_access(
            confirmation_id=confirmation_id,
            user_id=user_id,
            conversation_id=conversation_id,
        )
        record.status = "cancelled"
        return record


confirmation_store = ConfirmationStore()
