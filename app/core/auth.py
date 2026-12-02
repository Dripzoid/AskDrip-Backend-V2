import base64
import hashlib
import hmac
import json
import logging
import time
from typing import Literal

from fastapi import HTTPException, Request, status
from pydantic import BaseModel

from app.core.config import settings

logger = logging.getLogger(__name__)


class AuthenticatedCustomer(BaseModel):
    """Verified customer identity derived strictly from a validated JWT."""

    user_id: str
    email: str | None = None
    is_admin: bool = False
    session_id: str | None = None
    raw_token: str = ""
    auth_method: Literal["jwt_bearer", "jwt_cookie"] = "jwt_bearer"


def _b64url_decode(segment: str) -> bytes:
    padding = "=" * (-len(segment) % 4)
    return base64.urlsafe_b64decode((segment + padding).encode("ascii"))


def verify_hs256_jwt(token: str, secret: str) -> dict:
    """
    Verify an HS256 JWT matching Dripzoid's jsonwebtoken signature format.
    Rejects non-HS256 algorithms, invalid signatures, and expired tokens.
    """
    if not token or not secret:
        raise ValueError("Missing token or JWT verification secret")

    parts = token.split(".")
    if len(parts) != 3:
        raise ValueError("Malformed JWT structure")

    header_b64, payload_b64, sig_b64 = parts
    try:
        header = json.loads(_b64url_decode(header_b64).decode("utf-8"))
        payload = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
        signature = _b64url_decode(sig_b64)
    except Exception as exc:
        raise ValueError("Invalid JWT encoding") from exc

    if not isinstance(header, dict) or header.get("alg") != "HS256":
        raise ValueError("Unsupported JWT algorithm")
    if not isinstance(payload, dict):
        raise ValueError("Invalid JWT payload")

    signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
    expected_sig = hmac.new(
        secret.encode("utf-8"),
        signing_input,
        hashlib.sha256,
    ).digest()

    if not hmac.compare_digest(signature, expected_sig):
        raise ValueError("Invalid JWT signature")

    now = time.time()
    exp = payload.get("exp")
    if exp is not None:
        if not isinstance(exp, (int, float)) or now >= float(exp):
            raise ValueError("Token expired")

    nbf = payload.get("nbf")
    if nbf is not None:
        if not isinstance(nbf, (int, float)) or now < float(nbf):
            raise ValueError("Token not yet valid")

    user_id = payload.get("id") or payload.get("sub")
    if not user_id or not isinstance(user_id, str) or not user_id.strip():
        raise ValueError("Token missing customer identity")

    return payload


def extract_token_from_request(request: Request) -> tuple[str | None, Literal["jwt_bearer", "jwt_cookie"] | None]:
    """Extract JWT solely from Authorization Bearer header or HttpOnly cookie."""
    auth_header = request.headers.get("authorization") or request.headers.get("Authorization")
    if auth_header:
        parts = auth_header.strip().split(" ", 1)
        if len(parts) == 2 and parts[0].lower() == "bearer" and parts[1].strip():
            return parts[1].strip(), "jwt_bearer"
        raise ValueError("Malformed Authorization header")

    cookie_token = request.cookies.get("token")
    if cookie_token and cookie_token.strip():
        return cookie_token.strip(), "jwt_cookie"

    return None, None


def verify_customer_request(request: Request, *, required: bool) -> AuthenticatedCustomer | None:
    """
    Resolve verified customer identity from the request.
    Never inspects request JSON body fields like userId.
    """
    try:
        token, method = extract_token_from_request(request)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=str(exc),
        ) from exc

    if not token:
        if required:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Authentication required. Provide a valid Bearer token or session cookie.",
            )
        return None

    jwt_secret = settings.JWT_SECRET
    if not jwt_secret:
        logger.warning("Customer JWT presented but JWT_SECRET is not configured")
        if required:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Customer authentication verification is not configured on this server.",
            )
        return None

    try:
        payload = verify_hs256_jwt(token, jwt_secret)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=f"Invalid or expired authentication token: {exc}",
        ) from exc

    user_id = str(payload.get("id") or payload.get("sub")).strip()
    return AuthenticatedCustomer(
        user_id=user_id,
        email=payload.get("email"),
        is_admin=bool(payload.get("isAdmin", False)),
        session_id=payload.get("sessionId"),
        raw_token=token,
        auth_method=method or "jwt_bearer",
    )


async def get_optional_customer(request: Request) -> AuthenticatedCustomer | None:
    """Allow guest catalog discovery if no token is present, but reject invalid tokens."""
    return verify_customer_request(request, required=False)


async def require_authenticated_customer(request: Request) -> AuthenticatedCustomer:
    """Enforce verified customer JWT authentication."""
    customer = verify_customer_request(request, required=True)
    assert customer is not None
    return customer
