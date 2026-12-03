import copy
import json
import math
import re
from typing import Any
from urllib.parse import urlsplit

from app.data_refining.base import RefinementError

_WHITESPACE_RE = re.compile(r"\s+")
_ALLOWED_URL_SCHEMES = frozenset({"http", "https"})


def ensure_json_serializable(value: Any, *, field_name: str = "value", max_depth: int = 10) -> Any:
    """
    Validate that a value contains only JSON-safe primitives and bounded nested dicts/lists.
    Rejects booleans where prohibited only in typed helpers; rejects NaN/Inf, callables, sets,
    custom objects, and excessive nesting depth. Returns a detached deep copy.
    """
    return _clone_json_safe(value, field_name=field_name, depth=0, max_depth=max_depth)


def _clone_json_safe(value: Any, *, field_name: str, depth: int, max_depth: int) -> Any:
    if depth > max_depth:
        raise RefinementError(
            f"Nested structure for '{field_name}' exceeds maximum depth of {max_depth}.",
            error_code="max_depth_exceeded",
            field=field_name,
        )

    if value is None or isinstance(value, (bool, int, str)):
        return value

    if isinstance(value, float):
        if not math.isfinite(value):
            raise RefinementError(
                f"Non-finite float value in '{field_name}' is not allowed.",
                error_code="non_finite_float",
                field=field_name,
            )
        return value

    if isinstance(value, list):
        return [
            _clone_json_safe(item, field_name=f"{field_name}[{idx}]", depth=depth + 1, max_depth=max_depth)
            for idx, item in enumerate(value)
        ]

    if isinstance(value, dict):
        cloned: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise RefinementError(
                    f"Dictionary keys in '{field_name}' must be strings.",
                    error_code="invalid_key_type",
                    field=field_name,
                )
            cloned[key] = _clone_json_safe(
                item,
                field_name=f"{field_name}.{key}",
                depth=depth + 1,
                max_depth=max_depth,
            )
        return cloned

    raise RefinementError(
        f"Unsupported or non-serializable value type '{type(value).__name__}' in '{field_name}'.",
        error_code="unserializable_value",
        field=field_name,
    )


def safe_json_dumps(value: Any, *, field_name: str = "payload") -> str:
    """Serialize strictly validated JSON-safe data to compact deterministic JSON."""
    cleaned = ensure_json_serializable(value, field_name=field_name)
    return json.dumps(cleaned, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def normalize_whitespace(text: str) -> str:
    """Trim leading/trailing whitespace and collapse internal whitespace runs to single spaces."""
    return _WHITESPACE_RE.sub(" ", text).strip()


def normalize_string(
    value: Any,
    *,
    field_name: str = "value",
    allow_empty: bool = False,
    max_length: int | None = None,
    truncate: bool = False,
    collapse_whitespace: bool = True,
) -> str:
    """Normalize a required string value. Never coerces non-strings into strings."""
    if not isinstance(value, str):
        raise RefinementError(
            f"Expected string for '{field_name}', got {type(value).__name__}.",
            error_code="invalid_string",
            field=field_name,
        )

    cleaned = normalize_whitespace(value) if collapse_whitespace else value.strip()
    if not cleaned and not allow_empty:
        raise RefinementError(
            f"String for '{field_name}' cannot be empty or whitespace-only.",
            error_code="empty_string",
            field=field_name,
        )

    if max_length is not None and len(cleaned) > max_length:
        if truncate:
            cleaned = cleaned[:max_length].rstrip()
        else:
            raise RefinementError(
                f"String for '{field_name}' exceeds maximum length of {max_length}.",
                error_code="string_too_long",
                field=field_name,
            )
    return cleaned


def normalize_optional_string(
    value: Any,
    *,
    field_name: str = "value",
    max_length: int | None = None,
    truncate: bool = False,
    collapse_whitespace: bool = True,
) -> str | None:
    """Normalize an optional string; converts None or blank whitespace strings to None."""
    if value is None:
        return None
    if not isinstance(value, str):
        raise RefinementError(
            f"Expected optional string or None for '{field_name}', got {type(value).__name__}.",
            error_code="invalid_string",
            field=field_name,
        )
    cleaned = normalize_whitespace(value) if collapse_whitespace else value.strip()
    if not cleaned:
        return None
    if max_length is not None and len(cleaned) > max_length:
        if truncate:
            cleaned = cleaned[:max_length].rstrip()
        else:
            raise RefinementError(
                f"String for '{field_name}' exceeds maximum length of {max_length}.",
                error_code="string_too_long",
                field=field_name,
            )
    return cleaned


def normalize_nonneg_int(value: Any, *, field_name: str = "value") -> int:
    """
    Validate and normalize a non-negative integer.
    Rejects booleans, None, NaN/Inf, non-integral floats, negatives, and non-numeric strings.
    Preserves valid 0.
    """
    if isinstance(value, bool):
        raise RefinementError(
            f"Boolean is not valid for integer field '{field_name}'.",
            error_code="boolean_not_numeric",
            field=field_name,
        )
    if isinstance(value, int):
        if value < 0:
            raise RefinementError(
                f"Negative integer is not allowed for '{field_name}'.",
                error_code="negative_integer",
                field=field_name,
            )
        return value
    if isinstance(value, float):
        if not math.isfinite(value) or value < 0 or not value.is_integer():
            raise RefinementError(
                f"Invalid numeric value for integer field '{field_name}'.",
                error_code="invalid_integer",
                field=field_name,
            )
        return int(value)
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            raise RefinementError(
                f"Empty string is not valid for integer field '{field_name}'.",
                error_code="invalid_integer",
                field=field_name,
            )
        if not re.fullmatch(r"\d+", stripped):
            raise RefinementError(
                f"Malformed integer string for '{field_name}'.",
                error_code="invalid_integer",
                field=field_name,
            )
        return int(stripped)

    raise RefinementError(
        f"Invalid type '{type(value).__name__}' for integer field '{field_name}'.",
        error_code="invalid_integer",
        field=field_name,
    )


def normalize_nonneg_price(value: Any, *, field_name: str = "price", precision: int = 2) -> float:
    """
    Validate and normalize a non-negative finite monetary value.
    Rejects booleans, None, NaN, Inf, negatives, and malformed strings. Preserves valid 0.0.
    """
    if isinstance(value, bool):
        raise RefinementError(
            f"Boolean is not valid for price field '{field_name}'.",
            error_code="boolean_not_numeric",
            field=field_name,
        )
    if isinstance(value, (int, float)):
        numeric = float(value)
    elif isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            raise RefinementError(
                f"Empty string is not valid for price field '{field_name}'.",
                error_code="invalid_price",
                field=field_name,
            )
        try:
            numeric = float(stripped)
        except ValueError as exc:
            raise RefinementError(
                f"Malformed numeric price string for '{field_name}'.",
                error_code="invalid_price",
                field=field_name,
            ) from exc
    else:
        raise RefinementError(
            f"Invalid type '{type(value).__name__}' for price field '{field_name}'.",
            error_code="invalid_price",
            field=field_name,
        )

    if not math.isfinite(numeric):
        raise RefinementError(
            f"Non-finite price value for '{field_name}' is not allowed.",
            error_code="non_finite_price",
            field=field_name,
        )
    if numeric < 0:
        raise RefinementError(
            f"Negative price value for '{field_name}' is not allowed.",
            error_code="negative_price",
            field=field_name,
        )
    return round(numeric, precision)


def normalize_bool(value: Any, *, field_name: str = "flag") -> bool:
    """Validate strict boolean values without permissive string/int coercion."""
    if not isinstance(value, bool):
        raise RefinementError(
            f"Expected boolean for '{field_name}', got {type(value).__name__}.",
            error_code="invalid_boolean",
            field=field_name,
        )
    return value


def normalize_list(
    value: Any,
    *,
    field_name: str = "items",
    item_type: type | tuple[type, ...] | None = None,
    max_items: int | None = None,
) -> list[Any]:
    """
    Validate that value is an actual list (never coerces malformed non-lists into []).
    Returns a detached copy validated for JSON safety and optional item type constraints.
    """
    if not isinstance(value, list):
        raise RefinementError(
            f"Expected list for '{field_name}', got {type(value).__name__}.",
            error_code="invalid_list",
            field=field_name,
        )

    sliced = value[:max_items] if max_items is not None else value
    result: list[Any] = []
    for idx, item in enumerate(sliced):
        if item_type is not None:
            if item_type is int and isinstance(item, bool):
                raise RefinementError(
                    f"Boolean element at '{field_name}[{idx}]' is not an int.",
                    error_code="invalid_list_element",
                    field=f"{field_name}[{idx}]",
                )
            if not isinstance(item, item_type):
                raise RefinementError(
                    f"Invalid element type at '{field_name}[{idx}]': expected {item_type}.",
                    error_code="invalid_list_element",
                    field=f"{field_name}[{idx}]",
                )
        result.append(
            _clone_json_safe(item, field_name=f"{field_name}[{idx}]", depth=1, max_depth=10)
        )
    return result


def normalize_image_url(value: Any, *, field_name: str = "image_url") -> str | None:
    """
    Validate an optional http/https image URL.
    Returns None if value is None or blank whitespace; raises RefinementError for invalid URLs.
    """
    cleaned = normalize_optional_string(value, field_name=field_name, collapse_whitespace=False)
    if cleaned is None:
        return None
    if any(ch.isspace() or ch in "<>\"'`" for ch in cleaned):
        raise RefinementError(
            f"Image URL for '{field_name}' contains unsafe characters.",
            error_code="invalid_image_url",
            field=field_name,
        )
    try:
        parsed = urlsplit(cleaned)
    except ValueError as exc:
        raise RefinementError(
            f"Malformed image URL for '{field_name}'.",
            error_code="invalid_image_url",
            field=field_name,
        ) from exc

    if parsed.scheme.lower() not in _ALLOWED_URL_SCHEMES or not parsed.netloc:
        raise RefinementError(
            f"Unsupported URL scheme or missing host for '{field_name}'.",
            error_code="invalid_image_url",
            field=field_name,
        )
    return cleaned


def normalize_image_urls(
    value: Any,
    *,
    field_name: str = "images",
    max_items: int | None = None,
    drop_invalid: bool = False,
) -> list[str]:
    """Validate a list of image URLs safely, enforcing http/https rules."""
    raw_list = normalize_list(value, field_name=field_name, item_type=str)
    valid_urls: list[str] = []
    for idx, raw_url in enumerate(raw_list):
        try:
            normalized = normalize_image_url(raw_url, field_name=f"{field_name}[{idx}]")
        except RefinementError:
            if drop_invalid:
                continue
            raise
        if normalized is not None:
            valid_urls.append(normalized)
        if max_items is not None and len(valid_urls) >= max_items:
            break
    return valid_urls


def sanitize_raw_dict(raw: Any, *, field_name: str = "record") -> dict[str, Any]:
    """Validate raw input is a JSON-safe dict and return a detached deep copy."""
    if not isinstance(raw, dict):
        raise RefinementError(
            f"Expected dict for '{field_name}', got {type(raw).__name__}.",
            error_code="invalid_record",
            field=field_name,
        )
    return copy.deepcopy(ensure_json_serializable(raw, field_name=field_name))
