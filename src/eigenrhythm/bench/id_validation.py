"""Fail-closed validation for track and artist identifiers.

The validators in this module deliberately inspect the original Python/NumPy scalar
values before converting them to an integer array or Python int. In particular,
``int(1.9)``, ``int(True)``, and integer casts of float arrays must never silently
change split membership or artist sibling groups.
"""

from __future__ import annotations

from typing import Any

import numpy as np

_INT64_MIN = int(np.iinfo(np.int64).min)
_INT64_MAX = int(np.iinfo(np.int64).max)
_NEGATIVE_POLICIES = ("reject", "defer")


def _original_scalars(values: Any) -> Any:
    """Yield scalars without first coercing a mixed Python sequence to one dtype.

    ndarray input is flattened here, but ``validate_integer_ids`` refuses non-1-D
    ndarrays BEFORE calling this, so the flatten is always a no-op on valid input.
    """
    if isinstance(values, np.ndarray):
        return values.reshape(-1)
    if isinstance(values, (str, bytes)) or np.isscalar(values):
        return (values,)
    try:
        return list(values)
    except TypeError:
        return (values,)


def _validate_negative_policy(label: str, negative_policy: str) -> None:
    if negative_policy not in _NEGATIVE_POLICIES:
        raise ValueError(f"FAIL-CLOSED: {label} unknown negative_policy={negative_policy!r}")


def _coerce_integer_id(value: Any, *, label: str, negative_policy: str) -> int:
    """Type-check before conversion, then apply the requested negative policy."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(
            f"FAIL-CLOSED: {label} contains non-integer id {value!r}; "
            "expected a genuine Python or NumPy integer, with bool, float, and string ids rejected."
        )
    integer = int(value)
    if negative_policy == "reject" and integer < 0:
        raise ValueError(
            f"FAIL-CLOSED: {label} contains negative id {integer}, which is out of range; "
            "expected nonnegative ids."
        )
    return integer


def validate_integer_id_scalar(
    value: Any,
    *,
    label: str,
    negative_policy: str = "reject",
) -> int:
    """Return one genuine Python/NumPy integer id as a Python int.

    ``negative_policy='reject'`` raises immediately for negative ids.
    ``negative_policy='defer'`` returns negatives unchanged for domain-specific
    caller checks. Bool and non-integer types raise before conversion in both modes.
    Ids outside the signed int64 range raise in both modes.
    """
    _validate_negative_policy(label, negative_policy)
    integer = _coerce_integer_id(value, label=label, negative_policy=negative_policy)
    if integer < _INT64_MIN or integer > _INT64_MAX:
        raise ValueError(
            f"FAIL-CLOSED: {label} id {integer} is out of range for the supported int64 id representation."
        )
    return integer


def validate_integer_ids(
    values: Any,
    *,
    label: str,
    n_items: int | None = None,
    require_integer_dtype: bool = False,
    negative_policy: str = "reject",
) -> np.ndarray:
    """Return a flat int64 array of genuine Python/NumPy integer ids.

    Booleans, floats (including integral floats), strings, and other coercible
    objects are rejected. When ``n_items`` is supplied, every nonnegative id must
    also be strictly smaller than that bound. No invalid id is filtered or truncated.
    When ``require_integer_dtype`` is true, ndarray inputs must additionally have
    a numpy integer dtype. ``negative_policy='defer'`` returns negative ids for
    domain-specific caller checks instead of raising immediately; the default
    ``'reject'`` preserves the original fail-closed behavior.

    ndarray inputs must be exactly 1-D: 0-d scalar arrays and 2-D+ matrices are
    refused BEFORE any coercion, because ``_original_scalars`` flattens ndarray
    input and a silently flattened 2-D id array would reinterpret every index
    (the silent id-space reinterpretation class these validators exist to prevent).
    Plain python sequences (lists/tuples/sets/generators of scalars) remain valid.
    """
    _validate_negative_policy(label, negative_policy)
    if isinstance(values, np.ndarray) and values.ndim != 1:
        raise ValueError(
            f"FAIL-CLOSED: {label} must be a 1-D array of ids; got shape={values.shape} "
            f"(ndim={values.ndim}). Refusing to silently flatten or reinterpret a "
            "non-1-D input as an id axis."
        )
    if (
        require_integer_dtype
        and isinstance(values, np.ndarray)
        and not np.issubdtype(values.dtype, np.integer)
    ):
        raise ValueError(
            f"FAIL-CLOSED: {label} must have a numpy integer dtype; got dtype={values.dtype}. "
            "Silent truncation of fractional or bool values is not allowed."
        )
    limit = int(n_items) if n_items is not None else None
    if limit is not None and limit < 0:
        raise ValueError(f"FAIL-CLOSED: {label} has negative n_items={limit}.")

    validated: list[int] = []
    for value in _original_scalars(values):
        integer = _coerce_integer_id(value, label=label, negative_policy=negative_policy)
        if limit is not None and integer >= limit:
            raise ValueError(
                f"FAIL-CLOSED: {label} id {integer} is out of range for n_items={limit}; "
                "expected 0 <= id < n_items. Refusing to silently ignore or truncate split members."
            )
        if integer < _INT64_MIN or integer > _INT64_MAX:
            raise ValueError(
                f"FAIL-CLOSED: {label} id {integer} is out of range for the supported int64 id representation."
            )
        validated.append(integer)
    return np.asarray(validated, dtype=np.int64)
