"""Shared numerical bounds for persisted sparse attention caches."""

from __future__ import annotations

import torch


_POSSIBLE_ATTENTION_SOURCE_DTYPES = (
    torch.float16,
    torch.bfloat16,
    torch.float32,
)
_FLOAT32_SOFTMAX_SUM_SLACK = 8.0 * float(torch.finfo(torch.float32).eps)


def _unit_roundoff(dtype: torch.dtype) -> float:
    return 0.5 * float(torch.finfo(dtype).eps)


def _half_smallest_subnormal(dtype: torch.dtype) -> float:
    info = torch.finfo(dtype)
    return 0.5 * float(info.tiny) * float(info.eps)


def _source_to_storage_bound(
    source_dtype: torch.dtype,
    storage_dtype: torch.dtype,
) -> tuple[float, float]:
    # Eager attention computes softmax in float32. Its sum error is accounted
    # for separately, so float32 itself adds no second source-quantization term.
    source_roundoff = (
        0.0 if source_dtype == torch.float32 else _unit_roundoff(source_dtype)
    )
    source_subnormal = (
        0.0
        if source_dtype == torch.float32
        else _half_smallest_subnormal(source_dtype)
    )
    if source_dtype == storage_dtype:
        storage_roundoff = 0.0
        storage_subnormal = 0.0
    else:
        storage_roundoff = _unit_roundoff(storage_dtype)
        storage_subnormal = _half_smallest_subnormal(storage_dtype)

    relative_bound = (
        (1.0 + _FLOAT32_SOFTMAX_SUM_SLACK)
        * (1.0 + source_roundoff)
        * (1.0 + storage_roundoff)
        - 1.0
    )
    absolute_bound_per_value = (
        source_subnormal * (1.0 + storage_roundoff) + storage_subnormal
    )
    return relative_bound, absolute_bound_per_value


def attention_mass_rounding_tolerance(
    row_lengths: torch.Tensor,
    *,
    storage_dtype: torch.dtype,
    source_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Return a conservative row-wise tolerance for attention mass roundoff.

    Version-one cache payloads record their storage dtype but not the dtype of
    the attention tensor returned by the observer. For those legacy artifacts,
    the bound enumerates the three supported observer dtypes and uses the
    largest explainable error. In particular, this covers BF16 attention saved
    as FP16 without accepting arbitrary mass inflation.
    """

    lengths = torch.as_tensor(row_lengths).detach()
    if lengths.is_floating_point() and (
        not bool(torch.isfinite(lengths).all())
        or not bool(torch.equal(lengths, lengths.round()))
    ):
        raise ValueError("attention cache row lengths must be finite integers")
    if bool((lengths < 0).any()):
        raise ValueError("attention cache row lengths must be non-negative")
    if not torch.empty((), dtype=storage_dtype).is_floating_point():
        raise TypeError("attention cache storage dtype must be floating point")

    candidates = (
        _POSSIBLE_ATTENTION_SOURCE_DTYPES
        if source_dtype is None
        else (source_dtype,)
    )
    bounds = [
        _source_to_storage_bound(candidate, storage_dtype)
        for candidate in candidates
    ]
    relative_bound = max(bound[0] for bound in bounds)
    absolute_bound_per_value = max(bound[1] for bound in bounds)
    value_counts = lengths.to(dtype=torch.float64) + 1.0
    return relative_bound + value_counts * absolute_bound_per_value


__all__ = ["attention_mass_rounding_tolerance"]
