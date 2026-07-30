"""Pure-Python scoring helpers for multi-granularity hypergraph anomalies."""

from __future__ import annotations

import math
import statistics
from collections.abc import Sequence


def _validated_scores(scores: Sequence[float]) -> list[float]:
    values = [float(value) for value in scores]
    if not values:
        raise ValueError("scores must not be empty")
    if not all(math.isfinite(value) for value in values):
        raise ValueError("scores must contain only finite values")
    return values


def _response_scores(scores: Sequence[float], response_idx: int) -> list[float]:
    values = _validated_scores(scores)
    if response_idx < 0 or response_idx >= len(values):
        raise ValueError("response_idx must identify a non-empty response")
    return values[response_idx:]


def aggregate_response_score(
    scores: Sequence[float],
    response_idx: int,
    *,
    mode: str = "topk_mean",
    top_k: int = 3,
) -> float:
    """Aggregate node scores into one response-level anomaly score."""
    response = _response_scores(scores, response_idx)
    if mode == "max":
        return max(response)
    if mode == "mean":
        return statistics.fmean(response)
    if mode == "topk_mean":
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        selected = sorted(response, reverse=True)[:top_k]
        return statistics.fmean(selected)
    raise ValueError(f"unknown aggregation mode: {mode}")


def contiguous_anomaly_segments(
    scores: Sequence[float],
    response_idx: int,
    threshold: float,
    *,
    min_length: int = 2,
) -> list[dict[str, float | int]]:
    """Return contiguous response-token runs whose scores exceed ``threshold``."""
    values = _validated_scores(scores)
    _response_scores(values, response_idx)
    if not math.isfinite(threshold):
        raise ValueError("threshold must be finite")
    if min_length <= 0:
        raise ValueError("min_length must be positive")

    segments: list[dict[str, float | int]] = []
    start: int | None = None

    for index in range(response_idx, len(values) + 1):
        is_anomaly = index < len(values) and values[index] > threshold
        if is_anomaly and start is None:
            start = index
        if not is_anomaly and start is not None:
            end = index - 1
            if end - start + 1 >= min_length:
                segment_scores = values[start : end + 1]
                segments.append(
                    {
                        "start": start,
                        "end": end,
                        "length": len(segment_scores),
                        "max_score": max(segment_scores),
                        "mean_score": statistics.fmean(segment_scores),
                    }
                )
            start = None

    return segments


def robust_threshold(scores: Sequence[float], *, mad_scale: float = 3.5) -> float:
    """Estimate an unlabeled threshold with median absolute deviation (MAD)."""
    values = _validated_scores(scores)
    if mad_scale < 0:
        raise ValueError("mad_scale must be non-negative")

    center = statistics.median(values)
    mad = statistics.median(abs(value - center) for value in values)
    if mad == 0.0:
        if all(value == center for value in values):
            return center
        # A minority outlier must not become the fallback scale itself.
        mad = max(abs(center), 1.0) * 1e-6

    consistency_corrected_mad = 1.4826 * mad
    return center + mad_scale * consistency_corrected_mad


def quantile_threshold(
    scores: Sequence[float],
    *,
    quantile: float,
) -> float:
    """Estimate a label-free empirical-quantile threshold."""

    values = sorted(_validated_scores(scores))
    if not 0.0 < quantile < 1.0:
        raise ValueError("quantile must be in (0, 1)")
    if len(values) == 1:
        return values[0]

    position = (len(values) - 1) * quantile
    lower_index = math.floor(position)
    upper_index = math.ceil(position)
    if lower_index == upper_index:
        return values[lower_index]
    upper_weight = position - lower_index
    return (
        values[lower_index] * (1.0 - upper_weight)
        + values[upper_index] * upper_weight
    )
