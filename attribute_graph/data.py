"""Build a directed attributed multigraph from a sparse attention cache."""

from __future__ import annotations

import math
from typing import Any

import torch

from unsupervised_feature_learning.views import AttentionCacheView


GRAPH_SCHEMA = "attention-attribute-multigraph-v1"
FORBIDDEN_GRAPH_KEYS = frozenset(
    {
        "label",
        "labels",
        "y",
        "y_token",
        "response_label",
        "response_token_labels",
        "quality",
    }
)
NODE_ATTRIBUTE_NAMES = (
    "prompt_attention_mass_mean",
    "response_attention_mass_mean",
    "active_edge_fraction",
    "member_count_mean",
    "response_lag_weighted_mean",
    "within_edge_concentration_mean",
)


def _text(cache: dict[str, Any], key: str) -> str:
    value = cache.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"attention cache requires non-empty {key}")
    return value


def _threshold(tau: float, floor: float) -> float:
    value = float(tau)
    if not math.isfinite(value) or not 0.0 < value <= 1.0:
        raise ValueError("tau must be finite and lie in (0, 1]")
    if value < floor:
        raise ValueError(f"tau={value} is below cache floor {floor}")
    return value


def _row_concentration(
    rows: torch.Tensor,
    values: torch.Tensor,
    row_count: int,
) -> torch.Tensor:
    mass = torch.zeros(row_count, dtype=torch.float64)
    squared = torch.zeros(row_count, dtype=torch.float64)
    mass.index_add_(0, rows, values.to(torch.float64))
    squared.index_add_(0, rows, values.to(torch.float64).square())
    result = torch.zeros(row_count, dtype=torch.float64)
    active = mass > 0
    result[active] = squared[active] / mass[active].square()
    return result


def build_label_free_attribute_graph(
    cache: dict[str, Any],
    *,
    tau: float,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return a label-free response multigraph and an evaluation sidecar."""

    view = AttentionCacheView.from_object(cache)
    cutoff = _threshold(tau, view.attention_floor)
    response_tokens = view.response_tokens
    row_count = view.layout.flattened_heads * response_tokens
    row_lengths = view.row_ptr[1:] - view.row_ptr[:-1]
    all_rows = torch.repeat_interleave(torch.arange(row_count), row_lengths)
    keep = view.values > cutoff
    rows = all_rows[keep]
    columns = view.columns[keep]
    values = view.values[keep].to(torch.float32)
    centers = view.response_idx + rows.remainder(response_tokens)
    token_centers = centers - view.response_idx
    heads_flat = rows.div(response_tokens, rounding_mode="floor")
    layers = heads_flat.div(view.layout.heads, rounding_mode="floor")
    heads = heads_flat.remainder(view.layout.heads)

    prompt = columns < view.response_idx
    history = ~prompt
    prompt_mass = torch.zeros(response_tokens, dtype=torch.float32)
    response_mass = torch.zeros(response_tokens, dtype=torch.float32)
    prompt_mass.index_add_(0, token_centers[prompt], values[prompt])
    response_mass.index_add_(0, token_centers[history], values[history])
    prompt_mass /= view.layout.flattened_heads
    response_mass /= view.layout.flattened_heads

    kept_counts = torch.bincount(rows, minlength=row_count)
    active_rows = kept_counts > 0
    center_rows = torch.arange(row_count).remainder(response_tokens)
    active_count = torch.zeros(response_tokens, dtype=torch.float32)
    active_count.index_add_(0, center_rows, active_rows.to(torch.float32))
    active_fraction = active_count / view.layout.flattened_heads
    member_sum = torch.zeros(response_tokens, dtype=torch.float32)
    member_sum.index_add_(0, center_rows, kept_counts.to(torch.float32))
    member_mean = member_sum / active_count.clamp_min(1.0)

    lag_sum = torch.zeros(response_tokens, dtype=torch.float64)
    lag_mass = torch.zeros(response_tokens, dtype=torch.float64)
    if bool(history.any()):
        response_lags = (centers[history] - columns[history]).to(torch.float64)
        response_weights = values[history].to(torch.float64)
        lag_sum.index_add_(
            0,
            token_centers[history],
            response_lags * response_weights,
        )
        lag_mass.index_add_(0, token_centers[history], response_weights)
    lag_mean = torch.ones(response_tokens, dtype=torch.float64)
    observed_lag = lag_mass > 0
    lag_mean[observed_lag] = (
        lag_sum[observed_lag] / lag_mass[observed_lag] / response_tokens
    )

    concentration_by_row = _row_concentration(rows, values, row_count)
    concentration_sum = torch.zeros(response_tokens, dtype=torch.float64)
    concentration_sum.index_add_(0, center_rows, concentration_by_row)
    concentration_mean = concentration_sum / active_count.clamp_min(1).to(
        torch.float64
    )
    node_attributes = torch.stack(
        [
            prompt_mass,
            response_mass,
            active_fraction,
            member_mean,
            lag_mean.to(torch.float32),
            concentration_mean.to(torch.float32),
        ],
        dim=1,
    )

    response_positions = torch.nonzero(history, as_tuple=False).flatten()
    if response_positions.numel():
        src = columns[response_positions] - view.response_idx
        dst = token_centers[response_positions]
        sort_key = (
            dst * response_tokens * view.layout.flattened_heads
            + src * view.layout.flattened_heads
            + heads_flat[response_positions]
        )
        order = torch.argsort(sort_key, stable=True)
        response_positions = response_positions[order]
        src = src[order]
        dst = dst[order]
        edge_index = torch.stack([src, dst]).to(torch.long)
    else:
        edge_index = torch.zeros((2, 0), dtype=torch.long)

    graph = {
        "schema": GRAPH_SCHEMA,
        "source_id": _text(cache, "source_id"),
        "response_id": _text(cache, "response_id"),
        "response_tokens": response_tokens,
        "tau": cutoff,
        "node_attribute_names": NODE_ATTRIBUTE_NAMES,
        "node_attributes": node_attributes,
        "edge_index": edge_index,
        "edge_weight": values[response_positions],
        "edge_layer": layers[response_positions],
        "edge_head": heads[response_positions],
        "edge_lag": (centers[response_positions] - columns[response_positions]),
    }
    leaked = set(graph) & FORBIDDEN_GRAPH_KEYS
    if leaked:
        raise RuntimeError(f"training graph contains labels: {sorted(leaked)}")

    raw_labels = torch.as_tensor(cache.get("y_token")).flatten()
    if raw_labels.numel() != view.total_tokens:
        raise ValueError("y_token does not align with cache tokens")
    response_labels = (raw_labels[view.response_idx :] > 0).to(torch.int64)
    evaluation = {
        "source_id": graph["source_id"],
        "response_id": graph["response_id"],
        "response_label": int(response_labels.any().item()),
        "response_token_labels": response_labels.tolist(),
        "task_type": str(cache.get("task_type", "unknown")),
        "generator_model": str(cache.get("generator_model", "unknown")),
    }
    return graph, evaluation


__all__ = [
    "FORBIDDEN_GRAPH_KEYS",
    "GRAPH_SCHEMA",
    "NODE_ATTRIBUTE_NAMES",
    "build_label_free_attribute_graph",
]
