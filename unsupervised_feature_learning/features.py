"""Deterministic response-level feature extraction."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any, Literal

import torch

from .schemas import FeatureSchema, get_feature_schema
from .views import AttentionCacheView, AttentionLayout, HypergraphView


_DEPTH_GRID = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)


def _stats(values: torch.Tensor) -> torch.Tensor:
    values = values.detach().cpu().to(torch.float64).flatten()
    if not values.numel():
        return torch.zeros(5, dtype=torch.float64)
    quantiles = torch.quantile(
        values,
        torch.tensor([0.10, 0.50, 0.90], dtype=torch.float64),
    )
    return torch.cat(
        [
            values.mean().reshape(1),
            values.std(unbiased=False).reshape(1),
            quantiles,
        ]
    )


def _depth_grid(values: torch.Tensor) -> torch.Tensor:
    values = values.detach().cpu().to(torch.float64).flatten()
    if values.numel() == 1:
        return values.repeat(len(_DEPTH_GRID))
    positions = torch.tensor(_DEPTH_GRID, dtype=torch.float64) * (values.numel() - 1)
    lower = positions.floor().to(torch.long)
    upper = positions.ceil().to(torch.long)
    weight = positions - lower.to(torch.float64)
    return values[lower] * (1.0 - weight) + values[upper] * weight


def _edge_centers(view: HypergraphView) -> torch.Tensor:
    if not view.num_edges:
        return torch.zeros(0, dtype=torch.long)
    nodes, edges = view.incidence
    centers = torch.full((view.num_edges,), -1, dtype=torch.long)
    centers.scatter_reduce_(
        0,
        edges,
        nodes,
        reduce="amax",
        include_self=True,
    )
    return centers


def _graph_core(view: HypergraphView) -> torch.Tensor:
    x = view.x.to(torch.float64)
    prompt = x[: view.response_idx]
    response = x[view.response_idx :]
    prompt_tokens = view.response_idx
    response_tokens = view.response_tokens
    edge_count = view.num_edges
    incidence_count = int(view.incidence.size(1))
    flattened_heads = int(x.size(1))

    values = [
        torch.tensor(math.log1p(prompt_tokens), dtype=torch.float64),
        torch.tensor(math.log1p(response_tokens), dtype=torch.float64),
        torch.tensor(response_tokens / view.total_tokens, dtype=torch.float64),
        torch.tensor(float(edge_count > 0), dtype=torch.float64),
        *_stats(response.flatten()),
        *_stats(response.mean(dim=1)),
        *_stats(response.mean(dim=0)),
        *_stats(response.mean(dim=0) - prompt.mean(dim=0)),
        *_stats(view.edge_attr[:, 0]),
        *_stats(view.edge_attr[:, 1]),
        *_stats(view.member_counts),
    ]

    if edge_count:
        nodes, edges = view.incidence
        centers = _edge_centers(view)
        incidence_centers = centers[edges]
        history_mask = nodes != incidence_centers
        history_nodes = nodes[history_mask]
        history_centers = incidence_centers[history_mask]
        prompt_members = int((history_nodes < view.response_idx).sum())
        historical_response_members = int(
            (
                (history_nodes >= view.response_idx) & (history_nodes < history_centers)
            ).sum()
        )
        lag_values = (history_centers - history_nodes).to(
            torch.float64
        ) / history_centers.clamp_min(1).to(torch.float64)
        head_scale = max(flattened_heads - 1, 1)
        head_ids = (view.edge_attr[:, 2].to(torch.float64) * head_scale).round()
        head_ids = head_ids.clamp(0, flattened_heads - 1).to(torch.long)
        head_counts = torch.bincount(head_ids, minlength=flattened_heads).to(
            torch.float64
        )
        active_head_fraction = float((head_counts > 0).sum()) / flattened_heads
        probabilities = head_counts[head_counts > 0] / edge_count
        entropy = float(-(probabilities * probabilities.log()).sum())
        normalized_entropy = (
            entropy / math.log(flattened_heads) if flattened_heads > 1 else 0.0
        )
        prompt_crossing_fraction = float(view.edge_mark[:, 0].mean())
        unique_centers_fraction = float(torch.unique(centers).numel()) / response_tokens
        lag_mean = float(lag_values.mean()) if lag_values.numel() else 0.0
        lag_q90 = float(torch.quantile(lag_values, 0.90)) if lag_values.numel() else 0.0
    else:
        prompt_members = 0
        historical_response_members = 0
        active_head_fraction = 0.0
        normalized_entropy = 0.0
        prompt_crossing_fraction = 0.0
        unique_centers_fraction = 0.0
        lag_mean = 0.0
        lag_q90 = 0.0

    values.extend(
        [
            torch.tensor(math.log1p(edge_count), dtype=torch.float64),
            torch.tensor(math.log1p(incidence_count), dtype=torch.float64),
            torch.tensor(edge_count / response_tokens, dtype=torch.float64),
            torch.tensor(
                incidence_count / edge_count if edge_count else 0.0,
                dtype=torch.float64,
            ),
            torch.tensor(prompt_crossing_fraction, dtype=torch.float64),
            torch.tensor(
                prompt_members / incidence_count if incidence_count else 0.0,
                dtype=torch.float64,
            ),
            torch.tensor(
                historical_response_members / incidence_count
                if incidence_count
                else 0.0,
                dtype=torch.float64,
            ),
            torch.tensor(unique_centers_fraction, dtype=torch.float64),
            torch.tensor(active_head_fraction, dtype=torch.float64),
            torch.tensor(normalized_entropy, dtype=torch.float64),
            torch.tensor(
                edge_count / (response_tokens * flattened_heads),
                dtype=torch.float64,
            ),
            torch.tensor(lag_mean, dtype=torch.float64),
            torch.tensor(lag_q90, dtype=torch.float64),
        ]
    )
    result = torch.stack(values)
    if result.numel() != 52:
        raise RuntimeError(
            f"graph_core_v1 implementation produced {result.numel()} values"
        )
    return result


def _graph_depth(view: HypergraphView) -> torch.Tensor:
    if view.layout is None:
        raise ValueError("graph_depth6_v1 requires attention layer/head metadata")
    tokens = view.x.to(torch.float64).reshape(
        view.total_tokens,
        view.layout.layers,
        view.layout.heads,
    )
    prompt_layer_mean = tokens[: view.response_idx].mean(dim=(0, 2))
    response_layer_mean = tokens[view.response_idx :].mean(dim=(0, 2))
    return torch.cat(
        [
            _depth_grid(response_layer_mean),
            _depth_grid(response_layer_mean - prompt_layer_mean),
        ]
    )


def _graph_vector(view: HypergraphView, include_depth: bool) -> torch.Tensor:
    core = _graph_core(view)
    return torch.cat([core, _graph_depth(view)]) if include_depth else core


def _graph_from_cache(
    view: AttentionCacheView,
    *,
    tau: float,
) -> HypergraphView:
    if tau < view.attention_floor:
        raise ValueError(
            f"requested tau={tau} is below cached attention floor "
            f"{view.attention_floor}"
        )
    response_tokens = view.response_tokens
    row_count = view.layout.flattened_heads * response_tokens
    cached_counts = view.row_ptr[1:] - view.row_ptr[:-1]
    cached_rows = torch.repeat_interleave(
        torch.arange(row_count, dtype=torch.long),
        cached_counts,
    )
    # Compare in the cache view's float32 dtype before any float64 statistics.
    # This is the same strict threshold operation used by the formal builder.
    selected_mask = view.values > tau
    selected_rows = cached_rows[selected_mask]
    selected_columns = view.columns[selected_mask]
    selected_values = view.values[selected_mask]
    selected_counts_by_row = torch.bincount(
        selected_rows,
        minlength=row_count,
    )
    active_rows = torch.nonzero(
        selected_counts_by_row,
        as_tuple=False,
    ).flatten()
    edge_count = int(active_rows.numel())

    if edge_count:
        selected_counts = selected_counts_by_row[active_rows]
        member_counts_long = selected_counts + 1
        selected_edge_ids = torch.repeat_interleave(
            torch.arange(edge_count, dtype=torch.long),
            selected_counts,
        )
        selected_positions = (
            torch.arange(selected_columns.numel(), dtype=torch.long) + selected_edge_ids
        )
        center_positions = member_counts_long.cumsum(dim=0) - 1
        incidence_nodes = torch.empty(
            selected_columns.numel() + edge_count,
            dtype=torch.long,
        )
        incidence_nodes[selected_positions] = selected_columns

        flat_heads = active_rows.div(response_tokens, rounding_mode="floor")
        centers = view.response_idx + active_rows.remainder(response_tokens)
        layers = flat_heads.div(view.layout.heads, rounding_mode="floor")
        heads = flat_heads.remainder(view.layout.heads)
        center_values = view.diagonal[layers, heads, centers]
        incidence_nodes[center_positions] = centers
        incidence_edges = torch.repeat_interleave(
            torch.arange(edge_count, dtype=torch.long),
            member_counts_long,
        )
        incidence = torch.stack([incidence_nodes, incidence_edges])

        member_values = torch.empty(
            selected_values.numel() + edge_count,
            dtype=torch.float32,
        )
        member_values[selected_positions] = selected_values
        member_values[center_positions] = center_values
        member_means = torch.segment_reduce(
            member_values,
            "mean",
            lengths=member_counts_long,
        )
        member_maxima = torch.segment_reduce(
            member_values,
            "max",
            lengths=member_counts_long,
        )
        normalized_heads = flat_heads.to(torch.float32) / max(
            view.layout.flattened_heads - 1,
            1,
        )
        attributes = torch.stack(
            [member_means, member_maxima, normalized_heads],
            dim=1,
        )
        crosses_prompt = torch.segment_reduce(
            (incidence_nodes < view.response_idx).to(torch.float32),
            "max",
            lengths=member_counts_long,
        ).to(torch.bool)
        marks = torch.stack(
            [crosses_prompt, ~crosses_prompt],
            dim=1,
        ).to(torch.float32)
        member_counts = member_counts_long.to(torch.float32)
    else:
        incidence = torch.zeros((2, 0), dtype=torch.long)
        attributes = torch.zeros((0, 3), dtype=torch.float32)
        marks = torch.zeros((0, 2), dtype=torch.float32)
        member_counts = torch.zeros(0, dtype=torch.float32)
    graph = {
        "x": view.diagonal.permute(2, 0, 1).reshape(
            view.total_tokens,
            view.layout.flattened_heads,
        ),
        "he_incidence_index": incidence,
        "he_attr": attributes,
        "he_mark": marks,
        "he_member_counts": member_counts,
        "response_idx": view.response_idx,
    }
    return HypergraphView.from_object(graph, layout=view.layout)


def _cache_statistics(view: AttentionCacheView, *, tau: float) -> torch.Tensor:
    response_tokens = view.response_tokens
    row_count = view.layout.flattened_heads * response_tokens
    cached_counts = view.row_ptr[1:] - view.row_ptr[:-1]
    cached_rows = torch.repeat_interleave(
        torch.arange(row_count, dtype=torch.long),
        cached_counts,
    )
    keep = view.values > tau
    selected_rows = cached_rows[keep]
    selected_columns = view.columns[keep]
    selected_values = view.values[keep].to(torch.float64)
    selected_counts = torch.bincount(
        selected_rows,
        minlength=row_count,
    )
    centers = view.response_idx + torch.arange(row_count).remainder(response_tokens)

    historical_masses = torch.segment_reduce(
        selected_values,
        "sum",
        lengths=selected_counts,
    )
    prompt_masses = torch.segment_reduce(
        selected_values * (selected_columns < view.response_idx),
        "sum",
        lengths=selected_counts,
    )
    response_masses = torch.segment_reduce(
        selected_values
        * (
            (selected_columns >= view.response_idx)
            & (selected_columns < centers[selected_rows])
        ),
        "sum",
        lengths=selected_counts,
    )
    densities = selected_counts.to(torch.float64) / centers.to(torch.float64)
    prompt_fractions = torch.zeros(row_count, dtype=torch.float64)
    nonzero_mass = historical_masses > 0.0
    prompt_fractions[nonzero_mass] = (
        prompt_masses[nonzero_mass] / historical_masses[nonzero_mass]
    )
    diagonals = view.diagonal[:, :, view.response_idx :].reshape(-1).to(torch.float64)
    unresolved_mass = (1.0 - diagonals - historical_masses).clamp(0.0, 1.0)
    groups = (
        densities,
        historical_masses,
        prompt_masses,
        response_masses,
        prompt_fractions,
        unresolved_mass,
    )
    return torch.cat([_stats(group) for group in groups])


@dataclass(frozen=True)
class FeatureVector:
    values: torch.Tensor
    schema: FeatureSchema


class ResponseFeatureExtractor:
    """Extract fixed-width features without consulting labels or provenance."""

    def __init__(self, schema: str = "graph_depth6_v1", *, tau: float | None = None):
        self.schema = get_feature_schema(schema, tau=tau)
        self.tau = None if tau is None else float(tau)

    def transform_one(
        self,
        source: Mapping[str, Any] | Any,
        *,
        kind: Literal["graph", "cache"],
        layout: AttentionLayout | None = None,
    ) -> FeatureVector:
        if kind == "graph":
            if self.schema.schema_id == "cache_enriched_v1":
                raise ValueError("cache_enriched_v1 requires kind='cache'")
            view = HypergraphView.from_object(source, layout=layout)
            values = _graph_vector(
                view,
                include_depth=self.schema.schema_id == "graph_depth6_v1",
            )
        elif kind == "cache":
            if self.schema.schema_id != "cache_enriched_v1" or self.tau is None:
                raise ValueError("cache inputs require cache_enriched_v1 and tau")
            cache = AttentionCacheView.from_object(source)
            graph = _graph_from_cache(cache, tau=self.tau)
            values = torch.cat(
                [
                    _graph_vector(graph, include_depth=True),
                    _cache_statistics(cache, tau=self.tau),
                ]
            )
        else:
            raise ValueError(f"unknown input kind: {kind}")
        values = values.to(torch.float32)
        if values.shape != (self.schema.dimension,):
            raise RuntimeError(
                f"{self.schema.schema_id} produced {values.numel()} values; "
                f"expected {self.schema.dimension}"
            )
        if not torch.isfinite(values).all():
            raise ValueError("feature extraction produced non-finite values")
        return FeatureVector(values=values, schema=self.schema)

    def transform(
        self,
        sources: Iterable[Mapping[str, Any] | Any],
        *,
        kind: Literal["graph", "cache"],
    ) -> torch.Tensor:
        vectors = [self.transform_one(source, kind=kind).values for source in sources]
        if not vectors:
            return torch.zeros((0, self.schema.dimension), dtype=torch.float32)
        return torch.stack(vectors)


__all__ = ["FeatureVector", "ResponseFeatureExtractor"]
