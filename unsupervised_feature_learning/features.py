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
    centers = torch.empty(view.num_edges, dtype=torch.long)
    for edge_id in range(view.num_edges):
        centers[edge_id] = nodes[edges == edge_id].max()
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
        prompt_members = 0
        historical_response_members = 0
        lags = []
        for edge_id in range(edge_count):
            members = nodes[edges == edge_id]
            center = int(centers[edge_id])
            history = members[members != center]
            prompt_members += int((history < view.response_idx).sum())
            historical_response_members += int(
                ((history >= view.response_idx) & (history < center)).sum()
            )
            lags.append((center - history).to(torch.float64) / max(center, 1))
        lag_values = torch.cat(lags) if lags else torch.zeros(0, dtype=torch.float64)
        head_scale = max(flattened_heads - 1, 1)
        head_ids = (view.edge_attr[:, 2].to(torch.float64) * head_scale).round()
        head_ids = head_ids.clamp(0, flattened_heads - 1).to(torch.long)
        head_counts = torch.bincount(head_ids, minlength=flattened_heads).to(
            torch.float64
        )
        active_head_fraction = float((head_counts > 0).sum()) / flattened_heads
        probabilities = head_counts[head_counts > 0] / edge_count
        entropy = float(-(probabilities * probabilities.log()).sum())
        normalized_entropy = entropy / math.log(flattened_heads) if flattened_heads > 1 else 0.0
        prompt_crossing_fraction = float(view.edge_mark[:, 0].mean())
        unique_centers_fraction = float(torch.unique(centers).numel()) / response_tokens
        lag_mean = float(lag_values.mean()) if lag_values.numel() else 0.0
        lag_q90 = (
            float(torch.quantile(lag_values, 0.90)) if lag_values.numel() else 0.0
        )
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
        raise RuntimeError(f"graph_core_v1 implementation produced {result.numel()} values")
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
    incidence_nodes = []
    incidence_edges = []
    edge_attr = []
    edge_mark = []
    member_counts = []
    edge_id = 0
    for flat_head in range(view.layout.flattened_heads):
        layer = flat_head // view.layout.heads
        head = flat_head % view.layout.heads
        normalized_head = flat_head / max(view.layout.flattened_heads - 1, 1)
        for relative_center in range(response_tokens):
            row = flat_head * response_tokens + relative_center
            start = int(view.row_ptr[row])
            end = int(view.row_ptr[row + 1])
            row_values = view.values[start:end]
            selected_mask = row_values > tau
            selected = view.columns[start:end][selected_mask]
            selected_values = row_values[selected_mask]
            if not selected.numel():
                continue
            center = view.response_idx + relative_center
            members = torch.cat([selected, selected.new_tensor([center])])
            incidence_nodes.append(members)
            incidence_edges.append(
                torch.full((members.numel(),), edge_id, dtype=torch.long)
            )
            member_values = torch.cat(
                [selected_values, view.diagonal[layer, head, center].reshape(1)]
            )
            edge_attr.append(
                torch.tensor(
                    [
                        float(member_values.mean()),
                        float(member_values.max()),
                        normalized_head,
                    ],
                    dtype=torch.float32,
                )
            )
            edge_mark.append(
                torch.tensor(
                    [1.0, 0.0]
                    if bool((selected < view.response_idx).any())
                    else [0.0, 1.0],
                    dtype=torch.float32,
                )
            )
            member_counts.append(float(members.numel()))
            edge_id += 1
    if incidence_nodes:
        incidence = torch.stack(
            [torch.cat(incidence_nodes), torch.cat(incidence_edges)]
        )
        attributes = torch.stack(edge_attr)
        marks = torch.stack(edge_mark)
    else:
        incidence = torch.zeros((2, 0), dtype=torch.long)
        attributes = torch.zeros((0, 3), dtype=torch.float32)
        marks = torch.zeros((0, 2), dtype=torch.float32)
    graph = {
        "x": view.diagonal.permute(2, 0, 1).reshape(
            view.total_tokens,
            view.layout.flattened_heads,
        ),
        "he_incidence_index": incidence,
        "he_attr": attributes,
        "he_mark": marks,
        "he_member_counts": torch.tensor(member_counts, dtype=torch.float32),
        "response_idx": view.response_idx,
    }
    return HypergraphView.from_object(graph, layout=view.layout)


def _cache_statistics(view: AttentionCacheView, *, tau: float) -> torch.Tensor:
    densities = []
    historical_masses = []
    prompt_masses = []
    response_masses = []
    prompt_fractions = []
    unresolved_mass = []
    response_tokens = view.response_tokens
    for flat_head in range(view.layout.flattened_heads):
        layer = flat_head // view.layout.heads
        head = flat_head % view.layout.heads
        for relative_center in range(response_tokens):
            row = flat_head * response_tokens + relative_center
            start = int(view.row_ptr[row])
            end = int(view.row_ptr[row + 1])
            row_values = view.values[start:end].to(torch.float64)
            row_columns = view.columns[start:end]
            keep = row_values > tau
            selected_values = row_values[keep]
            selected_columns = row_columns[keep]
            center = view.response_idx + relative_center
            historical_mass = selected_values.sum()
            prompt_mass = selected_values[selected_columns < view.response_idx].sum()
            response_mass = selected_values[
                (selected_columns >= view.response_idx) & (selected_columns < center)
            ].sum()
            densities.append(
                torch.tensor(selected_values.numel() / center, dtype=torch.float64)
            )
            historical_masses.append(historical_mass)
            prompt_masses.append(prompt_mass)
            response_masses.append(response_mass)
            prompt_fractions.append(
                prompt_mass / historical_mass
                if float(historical_mass) > 0.0
                else torch.tensor(0.0, dtype=torch.float64)
            )
            diagonal = view.diagonal[layer, head, center].to(torch.float64)
            unresolved_mass.append((1.0 - diagonal - historical_mass).clamp(0.0, 1.0))
    groups = (
        densities,
        historical_masses,
        prompt_masses,
        response_masses,
        prompt_fractions,
        unresolved_mass,
    )
    return torch.cat([_stats(torch.stack(group)) for group in groups])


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
