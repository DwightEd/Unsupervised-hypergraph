"""Parameter-free one-hop features for the attributed-graph ablation."""

from __future__ import annotations

from typing import Any

import torch


def _weighted_messages(
    source: torch.Tensor,
    source_ids: torch.Tensor,
    destinations: torch.Tensor,
    weights: torch.Tensor,
) -> torch.Tensor:
    output = source.new_zeros(source.shape)
    mass = weights.new_zeros(source.size(0))
    if destinations.numel():
        output.index_add_(
            0,
            destinations,
            source[source_ids] * weights.unsqueeze(1),
        )
        mass.index_add_(0, destinations, weights)
    return output / mass.clamp_min(1e-12).unsqueeze(1)


def assemble_node_features(
    graph: dict[str, Any],
    base_features: torch.Tensor,
    *,
    variant: str,
) -> torch.Tensor:
    """Return attention-only features or append past/future graph messages."""

    if base_features.ndim != 2:
        raise ValueError("base_features must have shape [response_tokens, features]")
    if base_features.size(0) != int(graph["response_tokens"]):
        raise ValueError("base_features do not align with response nodes")
    if variant == "attention_only":
        return base_features
    if variant != "attribute_graph":
        raise ValueError("variant must be attention_only or attribute_graph")
    edge_index = torch.as_tensor(graph["edge_index"]).to(
        device=base_features.device, dtype=torch.long
    )
    weights = torch.as_tensor(graph["edge_weight"]).to(
        device=base_features.device, dtype=base_features.dtype
    )
    if edge_index.shape != (2, weights.numel()):
        raise ValueError("edge_index and edge_weight do not align")
    sources, destinations = edge_index
    past = _weighted_messages(
        base_features,
        sources,
        destinations,
        weights,
    )
    future = _weighted_messages(
        base_features,
        destinations,
        sources,
        weights,
    )
    return torch.cat([base_features, past, future], dim=1)


__all__ = ["assemble_node_features"]
