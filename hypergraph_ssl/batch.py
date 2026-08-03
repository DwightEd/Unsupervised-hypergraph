"""Validated disjoint batching for label-free attention hypergraphs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from .data import FORBIDDEN_TRAINING_KEYS, GRAPH_SCHEMA


@dataclass
class HypergraphBatch:
    node_attention: torch.Tensor
    node_position: torch.Tensor
    node_type: torch.Tensor
    response_mask: torch.Tensor
    incidence_index: torch.Tensor
    incidence_weight: torch.Tensor
    edge_layer: torch.Tensor
    edge_head: torch.Tensor
    edge_position: torch.Tensor
    node_graph: torch.Tensor
    edge_graph: torch.Tensor
    node_ptr: torch.Tensor
    edge_ptr: torch.Tensor
    token_self_reliance: torch.Tensor
    response_self_reliance: torch.Tensor
    response_ids: tuple[str, ...]

    @property
    def num_graphs(self) -> int:
        return len(self.response_ids)

    def to(self, device: torch.device | str) -> "HypergraphBatch":
        values = {
            name: value.to(device) if torch.is_tensor(value) else value
            for name, value in vars(self).items()
        }
        return HypergraphBatch(**values)


def _validated_graph(graph: dict[str, Any]) -> dict[str, Any]:
    leaked = set(graph) & FORBIDDEN_TRAINING_KEYS
    if leaked:
        raise ValueError(f"training graph contains forbidden keys: {sorted(leaked)}")
    if graph.get("schema") != GRAPH_SCHEMA:
        raise ValueError("unsupported training graph schema")
    node_attention = torch.as_tensor(graph["node_attention"]).to(torch.float32)
    incidence = torch.as_tensor(graph["incidence_index"]).to(torch.long)
    weights = torch.as_tensor(graph["incidence_weight"]).flatten().to(torch.float32)
    layers = torch.as_tensor(graph["edge_layer"]).flatten().to(torch.long)
    heads = torch.as_tensor(graph["edge_head"]).flatten().to(torch.long)
    centers = torch.as_tensor(graph["edge_center"]).flatten().to(torch.long)
    response_idx = int(graph["response_idx"])
    token_anchor = torch.as_tensor(graph["token_self_reliance"]).to(torch.float32)
    edge_count = int(layers.numel())
    if node_attention.ndim != 2 or node_attention.size(0) < 2:
        raise ValueError("node_attention must have shape [tokens, channels]")
    if not 0 < response_idx < node_attention.size(0):
        raise ValueError("response_idx must split prompt and response tokens")
    if incidence.ndim != 2 or incidence.size(0) != 2:
        raise ValueError("incidence_index must have shape [2, incidences]")
    if weights.numel() != incidence.size(1):
        raise ValueError("incidence weights do not align with incidence_index")
    if heads.shape != layers.shape or centers.shape != layers.shape:
        raise ValueError("hyperedge metadata does not align")
    if token_anchor.shape != (node_attention.size(0) - response_idx,):
        raise ValueError("token semantic anchor does not align with response")
    tensors = (node_attention, weights, token_anchor)
    if any(not torch.isfinite(value).all() for value in tensors):
        raise ValueError("training graph contains non-finite values")
    if weights.numel() and bool(((weights < 0) | (weights > 1)).any()):
        raise ValueError("incidence weights must lie in [0, 1]")
    if incidence.numel():
        if int(incidence[0].min()) < 0 or int(incidence[0].max()) >= node_attention.size(0):
            raise ValueError("incidence contains an invalid node")
        if int(incidence[1].min()) < 0 or int(incidence[1].max()) >= edge_count:
            raise ValueError("incidence contains an invalid hyperedge")
    return {
        **graph,
        "node_attention": node_attention,
        "incidence_index": incidence,
        "incidence_weight": weights,
        "edge_layer": layers,
        "edge_head": heads,
        "edge_center": centers,
        "token_self_reliance": token_anchor,
        "response_idx": response_idx,
    }


def collate_graphs(graphs: list[dict[str, Any]]) -> HypergraphBatch:
    if not graphs:
        raise ValueError("at least one graph is required")
    prepared = [_validated_graph(graph) for graph in graphs]
    dimensions = {int(graph["node_attention"].size(1)) for graph in prepared}
    if len(dimensions) != 1:
        raise ValueError("graphs use inconsistent node attention dimensions")

    node_sizes = torch.tensor(
        [graph["node_attention"].size(0) for graph in prepared],
        dtype=torch.long,
    )
    edge_sizes = torch.tensor(
        [graph["edge_layer"].numel() for graph in prepared],
        dtype=torch.long,
    )
    node_ptr = torch.cat([torch.zeros(1, dtype=torch.long), node_sizes.cumsum(0)])
    edge_ptr = torch.cat([torch.zeros(1, dtype=torch.long), edge_sizes.cumsum(0)])
    node_graph = torch.repeat_interleave(torch.arange(len(prepared)), node_sizes)
    edge_graph = torch.repeat_interleave(torch.arange(len(prepared)), edge_sizes)

    incidence_parts = []
    node_positions = []
    node_types = []
    response_masks = []
    edge_positions = []
    for index, graph in enumerate(prepared):
        incidence = graph["incidence_index"].clone()
        incidence[0] += node_ptr[index]
        incidence[1] += edge_ptr[index]
        incidence_parts.append(incidence)
        nodes = int(node_sizes[index])
        positions = torch.arange(nodes, dtype=torch.float32) / max(nodes - 1, 1)
        response_mask = torch.arange(nodes) >= graph["response_idx"]
        node_positions.append(positions)
        node_types.append(response_mask.to(torch.float32))
        response_masks.append(response_mask)
        edge_positions.append(graph["edge_center"].to(torch.float32) / max(nodes - 1, 1))

    return HypergraphBatch(
        node_attention=torch.cat([graph["node_attention"] for graph in prepared]),
        node_position=torch.cat(node_positions),
        node_type=torch.cat(node_types),
        response_mask=torch.cat(response_masks),
        incidence_index=torch.cat(incidence_parts, dim=1),
        incidence_weight=torch.cat([graph["incidence_weight"] for graph in prepared]),
        edge_layer=torch.cat([graph["edge_layer"] for graph in prepared]),
        edge_head=torch.cat([graph["edge_head"] for graph in prepared]),
        edge_position=torch.cat(edge_positions),
        node_graph=node_graph,
        edge_graph=edge_graph,
        node_ptr=node_ptr,
        edge_ptr=edge_ptr,
        token_self_reliance=torch.cat(
            [graph["token_self_reliance"] for graph in prepared]
        ),
        response_self_reliance=torch.tensor(
            [float(graph["response_self_reliance"]) for graph in prepared],
            dtype=torch.float32,
        ),
        response_ids=tuple(str(graph["response_id"]) for graph in prepared),
    )


__all__ = ["HypergraphBatch", "collate_graphs"]
