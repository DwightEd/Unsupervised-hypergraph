"""Weighted token-hyperedge encoder without handcrafted graph statistics."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn

from .batch import HypergraphBatch


@dataclass
class EncodedHypergraphs:
    node: torch.Tensor
    hyperedge: torch.Tensor
    response_token: torch.Tensor
    graph: torch.Tensor


class WeightedHypergraphLayer(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        dropout: float,
        aggregation_chunk_size: int,
    ) -> None:
        super().__init__()
        self.node_message = nn.Linear(hidden_dim, hidden_dim)
        self.edge_update = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.edge_message = nn.Linear(hidden_dim, hidden_dim)
        self.node_update = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.edge_norm = nn.LayerNorm(hidden_dim)
        self.node_norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.aggregation_chunk_size = aggregation_chunk_size

    @staticmethod
    def _weighted_aggregates(
        source: torch.Tensor,
        source_ids: torch.Tensor,
        destinations: torch.Tensor,
        weights: torch.Tensor,
        output_size: int,
        chunk_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        summed = source.new_zeros((output_size, source.size(1)))
        mass = weights.new_zeros(output_size)
        if destinations.numel():
            for start in range(0, destinations.numel(), chunk_size):
                stop = min(start + chunk_size, destinations.numel())
                chunk_destinations = destinations[start:stop]
                chunk_weights = weights[start:stop]
                chunk_messages = source[source_ids[start:stop]]
                summed.index_add_(
                    0,
                    chunk_destinations,
                    chunk_messages * chunk_weights.unsqueeze(1),
                )
                mass.index_add_(0, chunk_destinations, chunk_weights)
        mean = summed / mass.clamp_min(1e-6).unsqueeze(1)
        return summed, mean

    def forward(
        self,
        node: torch.Tensor,
        edge: torch.Tensor,
        incidence: torch.Tensor,
        weights: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        node_ids, edge_ids = incidence
        node_messages = self.node_message(node)
        edge_sum, edge_mean = self._weighted_aggregates(
            node_messages,
            node_ids,
            edge_ids,
            weights,
            edge.size(0),
            self.aggregation_chunk_size,
        )
        edge_delta = self.edge_update(torch.cat([edge, edge_sum, edge_mean], dim=1))
        edge = self.edge_norm(edge + self.dropout(edge_delta))

        edge_messages = self.edge_message(edge)
        node_sum, node_mean = self._weighted_aggregates(
            edge_messages,
            edge_ids,
            node_ids,
            weights,
            node.size(0),
            self.aggregation_chunk_size,
        )
        node_delta = self.node_update(torch.cat([node, node_sum, node_mean], dim=1))
        node = self.node_norm(node + self.dropout(node_delta))
        return node, edge


def _graph_mean(
    values: torch.Tensor, graph_ids: torch.Tensor, count: int
) -> torch.Tensor:
    output = values.new_zeros((count, values.size(1)))
    output.index_add_(0, graph_ids, values)
    sizes = torch.bincount(graph_ids, minlength=count).clamp_min(1)
    return output / sizes.to(values.dtype).unsqueeze(1)


def _graph_max(
    values: torch.Tensor, graph_ids: torch.Tensor, count: int
) -> torch.Tensor:
    output = values.new_full((count, values.size(1)), -torch.inf)
    indices = graph_ids.unsqueeze(1).expand_as(values)
    output.scatter_reduce_(0, indices, values, reduce="amax", include_self=True)
    return torch.where(torch.isfinite(output), output, torch.zeros_like(output))


class WeightedHypergraphEncoder(nn.Module):
    def __init__(
        self,
        *,
        node_input_dim: int,
        attention_layers: int,
        attention_heads: int,
        hidden_dim: int = 128,
        embedding_dim: int = 64,
        message_passing_steps: int = 2,
        dropout: float = 0.1,
        aggregation_chunk_size: int = 250_000,
    ) -> None:
        super().__init__()
        if (
            min(
                node_input_dim,
                attention_layers,
                attention_heads,
                hidden_dim,
                embedding_dim,
            )
            <= 0
        ):
            raise ValueError("model dimensions must be positive")
        if message_passing_steps < 0:
            raise ValueError("message_passing_steps must be non-negative")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must lie in [0, 1)")
        if aggregation_chunk_size <= 0:
            raise ValueError("aggregation_chunk_size must be positive")
        metadata_dim = max(4, hidden_dim // 8)
        self.config = {
            "node_input_dim": node_input_dim,
            "attention_layers": attention_layers,
            "attention_heads": attention_heads,
            "hidden_dim": hidden_dim,
            "embedding_dim": embedding_dim,
            "message_passing_steps": message_passing_steps,
            "dropout": dropout,
            "aggregation_chunk_size": aggregation_chunk_size,
        }
        self.node_projection = nn.Sequential(
            nn.Linear(node_input_dim + 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.layer_embedding = nn.Embedding(attention_layers, metadata_dim)
        self.head_embedding = nn.Embedding(attention_heads, metadata_dim)
        self.edge_projection = nn.Sequential(
            nn.Linear(metadata_dim * 2 + 1, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.message_passing = nn.ModuleList(
            [
                WeightedHypergraphLayer(
                    hidden_dim,
                    dropout,
                    aggregation_chunk_size,
                )
                for _ in range(message_passing_steps)
            ]
        )
        self.graph_context_projection = nn.Sequential(
            nn.Linear(hidden_dim * 6, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.token_projection = nn.Sequential(
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, embedding_dim),
        )
        self.graph_projection = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, embedding_dim),
        )
        self.incidence_decoder = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def encode(
        self,
        batch: HypergraphBatch,
        *,
        incidence_weight: torch.Tensor | None = None,
    ) -> EncodedHypergraphs:
        weights = (
            batch.incidence_weight if incidence_weight is None else incidence_weight
        )
        if weights.shape != batch.incidence_weight.shape:
            raise ValueError("replacement incidence weights have the wrong shape")
        node_input = torch.cat(
            [
                batch.node_attention,
                batch.node_position.unsqueeze(1),
                batch.node_type.unsqueeze(1),
            ],
            dim=1,
        )
        node = self.node_projection(node_input)
        edge_input = torch.cat(
            [
                self.layer_embedding(batch.edge_layer),
                self.head_embedding(batch.edge_head),
                batch.edge_position.unsqueeze(1),
            ],
            dim=1,
        )
        edge = self.edge_projection(edge_input)
        for layer in self.message_passing:
            node, edge = layer(node, edge, batch.incidence_index, weights)

        prompt_mask = ~batch.response_mask
        prompt_node = node[prompt_mask]
        prompt_graph = batch.node_graph[prompt_mask]
        prompt_mean = _graph_mean(prompt_node, prompt_graph, batch.num_graphs)
        prompt_max = _graph_max(prompt_node, prompt_graph, batch.num_graphs)

        response_node = node[batch.response_mask]
        response_graph = batch.node_graph[batch.response_mask]
        response_mean = _graph_mean(response_node, response_graph, batch.num_graphs)
        response_max = _graph_max(response_node, response_graph, batch.num_graphs)
        edge_mean = _graph_mean(edge, batch.edge_graph, batch.num_graphs)
        edge_max = _graph_max(edge, batch.edge_graph, batch.num_graphs)
        graph_context = self.graph_context_projection(
            torch.cat(
                [
                    prompt_mean,
                    prompt_max,
                    response_mean,
                    response_max,
                    edge_mean,
                    edge_max,
                ],
                dim=1,
            )
        )
        token_context = torch.cat(
            [
                response_node,
                prompt_mean[response_graph],
                response_mean[response_graph],
                response_node - response_mean[response_graph],
            ],
            dim=1,
        )
        return EncodedHypergraphs(
            node=node,
            hyperedge=edge,
            response_token=self.token_projection(token_context),
            graph=self.graph_projection(graph_context),
        )

    def reconstruct_incidence(
        self,
        batch: HypergraphBatch,
        encoded: EncodedHypergraphs,
        *,
        selected: torch.Tensor | None = None,
    ) -> torch.Tensor:
        node_ids, edge_ids = batch.incidence_index
        if selected is not None:
            if selected.dtype != torch.bool or selected.shape != node_ids.shape:
                raise ValueError("selected incidences must be an aligned boolean mask")
            node_ids = node_ids[selected]
            edge_ids = edge_ids[selected]
        endpoints = torch.cat(
            [encoded.node[node_ids], encoded.hyperedge[edge_ids]],
            dim=1,
        )
        return torch.sigmoid(self.incidence_decoder(endpoints).flatten())


__all__ = [
    "EncodedHypergraphs",
    "WeightedHypergraphEncoder",
    "WeightedHypergraphLayer",
]
