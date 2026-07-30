"""Unsupervised reconstruction and contrastive model for attention hypergraphs."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from hypergraph_anomaly_scoring import aggregate_response_score


def _mlp(input_dim: int, hidden_dim: int, output_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(input_dim, hidden_dim),
        nn.LayerNorm(hidden_dim),
        nn.ReLU(),
        nn.Linear(hidden_dim, output_dim),
    )


@dataclass
class HypergraphOutput:
    node_embedding: torch.Tensor
    hyperedge_embedding: torch.Tensor
    node_reconstruction: torch.Tensor
    hyperedge_reconstruction: torch.Tensor
    node_context: torch.Tensor
    node_has_context: torch.Tensor


@dataclass(frozen=True)
class LossWeights:
    node_reconstruction: float = 1.0
    hyperedge_reconstruction: float = 0.5
    incidence_reconstruction: float = 1.0
    contrastive: float = 0.2


@dataclass
class UnsupervisedLoss:
    total: torch.Tensor
    node_reconstruction: torch.Tensor
    hyperedge_reconstruction: torch.Tensor
    incidence_reconstruction: torch.Tensor
    contrastive: torch.Tensor


@dataclass(frozen=True)
class AnomalyWeights:
    node_reconstruction: float = 1.0
    incidence_reconstruction: float = 1.0
    context_mismatch: float = 0.5
    hyperedge_reconstruction: float = 0.5


@dataclass
class HypergraphAnomalyScores:
    node: torch.Tensor
    hyperedge: torch.Tensor
    response: float
    node_reconstruction: torch.Tensor
    incidence_reconstruction: torch.Tensor
    context_mismatch: torch.Tensor
    hyperedge_reconstruction: torch.Tensor


class HypergraphEncoderLayer(nn.Module):
    """Node -> hyperedge -> node propagation matching the existing project."""

    def __init__(
        self,
        hidden_dim: int,
        hyperedge_attr_dim: int,
        hyperedge_mark_dim: int,
    ) -> None:
        super().__init__()
        self.hyperedge_mark_dim = hyperedge_mark_dim
        self.node_to_edge = _mlp(
            hidden_dim + hyperedge_mark_dim,
            hidden_dim,
            hidden_dim,
        )
        self.edge_update = _mlp(
            hidden_dim + hyperedge_attr_dim,
            hidden_dim,
            hidden_dim,
        )
        self.edge_to_node = _mlp(hidden_dim, hidden_dim, hidden_dim)
        self.node_norm = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        nodes: torch.Tensor,
        incidence_index: torch.Tensor,
        hyperedge_attr: torch.Tensor,
        member_counts: torch.Tensor,
        hyperedge_mark: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        num_edges = hyperedge_attr.size(0)
        if incidence_index.numel() == 0 or num_edges == 0:
            empty_edges = nodes.new_zeros((num_edges, nodes.size(1)))
            return nodes, empty_edges

        node_ids, edge_ids = incidence_index
        member_nodes = nodes[node_ids]
        if self.hyperedge_mark_dim:
            if hyperedge_mark is None:
                marks = member_nodes.new_zeros(
                    (member_nodes.size(0), self.hyperedge_mark_dim)
                )
            else:
                marks = hyperedge_mark[edge_ids]
            member_nodes = torch.cat([member_nodes, marks], dim=-1)

        messages = self.node_to_edge(member_nodes)
        edge_mean = nodes.new_zeros((num_edges, messages.size(1)))
        edge_mean.index_add_(0, edge_ids, messages)
        edge_mean = edge_mean / member_counts.clamp_min(1.0).unsqueeze(-1)
        edges = self.edge_update(torch.cat([edge_mean, hyperedge_attr], dim=-1))

        incoming = self.edge_to_node(edges[edge_ids])
        node_update = torch.zeros_like(nodes)
        node_update.index_add_(0, node_ids, incoming)
        node_degree = torch.bincount(
            node_ids,
            minlength=nodes.size(0),
        ).to(nodes.dtype)
        node_update = node_update / node_degree.clamp_min(1.0).unsqueeze(-1)
        return self.node_norm(nodes + F.relu(node_update)), edges


class UnsupervisedHypergraphDetector(nn.Module):
    """Shared encoder with reconstruction and node-context scoring heads."""

    def __init__(
        self,
        node_dim: int,
        hyperedge_attr_dim: int,
        *,
        hyperedge_mark_dim: int = 0,
        hidden_dim: int = 128,
        num_layers: int = 2,
    ) -> None:
        super().__init__()
        if node_dim <= 0 or hidden_dim <= 0 or num_layers <= 0:
            raise ValueError("node_dim, hidden_dim and num_layers must be positive")
        if hyperedge_attr_dim < 0 or hyperedge_mark_dim < 0:
            raise ValueError("hyperedge dimensions must be non-negative")

        self.node_input = nn.Linear(node_dim, hidden_dim)
        self.layers = nn.ModuleList(
            HypergraphEncoderLayer(
                hidden_dim,
                hyperedge_attr_dim,
                hyperedge_mark_dim,
            )
            for _ in range(num_layers)
        )
        self.node_decoder = _mlp(hidden_dim, hidden_dim, node_dim)
        self.hyperedge_decoder = _mlp(
            hidden_dim,
            hidden_dim,
            hyperedge_attr_dim,
        )
        self.incidence_node = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.incidence_edge = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.context_node = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.context_edge = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.hidden_dim = hidden_dim

    def forward(
        self,
        x: torch.Tensor,
        incidence_index: torch.Tensor,
        hyperedge_attr: torch.Tensor,
        member_counts: torch.Tensor,
        hyperedge_mark: torch.Tensor | None = None,
    ) -> HypergraphOutput:
        nodes = F.relu(self.node_input(x))
        edges = nodes.new_zeros((hyperedge_attr.size(0), self.hidden_dim))
        for layer in self.layers:
            nodes, edges = layer(
                nodes,
                incidence_index,
                hyperedge_attr,
                member_counts,
                hyperedge_mark,
            )

        context = torch.zeros_like(nodes)
        has_context = torch.zeros(nodes.size(0), dtype=torch.bool, device=x.device)
        if incidence_index.numel() and edges.numel():
            node_ids, edge_ids = incidence_index
            context.index_add_(0, node_ids, edges[edge_ids])
            degree = torch.bincount(node_ids, minlength=nodes.size(0))
            has_context = degree > 0
            context = context / degree.clamp_min(1).to(x.dtype).unsqueeze(-1)

        return HypergraphOutput(
            node_embedding=nodes,
            hyperedge_embedding=edges,
            node_reconstruction=self.node_decoder(nodes),
            hyperedge_reconstruction=self.hyperedge_decoder(edges),
            node_context=context,
            node_has_context=has_context,
        )

    def incidence_logits(
        self,
        output: HypergraphOutput,
        node_ids: torch.Tensor,
        edge_ids: torch.Tensor,
    ) -> torch.Tensor:
        nodes = self.incidence_node(output.node_embedding[node_ids])
        edges = self.incidence_edge(output.hyperedge_embedding[edge_ids])
        return (nodes * edges).sum(dim=-1) / math.sqrt(self.hidden_dim)

    def context_logits(
        self,
        nodes: torch.Tensor,
        contexts: torch.Tensor,
    ) -> torch.Tensor:
        nodes = self.context_node(nodes)
        contexts = self.context_edge(contexts)
        return (nodes * contexts).sum(dim=-1) / math.sqrt(self.hidden_dim)


def _graph_value(graph: Any, key: str, default: Any = None) -> Any:
    if isinstance(graph, dict):
        return graph.get(key, default)
    return getattr(graph, key, default)


def _prepare_graph(
    model: nn.Module,
    graph: Any,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    device = next(model.parameters()).device
    x = _graph_value(graph, "x").detach().to(device=device, dtype=torch.float32)
    incidence = _graph_value(graph, "he_incidence_index")
    if incidence is None:
        incidence = _graph_value(graph, "he_index")
    incidence = incidence.detach().to(device=device, dtype=torch.long)
    hyperedge_attr = (
        _graph_value(graph, "he_attr")
        .detach()
        .to(
            device=device,
            dtype=torch.float32,
        )
    )
    member_counts = _graph_value(graph, "he_member_counts")
    if member_counts is None:
        member_counts = _graph_value(graph, "he_count")
    member_counts = member_counts.detach().to(device=device, dtype=torch.float32)
    hyperedge_mark = _graph_value(graph, "he_mark")
    if hyperedge_mark is not None:
        hyperedge_mark = hyperedge_mark.detach().to(
            device=device,
            dtype=torch.float32,
        )
    return x, incidence, hyperedge_attr, member_counts, hyperedge_mark


def _masked_rows(
    values: torch.Tensor,
    ratio: float,
    generator: torch.Generator | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if not 0.0 <= ratio <= 1.0:
        raise ValueError("mask ratios must be between zero and one")
    mask = torch.zeros(values.size(0), dtype=torch.bool, device=values.device)
    if values.size(0) and ratio > 0.0:
        count = max(1, round(values.size(0) * ratio))
        indices = torch.randperm(
            values.size(0),
            generator=generator,
            device="cpu",
        )[:count].to(values.device)
        mask[indices] = True
    masked = values.clone()
    masked[mask] = 0.0
    return masked, mask


def _negative_incidence_pairs(
    num_nodes: int,
    num_edges: int,
    incidence_index: torch.Tensor,
    generator: torch.Generator | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    device = incidence_index.device
    positive_pairs = {
        (int(node), int(edge))
        for node, edge in incidence_index.detach().cpu().t().tolist()
    }
    available = num_nodes * num_edges - len(positive_pairs)
    target = min(len(positive_pairs), available)
    if target <= 0:
        empty = torch.zeros(0, dtype=torch.long, device=device)
        return empty, empty

    negatives: set[tuple[int, int]] = set()
    attempts = 0
    max_attempts = max(100, target * 20)
    while len(negatives) < target and attempts < max_attempts:
        node = int(torch.randint(num_nodes, (), generator=generator).item())
        edge = int(torch.randint(num_edges, (), generator=generator).item())
        pair = (node, edge)
        if pair not in positive_pairs:
            negatives.add(pair)
        attempts += 1

    if len(negatives) < target:
        for node in range(num_nodes):
            for edge in range(num_edges):
                pair = (node, edge)
                if pair not in positive_pairs:
                    negatives.add(pair)
                if len(negatives) == target:
                    break
            if len(negatives) == target:
                break

    pairs = sorted(negatives)
    return (
        torch.tensor([pair[0] for pair in pairs], device=device),
        torch.tensor([pair[1] for pair in pairs], device=device),
    )


def compute_unsupervised_objective(
    model: UnsupervisedHypergraphDetector,
    graph: Any,
    *,
    node_mask_ratio: float = 0.15,
    hyperedge_mask_ratio: float = 0.15,
    weights: LossWeights | None = None,
    generator: torch.Generator | None = None,
) -> UnsupervisedLoss:
    """Compute label-free denoising, incidence, and local-context objectives."""
    weights = weights or LossWeights()
    x, incidence, edge_attr, counts, edge_mark = _prepare_graph(model, graph)
    masked_x, node_mask = _masked_rows(x, node_mask_ratio, generator)
    masked_edge_attr, edge_mask = _masked_rows(
        edge_attr,
        hyperedge_mask_ratio,
        generator,
    )
    output = model(masked_x, incidence, masked_edge_attr, counts, edge_mark)

    node_error = (output.node_reconstruction - x).pow(2).mean(dim=-1)
    node_loss = node_error[node_mask].mean() if node_mask.any() else node_error.mean()

    zero = node_loss.new_zeros(())
    if edge_attr.size(0):
        edge_error = (output.hyperedge_reconstruction - edge_attr).pow(2).mean(dim=-1)
        edge_loss = (
            edge_error[edge_mask].mean() if edge_mask.any() else edge_error.mean()
        )
    else:
        edge_loss = zero

    if incidence.numel() and output.hyperedge_embedding.size(0):
        positive_logits = model.incidence_logits(output, incidence[0], incidence[1])
        positive_loss = F.binary_cross_entropy_with_logits(
            positive_logits,
            torch.ones_like(positive_logits),
        )
        negative_nodes, negative_edges = _negative_incidence_pairs(
            x.size(0),
            edge_attr.size(0),
            incidence,
            generator,
        )
        if negative_nodes.numel():
            negative_logits = model.incidence_logits(
                output,
                negative_nodes,
                negative_edges,
            )
            negative_loss = F.binary_cross_entropy_with_logits(
                negative_logits,
                torch.zeros_like(negative_logits),
            )
            incidence_loss = 0.5 * (positive_loss + negative_loss)
        else:
            incidence_loss = positive_loss
    else:
        incidence_loss = zero

    valid_nodes = torch.nonzero(output.node_has_context, as_tuple=False).flatten()
    if valid_nodes.numel() >= 2:
        node_embeddings = output.node_embedding[valid_nodes]
        contexts = output.node_context[valid_nodes]
        shift = int(
            torch.randint(
                1,
                valid_nodes.numel(),
                (),
                generator=generator,
            ).item()
        )
        positive_logits = model.context_logits(node_embeddings, contexts)
        negative_logits = model.context_logits(
            node_embeddings,
            contexts.roll(shift, dims=0),
        )
        contrastive_loss = 0.5 * (
            F.binary_cross_entropy_with_logits(
                positive_logits,
                torch.ones_like(positive_logits),
            )
            + F.binary_cross_entropy_with_logits(
                negative_logits,
                torch.zeros_like(negative_logits),
            )
        )
    else:
        contrastive_loss = zero

    total = (
        weights.node_reconstruction * node_loss
        + weights.hyperedge_reconstruction * edge_loss
        + weights.incidence_reconstruction * incidence_loss
        + weights.contrastive * contrastive_loss
    )
    return UnsupervisedLoss(
        total=total,
        node_reconstruction=node_loss,
        hyperedge_reconstruction=edge_loss,
        incidence_reconstruction=incidence_loss,
        contrastive=contrastive_loss,
    )


def _masked_reconstruction_errors(
    model: UnsupervisedHypergraphDetector,
    x: torch.Tensor,
    incidence: torch.Tensor,
    edge_attr: torch.Tensor,
    counts: torch.Tensor,
    edge_mark: torch.Tensor | None,
    folds: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    if folds <= 0:
        raise ValueError("reconstruction_folds must be positive")

    node_errors = x.new_zeros(x.size(0))
    node_fold_count = min(folds, max(1, x.size(0)))
    node_partition = torch.arange(x.size(0), device=x.device) % node_fold_count
    for fold in range(node_fold_count):
        mask = node_partition == fold
        masked_x = x.clone()
        masked_x[mask] = 0.0
        masked_output = model(masked_x, incidence, edge_attr, counts, edge_mark)
        node_errors[mask] = (
            (masked_output.node_reconstruction[mask] - x[mask]).pow(2).mean(dim=-1)
        )

    edge_errors = x.new_zeros(edge_attr.size(0))
    if edge_attr.size(0) and edge_attr.size(1):
        edge_fold_count = min(folds, edge_attr.size(0))
        edge_partition = (
            torch.arange(edge_attr.size(0), device=x.device) % edge_fold_count
        )
        for fold in range(edge_fold_count):
            mask = edge_partition == fold
            masked_edge_attr = edge_attr.clone()
            masked_edge_attr[mask] = 0.0
            masked_output = model(
                x,
                incidence,
                masked_edge_attr,
                counts,
                edge_mark,
            )
            edge_errors[mask] = (
                (masked_output.hyperedge_reconstruction[mask] - edge_attr[mask])
                .pow(2)
                .mean(dim=-1)
            )
    return node_errors, edge_errors


@torch.no_grad()
def score_hypergraph(
    model: UnsupervisedHypergraphDetector,
    graph: Any,
    *,
    weights: AnomalyWeights | None = None,
    response_mode: str = "topk_mean",
    top_k: int = 3,
    reconstruction_folds: int = 4,
) -> HypergraphAnomalyScores:
    """Return token, hyperedge, and response anomaly scores without labels."""
    weights = weights or AnomalyWeights()
    was_training = model.training
    model.eval()
    x, incidence, edge_attr, counts, edge_mark = _prepare_graph(model, graph)
    output = model(x, incidence, edge_attr, counts, edge_mark)

    node_reconstruction, edge_reconstruction = _masked_reconstruction_errors(
        model,
        x,
        incidence,
        edge_attr,
        counts,
        edge_mark,
        reconstruction_folds,
    )
    incidence_by_node = x.new_zeros(x.size(0))
    incidence_by_edge = x.new_zeros(edge_attr.size(0))

    if incidence.numel() and output.hyperedge_embedding.size(0):
        incidence_error = F.softplus(
            -model.incidence_logits(output, incidence[0], incidence[1])
        )
        incidence_by_node.index_add_(0, incidence[0], incidence_error)
        node_degree = torch.bincount(incidence[0], minlength=x.size(0))
        incidence_by_node /= node_degree.clamp_min(1).to(x.dtype)

        incidence_by_edge.index_add_(0, incidence[1], incidence_error)
        incidence_by_edge /= counts.clamp_min(1.0)

    context_mismatch = torch.ones(x.size(0), device=x.device)
    valid = output.node_has_context
    if valid.any():
        context_logits = model.context_logits(
            output.node_embedding[valid],
            output.node_context[valid],
        )
        context_mismatch[valid] = F.softplus(-context_logits)

    node_scores = (
        weights.node_reconstruction * node_reconstruction
        + weights.incidence_reconstruction * incidence_by_node
        + weights.context_mismatch * context_mismatch
    )

    if edge_attr.size(0):
        member_node_error = x.new_zeros(edge_attr.size(0))
        if incidence.numel():
            member_node_error.index_add_(
                0,
                incidence[1],
                node_reconstruction[incidence[0]],
            )
            member_node_error /= counts.clamp_min(1.0)
        hyperedge_scores = (
            weights.hyperedge_reconstruction * edge_reconstruction
            + weights.incidence_reconstruction * incidence_by_edge
            + weights.node_reconstruction * member_node_error
        )
    else:
        hyperedge_scores = x.new_zeros(0)

    response_idx = _graph_value(graph, "response_idx")
    if torch.is_tensor(response_idx):
        response_idx = int(response_idx.reshape(-1)[0].item())
    else:
        response_idx = int(response_idx)
    response_score = aggregate_response_score(
        node_scores.detach().cpu().tolist(),
        response_idx,
        mode=response_mode,
        top_k=top_k,
    )

    if was_training:
        model.train()
    return HypergraphAnomalyScores(
        node=node_scores,
        hyperedge=hyperedge_scores,
        response=response_score,
        node_reconstruction=node_reconstruction,
        incidence_reconstruction=incidence_by_node,
        context_mismatch=context_mismatch,
        hyperedge_reconstruction=edge_reconstruction,
    )
