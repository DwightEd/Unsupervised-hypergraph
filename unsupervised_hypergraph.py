"""Label-free one-class anomaly detection on the original HyperCHARM model.

This module deliberately does not define a second hypergraph encoder.  Instead,
``HyperCHARMEmbeddingAdapter`` observes the output of the last message-passing
layer in ``train_hypergraph.HyperCHARM`` with a forward hook.  Its original
node-to-hyperedge-to-node equations and parameter structure are preserved while
the unused PyG base class is replaced by ``torch.nn.Module``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from hypergraph_anomaly_scoring import aggregate_response_score


@dataclass
class HypergraphData:
    """Small label-free data container matching ``HyperCHARM.forward``."""

    x: torch.Tensor
    he_index: torch.Tensor
    he_attr: torch.Tensor
    he_mark: torch.Tensor
    he_count: torch.Tensor
    response_idx: int

    def to(self, device: torch.device | str) -> "HypergraphData":
        return HypergraphData(
            x=self.x.to(device),
            he_index=self.he_index.to(device),
            he_attr=self.he_attr.to(device),
            he_mark=self.he_mark.to(device),
            he_count=self.he_count.to(device),
            response_idx=self.response_idx,
        )


@dataclass
class DisjointHypergraphBatch:
    """A disjoint union of graphs with explicit graph/response boundaries."""

    x: torch.Tensor
    he_index: torch.Tensor
    he_attr: torch.Tensor
    he_mark: torch.Tensor
    he_count: torch.Tensor
    node_ptr: torch.Tensor
    edge_ptr: torch.Tensor
    response_starts: torch.Tensor
    node_graph: torch.Tensor
    edge_graph: torch.Tensor

    @property
    def num_graphs(self) -> int:
        return int(self.response_starts.numel())

    def to(self, device: torch.device | str) -> "DisjointHypergraphBatch":
        return DisjointHypergraphBatch(
            x=self.x.to(device),
            he_index=self.he_index.to(device),
            he_attr=self.he_attr.to(device),
            he_mark=self.he_mark.to(device),
            he_count=self.he_count.to(device),
            node_ptr=self.node_ptr.to(device),
            edge_ptr=self.edge_ptr.to(device),
            response_starts=self.response_starts.to(device),
            node_graph=self.node_graph.to(device),
            edge_graph=self.edge_graph.to(device),
        )


@dataclass(frozen=True)
class ReferenceDistribution:
    """Fixed robust center and per-dimension scale for one-class scoring."""

    center: torch.Tensor
    scale: torch.Tensor

    def to(self, device: torch.device | str) -> "ReferenceDistribution":
        return ReferenceDistribution(
            center=self.center.to(device),
            scale=self.scale.to(device),
        )


@dataclass(frozen=True)
class LossWeights:
    """Weights for the robust one-class objective."""

    core: float = 1.0
    ranking: float = 1.0
    consistency: float = 0.1
    variance: float = 0.1


@dataclass
class UnsupervisedLoss:
    total: torch.Tensor
    core: torch.Tensor
    ranking: torch.Tensor
    consistency: torch.Tensor
    variance: torch.Tensor
    clean_distance: torch.Tensor
    corrupted_distance: torch.Tensor


@dataclass
class HypergraphAnomalyScores:
    node: torch.Tensor
    hyperedge: torch.Tensor
    response: float


class HyperCHARMEmbeddingAdapter(nn.Module):
    """Expose HyperCHARM embeddings without changing its forward computation.

    The hook is read-only: it returns exactly the tensor produced by the final
    original ``HyperCharm`` layer.  The original prediction head is still
    executed by ``HyperCHARM.forward`` but is not used by the one-class loss.
    """

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        layers = getattr(model, "layers", None)
        if layers is None or len(layers) == 0:
            raise TypeError("model must expose at least one message-passing layer")
        self.model = model
        self._latest_embedding: torch.Tensor | None = None
        self._hook = layers[-1].register_forward_hook(self._capture_embedding)

    def _capture_embedding(
        self,
        _module: nn.Module,
        _inputs: tuple[Any, ...],
        output: Any,
    ) -> None:
        if not torch.is_tensor(output) or output.ndim != 2:
            raise TypeError("the final HyperCHARM layer must return a 2-D tensor")
        self._latest_embedding = output

    def forward(self, graph: HypergraphData) -> torch.Tensor:
        self._latest_embedding = None
        _ = self.model(graph)
        if self._latest_embedding is None:
            raise RuntimeError("the HyperCHARM embedding hook did not run")
        return self._latest_embedding

    def close(self) -> None:
        self._hook.remove()


def _graph_value(graph: Any, key: str, default: Any = None) -> Any:
    if isinstance(graph, dict):
        return graph.get(key, default)
    return getattr(graph, key, default)


def _model_device(model: nn.Module) -> torch.device:
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cpu")


def prepare_graph(model: nn.Module, graph: Any) -> HypergraphData:
    """Create the exact label-free input consumed by the original model."""

    device = _model_device(model)
    raw_x = _graph_value(graph, "x")
    raw_incidence = _graph_value(graph, "he_incidence_index")
    if raw_incidence is None:
        raw_incidence = _graph_value(graph, "he_index")
    raw_edge_attr = _graph_value(graph, "he_attr")
    raw_counts = _graph_value(graph, "he_member_counts")
    if raw_counts is None:
        raw_counts = _graph_value(graph, "he_count")
    raw_marks = _graph_value(graph, "he_mark")
    raw_response_idx = _graph_value(graph, "response_idx")

    required = {
        "x": raw_x,
        "he_incidence_index/he_index": raw_incidence,
        "he_attr": raw_edge_attr,
        "he_member_counts/he_count": raw_counts,
        "response_idx": raw_response_idx,
    }
    missing = [name for name, value in required.items() if value is None]
    if missing:
        raise KeyError("missing hypergraph fields: " + ", ".join(missing))

    x = torch.as_tensor(raw_x).detach().to(device=device, dtype=torch.float32)
    incidence = (
        torch.as_tensor(raw_incidence)
        .detach()
        .to(device=device, dtype=torch.long)
    )
    edge_attr = (
        torch.as_tensor(raw_edge_attr)
        .detach()
        .to(device=device, dtype=torch.float32)
    )
    counts = (
        torch.as_tensor(raw_counts)
        .detach()
        .to(device=device, dtype=torch.float32)
        .flatten()
    )
    response_idx = int(torch.as_tensor(raw_response_idx).reshape(-1)[0].item())

    if x.ndim != 2 or x.size(0) == 0:
        raise ValueError("x must have shape [num_nodes, node_dim] with nodes")
    if incidence.ndim != 2 or incidence.size(0) != 2:
        raise ValueError("he_incidence_index must have shape [2, incidences]")
    if edge_attr.ndim != 2:
        raise ValueError("he_attr must have shape [num_edges, edge_dim]")
    if counts.numel() != edge_attr.size(0):
        raise ValueError("he_member_counts must have one value per hyperedge")
    if not 0 <= response_idx < x.size(0):
        raise ValueError("response_idx must point to a non-empty response")

    if raw_marks is None:
        marks = x.new_zeros((edge_attr.size(0), 2))
    else:
        marks = (
            torch.as_tensor(raw_marks)
            .detach()
            .to(device=device, dtype=torch.float32)
        )
    if marks.ndim != 2 or marks.shape != (edge_attr.size(0), 2):
        raise ValueError("he_mark must have shape [num_edges, 2]")

    if incidence.numel():
        if int(incidence[0].min()) < 0 or int(incidence[0].max()) >= x.size(0):
            raise ValueError("incidence contains an invalid node id")
        if (
            int(incidence[1].min()) < 0
            or int(incidence[1].max()) >= edge_attr.size(0)
        ):
            raise ValueError("incidence contains an invalid hyperedge id")

    return HypergraphData(
        x=x,
        he_index=incidence,
        he_attr=edge_attr,
        he_mark=marks,
        he_count=counts,
        response_idx=response_idx,
    )


def collate_hypergraphs(
    model: nn.Module,
    graphs: list[Any],
) -> DisjointHypergraphBatch:
    """Concatenate graphs after offsetting node and hyperedge identifiers."""

    if not graphs:
        raise ValueError("at least one graph is required for collation")
    prepared = [
        graph if isinstance(graph, HypergraphData) else prepare_graph(model, graph)
        for graph in graphs
    ]
    device = prepared[0].x.device
    if any(graph.x.device != device for graph in prepared):
        raise ValueError("all graphs must be on the same device")

    node_sizes = torch.tensor(
        [graph.x.size(0) for graph in prepared],
        dtype=torch.long,
        device=device,
    )
    edge_sizes = torch.tensor(
        [graph.he_attr.size(0) for graph in prepared],
        dtype=torch.long,
        device=device,
    )
    node_ptr = torch.cat([node_sizes.new_zeros(1), node_sizes.cumsum(0)])
    edge_ptr = torch.cat([edge_sizes.new_zeros(1), edge_sizes.cumsum(0)])
    incidence_parts: list[torch.Tensor] = []
    for index, graph in enumerate(prepared):
        incidence = graph.he_index.clone()
        incidence[0] += node_ptr[index]
        incidence[1] += edge_ptr[index]
        incidence_parts.append(incidence)

    response_starts = node_ptr[:-1] + torch.tensor(
        [graph.response_idx for graph in prepared],
        dtype=torch.long,
        device=device,
    )
    graph_ids = torch.arange(len(prepared), dtype=torch.long, device=device)
    return DisjointHypergraphBatch(
        x=torch.cat([graph.x for graph in prepared]),
        he_index=torch.cat(incidence_parts, dim=1),
        he_attr=torch.cat([graph.he_attr for graph in prepared]),
        he_mark=torch.cat([graph.he_mark for graph in prepared]),
        he_count=torch.cat([graph.he_count for graph in prepared]),
        node_ptr=node_ptr,
        edge_ptr=edge_ptr,
        response_starts=response_starts,
        node_graph=torch.repeat_interleave(graph_ids, node_sizes),
        edge_graph=torch.repeat_interleave(graph_ids, edge_sizes),
    )


def robust_reference_distribution(
    embeddings: torch.Tensor,
    *,
    epsilon: float = 1e-3,
) -> ReferenceDistribution:
    """Fit a coordinate-wise median/MAD reference without labels."""

    if embeddings.ndim != 2 or embeddings.size(0) == 0:
        raise ValueError("embeddings must have shape [tokens, dimensions]")
    if epsilon <= 0:
        raise ValueError("epsilon must be positive")
    values = embeddings.detach().to(dtype=torch.float32)
    center = values.median(dim=0).values
    mad = (values - center).abs().median(dim=0).values * 1.4826
    standard_deviation = values.std(dim=0, unbiased=False)
    scale = torch.where(mad > epsilon, mad, standard_deviation)
    scale = scale.clamp_min(epsilon)
    return ReferenceDistribution(center=center, scale=scale)


def one_class_distance(
    embeddings: torch.Tensor,
    reference: ReferenceDistribution,
) -> torch.Tensor:
    """Return the mean squared robust z-distance for every node."""

    reference = reference.to(embeddings.device)
    if embeddings.ndim != 2:
        raise ValueError("embeddings must be a 2-D tensor")
    if embeddings.size(1) != reference.center.numel():
        raise ValueError("embedding and reference dimensions do not match")
    standardized = (embeddings - reference.center) / reference.scale
    return standardized.square().mean(dim=-1)


def _cpu_randperm(size: int, generator: torch.Generator | None) -> torch.Tensor:
    return torch.randperm(size, generator=generator, device="cpu")


def _degree_matched_donor(
    node: int,
    response_nodes: torch.Tensor,
    degrees: torch.Tensor,
    generator: torch.Generator | None,
) -> int:
    candidates = response_nodes[response_nodes != node]
    if candidates.numel() == 0:
        return node
    degree_gap = (degrees[candidates] - degrees[node]).abs()
    position_gap = (candidates - node).abs().to(degree_gap.dtype)
    ordering = torch.argsort(degree_gap * (response_nodes.numel() + 1) + position_gap)
    shortlist = candidates[ordering[: min(8, candidates.numel())]]
    choice = int(
        torch.randint(
            shortlist.numel(),
            (),
            generator=generator,
            device="cpu",
        ).item()
    )
    return int(shortlist[choice].item())


def _causal_degree_preserving_swaps(
    incidence: torch.Tensor,
    selected_nodes: torch.Tensor,
    response_idx: int,
    ratio: float,
    generator: torch.Generator | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Swap bipartite edge endpoints while preserving all node/edge degrees."""

    changed_nodes = torch.zeros(
        int(incidence[0].max().item()) + 1 if incidence.numel() else 0,
        dtype=torch.bool,
        device=incidence.device,
    )
    if incidence.numel() == 0 or ratio == 0.0:
        return incidence.clone(), changed_nodes

    swapped = incidence.clone()
    nodes_cpu = swapped[0].detach().cpu()
    edges_cpu = swapped[1].detach().cpu()
    num_edges = int(edges_cpu.max().item()) + 1
    edge_centers = torch.full((num_edges,), -1, dtype=torch.long)
    edge_centers.scatter_reduce_(
        0,
        edges_cpu,
        nodes_cpu,
        reduce="amax",
        include_self=True,
    )
    pair_set = set(zip(nodes_cpu.tolist(), edges_cpu.tolist()))
    historical_members = nodes_cpu < edge_centers[edges_cpu]
    candidate_positions = torch.nonzero(
        torch.isin(nodes_cpu, selected_nodes.detach().cpu())
        & historical_members,
        as_tuple=False,
    ).flatten()
    if candidate_positions.numel() == 0:
        return swapped, changed_nodes

    swap_count = max(1, round(candidate_positions.numel() * ratio))
    candidate_positions = candidate_positions[
        _cpu_randperm(candidate_positions.numel(), generator)[:swap_count]
    ]
    response_positions = torch.nonzero(
        (nodes_cpu >= response_idx) & historical_members,
        as_tuple=False,
    ).flatten()

    for first_position_tensor in candidate_positions:
        first_position = int(first_position_tensor.item())
        first_node = int(nodes_cpu[first_position].item())
        first_edge = int(edges_cpu[first_position].item())
        if response_positions.numel() < 2:
            continue
        attempts = _cpu_randperm(response_positions.numel(), generator)
        for attempt in attempts[: min(64, attempts.numel())]:
            second_position = int(response_positions[int(attempt)].item())
            if second_position == first_position:
                continue
            second_node = int(nodes_cpu[second_position].item())
            second_edge = int(edges_cpu[second_position].item())
            if first_node == second_node or first_edge == second_edge:
                continue
            if first_node > int(edge_centers[second_edge]):
                continue
            if second_node > int(edge_centers[first_edge]):
                continue
            if (first_node, second_edge) in pair_set:
                continue
            if (second_node, first_edge) in pair_set:
                continue

            pair_set.remove((first_node, first_edge))
            pair_set.remove((second_node, second_edge))
            pair_set.add((first_node, second_edge))
            pair_set.add((second_node, first_edge))
            edges_cpu[first_position] = second_edge
            edges_cpu[second_position] = first_edge
            changed_nodes[first_node] = True
            changed_nodes[second_node] = True
            break

    swapped[1] = edges_cpu.to(swapped.device)
    return swapped, changed_nodes


def corrupt_hypergraph(
    graph: HypergraphData,
    *,
    corruption_ratio: float = 0.15,
    feature_noise_scale: float = 0.10,
    incidence_swap_ratio: float = 0.25,
    generator: torch.Generator | None = None,
) -> tuple[HypergraphData, torch.Tensor, torch.Tensor]:
    """Create synthetic contextual/structural anomalies without label access."""

    if not 0.0 < corruption_ratio <= 1.0:
        raise ValueError("corruption_ratio must be in (0, 1]")
    if feature_noise_scale < 0:
        raise ValueError("feature_noise_scale must be non-negative")
    if not 0.0 <= incidence_swap_ratio <= 1.0:
        raise ValueError("incidence_swap_ratio must be in [0, 1]")

    num_nodes = graph.x.size(0)
    response_nodes_cpu = torch.arange(graph.response_idx, num_nodes, device="cpu")
    selected_count = max(1, round(response_nodes_cpu.numel() * corruption_ratio))
    selected_cpu = response_nodes_cpu[
        _cpu_randperm(response_nodes_cpu.numel(), generator)[:selected_count]
    ]
    selected = selected_cpu.to(graph.x.device)

    corrupted_x = graph.x.clone()
    feature_changed = torch.zeros(
        num_nodes,
        dtype=torch.bool,
        device=graph.x.device,
    )
    degrees_cpu = torch.bincount(
        graph.he_index[0].detach().cpu(),
        minlength=num_nodes,
    ).to(torch.float32)
    feature_scale = graph.x.detach().std(dim=0, unbiased=False).clamp_min(1e-2)
    for node_tensor in selected_cpu:
        node = int(node_tensor.item())
        donor = _degree_matched_donor(
            node,
            response_nodes_cpu,
            degrees_cpu,
            generator,
        )
        noise = torch.randn(
            graph.x.size(1),
            generator=generator,
            device="cpu",
            dtype=torch.float32,
        ).to(graph.x.device)
        corrupted_x[node] = (
            graph.x[donor] + feature_noise_scale * feature_scale * noise
        )
        feature_changed[node] = not torch.equal(
            corrupted_x[node],
            graph.x[node],
        )

    swapped_incidence, structurally_changed = _causal_degree_preserving_swaps(
        graph.he_index,
        selected_cpu,
        graph.response_idx,
        incidence_swap_ratio,
        generator,
    )
    corruption_mask = feature_changed
    if structurally_changed.numel():
        corruption_mask[: structurally_changed.numel()] |= structurally_changed
    corruption_mask[: graph.response_idx] = False

    # A changed node influences every member of its incident hyperedges in the
    # original HyperCHARM aggregation.  Those one-hop nodes must not be treated
    # as an unchanged consistency target.
    influence_mask = corruption_mask.clone()
    if graph.he_index.numel() and corruption_mask.any():
        original_nodes, original_edges = graph.he_index
        swapped_nodes, swapped_edges = swapped_incidence
        affected_edges = torch.zeros(
            graph.he_attr.size(0),
            dtype=torch.bool,
            device=graph.x.device,
        )
        affected_edges[original_edges[corruption_mask[original_nodes]]] = True
        swapped_positions = original_edges != swapped_edges
        if swapped_positions.any():
            affected_edges[original_edges[swapped_positions]] = True
            affected_edges[swapped_edges[swapped_positions]] = True
        influence_mask[original_nodes[affected_edges[original_edges]]] = True
        influence_mask[swapped_nodes[affected_edges[swapped_edges]]] = True
    influence_mask[: graph.response_idx] = False

    corrupted = HypergraphData(
        x=corrupted_x,
        he_index=swapped_incidence,
        he_attr=graph.he_attr,
        he_mark=graph.he_mark,
        he_count=graph.he_count,
        response_idx=graph.response_idx,
    )
    return corrupted, corruption_mask, influence_mask


def corrupt_hypergraphs(
    graphs: list[HypergraphData],
    *,
    corruption_ratio: float = 0.15,
    feature_noise_scale: float = 0.10,
    incidence_swap_ratio: float = 0.25,
    generators: list[torch.Generator | None] | None = None,
) -> tuple[list[HypergraphData], list[torch.Tensor], list[torch.Tensor]]:
    """Corrupt graphs independently before they enter a disjoint union."""

    if not graphs:
        raise ValueError("at least one graph is required for corruption")
    if generators is None:
        generators = [None] * len(graphs)
    if len(generators) != len(graphs):
        raise ValueError("generators must contain one entry per graph")

    corrupted_graphs: list[HypergraphData] = []
    corruption_masks: list[torch.Tensor] = []
    influence_masks: list[torch.Tensor] = []
    for graph, generator in zip(graphs, generators):
        corrupted, corruption_mask, influence_mask = corrupt_hypergraph(
            graph,
            corruption_ratio=corruption_ratio,
            feature_noise_scale=feature_noise_scale,
            incidence_swap_ratio=incidence_swap_ratio,
            generator=generator,
        )
        corrupted_graphs.append(corrupted)
        corruption_masks.append(corruption_mask)
        influence_masks.append(influence_mask)
    return corrupted_graphs, corruption_masks, influence_masks


def _trimmed_core_mask(distances: torch.Tensor, contamination: float) -> torch.Tensor:
    if not 0.0 <= contamination < 0.5:
        raise ValueError("contamination must be in [0, 0.5)")
    keep_count = max(1, math.ceil(distances.numel() * (1.0 - contamination)))
    kept = torch.topk(
        distances.detach(),
        k=keep_count,
        largest=False,
    ).indices
    mask = torch.zeros_like(distances, dtype=torch.bool)
    mask[kept] = True
    return mask


def compute_batched_unsupervised_objective(
    adapter: HyperCHARMEmbeddingAdapter,
    graphs: list[Any],
    reference: ReferenceDistribution,
    *,
    contamination: float = 0.10,
    corruption_ratio: float = 0.15,
    feature_noise_scale: float = 0.10,
    incidence_swap_ratio: float = 0.25,
    ranking_margin: float = 1.0,
    variance_floor: float = 0.25,
    weights: LossWeights | None = None,
    generators: list[torch.Generator | None] | None = None,
) -> UnsupervisedLoss:
    """Compute graph-equal losses using two disjoint-union model forwards."""

    if not graphs:
        raise ValueError("at least one graph is required")
    if ranking_margin < 0 or variance_floor < 0:
        raise ValueError("ranking_margin and variance_floor must be non-negative")
    weights = weights or LossWeights()
    prepared = [prepare_graph(adapter, graph) for graph in graphs]
    clean_batch = collate_hypergraphs(adapter, prepared)
    clean_embedding = adapter(clean_batch)
    corrupted, corruption_masks, influence_masks = corrupt_hypergraphs(
        prepared,
        corruption_ratio=corruption_ratio,
        feature_noise_scale=feature_noise_scale,
        incidence_swap_ratio=incidence_swap_ratio,
        generators=generators,
    )
    corrupted_batch = collate_hypergraphs(adapter, corrupted)
    corrupted_embedding = adapter(corrupted_batch)
    clean_distance = one_class_distance(clean_embedding, reference)
    corrupted_distance = one_class_distance(corrupted_embedding, reference)
    reference_on_device = reference.to(clean_embedding.device)
    standardized_clean = (
        clean_embedding - reference_on_device.center
    ) / reference_on_device.scale
    standardized_corrupted = (
        corrupted_embedding - reference_on_device.center
    ) / reference_on_device.scale

    component_values: dict[str, list[torch.Tensor]] = {
        "core": [],
        "ranking": [],
        "consistency": [],
        "variance": [],
    }
    response_distances: list[torch.Tensor] = []
    changed_distances: list[torch.Tensor] = []
    node_start = 0
    for index, data in enumerate(prepared):
        node_end = node_start + data.x.size(0)
        local_clean_distance = clean_distance[node_start:node_end]
        local_corrupted_distance = corrupted_distance[node_start:node_end]
        response_distance = local_clean_distance[data.response_idx :]
        response_distances.append(response_distance)
        core_mask = _trimmed_core_mask(response_distance, contamination)
        core_loss = response_distance[core_mask].mean()
        component_values["core"].append(core_loss)

        corruption_mask = corruption_masks[index]
        if corruption_mask.any():
            ranking_loss = F.softplus(
                ranking_margin
                + local_clean_distance[corruption_mask].detach()
                - local_corrupted_distance[corruption_mask]
            ).mean()
            changed_distances.append(local_corrupted_distance[corruption_mask])
        else:
            ranking_loss = core_loss.new_zeros(())
        component_values["ranking"].append(ranking_loss)

        stable_mask = torch.zeros(
            data.x.size(0),
            dtype=torch.bool,
            device=data.x.device,
        )
        stable_mask[data.response_idx :] = True
        stable_mask &= ~influence_masks[index]
        local_standardized_clean = standardized_clean[node_start:node_end]
        local_standardized_corrupted = standardized_corrupted[node_start:node_end]
        if stable_mask.any():
            consistency_loss = F.smooth_l1_loss(
                local_standardized_corrupted[stable_mask],
                local_standardized_clean[stable_mask].detach(),
            )
        else:
            consistency_loss = core_loss.new_zeros(())
        component_values["consistency"].append(consistency_loss)

        core_embedding = local_standardized_clean[data.response_idx :][core_mask]
        if core_embedding.size(0) >= 2 and variance_floor > 0:
            dimension_std = core_embedding.std(dim=0, unbiased=False)
            variance_loss = F.relu(
                variance_floor - dimension_std
            ).square().mean()
        else:
            variance_loss = core_loss.new_zeros(())
        component_values["variance"].append(variance_loss)
        node_start = node_end

    core_loss = torch.stack(component_values["core"]).mean()
    ranking_loss = torch.stack(component_values["ranking"]).mean()
    consistency_loss = torch.stack(component_values["consistency"]).mean()
    variance_loss = torch.stack(component_values["variance"]).mean()

    total = (
        weights.core * core_loss
        + weights.ranking * ranking_loss
        + weights.consistency * consistency_loss
        + weights.variance * variance_loss
    )
    return UnsupervisedLoss(
        total=total,
        core=core_loss,
        ranking=ranking_loss,
        consistency=consistency_loss,
        variance=variance_loss,
        clean_distance=torch.cat(response_distances),
        corrupted_distance=(
            torch.cat(changed_distances)
            if changed_distances
            else clean_distance.new_zeros(0)
        ),
    )


def compute_unsupervised_objective(
    adapter: HyperCHARMEmbeddingAdapter,
    graph: Any,
    reference: ReferenceDistribution,
    *,
    contamination: float = 0.10,
    corruption_ratio: float = 0.15,
    feature_noise_scale: float = 0.10,
    incidence_swap_ratio: float = 0.25,
    ranking_margin: float = 1.0,
    variance_floor: float = 0.25,
    weights: LossWeights | None = None,
    generator: torch.Generator | None = None,
) -> UnsupervisedLoss:
    """Compute the batch-size-one form of the unsupervised objective."""

    return compute_batched_unsupervised_objective(
        adapter,
        [graph],
        reference,
        contamination=contamination,
        corruption_ratio=corruption_ratio,
        feature_noise_scale=feature_noise_scale,
        incidence_swap_ratio=incidence_swap_ratio,
        ranking_margin=ranking_margin,
        variance_floor=variance_floor,
        weights=weights,
        generators=[generator],
    )


@torch.no_grad()
def score_hypergraph(
    adapter: HyperCHARMEmbeddingAdapter,
    graph: Any,
    reference: ReferenceDistribution,
    *,
    response_mode: str = "topk_mean",
    top_k: int = 3,
) -> HypergraphAnomalyScores:
    """Use the same one-class distance for training and inference."""

    was_training = adapter.training
    adapter.eval()
    data = prepare_graph(adapter, graph)
    embeddings = adapter(data)
    node_scores = one_class_distance(embeddings, reference)

    edge_scores = node_scores.new_zeros(data.he_attr.size(0))
    if data.he_index.numel():
        nodes, edges = data.he_index
        edge_scores.index_add_(0, edges, node_scores[nodes])
        observed_counts = torch.bincount(
            edges,
            minlength=data.he_attr.size(0),
        ).to(node_scores.dtype)
        edge_scores /= observed_counts.clamp_min(1.0)

    response_score = aggregate_response_score(
        node_scores.detach().cpu().tolist(),
        data.response_idx,
        mode=response_mode,
        top_k=top_k,
    )
    if was_training:
        adapter.train()
    return HypergraphAnomalyScores(
        node=node_scores,
        hyperedge=edge_scores,
        response=response_score,
    )
