"""Label-free masked reconstruction objective for weighted hypergraphs."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .batch import HypergraphBatch
from .model import WeightedHypergraphEncoder


@dataclass
class SelfSupervisedLoss:
    total: torch.Tensor
    reconstruction: torch.Tensor
    consistency: torch.Tensor
    variance: torch.Tensor
    covariance: torch.Tensor
    local_global: torch.Tensor
    queue_embeddings: torch.Tensor


def mask_incidence_weights(
    weights: torch.Tensor,
    *,
    probability: float,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if weights.ndim != 1 or weights.numel() == 0:
        raise ValueError("incidence weights must be a non-empty vector")
    if not 0.0 < probability <= 1.0:
        raise ValueError("mask probability must lie in (0, 1]")
    selected = (
        torch.rand(weights.numel(), generator=generator, device="cpu") < probability
    ).to(weights.device)
    if not bool(selected.any()):
        chosen = int(
            torch.randint(
                weights.numel(),
                (),
                generator=generator,
                device="cpu",
            ).item()
        )
        selected[chosen] = True
    masked = weights.clone()
    masked[selected] = 0.0
    return masked, selected


def _variance_loss(embeddings: torch.Tensor) -> torch.Tensor:
    if embeddings.size(0) < 2:
        return embeddings.new_zeros(())
    standard_deviation = embeddings.std(dim=0, unbiased=False)
    return F.relu(1.0 - standard_deviation).mean()


def _covariance_loss(embeddings: torch.Tensor) -> torch.Tensor:
    if embeddings.size(0) < 2:
        return embeddings.new_zeros(())
    centered = embeddings - embeddings.mean(dim=0)
    covariance = centered.T @ centered / (embeddings.size(0) - 1)
    covariance.fill_diagonal_(0.0)
    return covariance.square().sum() / embeddings.size(1)


def _with_reference(
    embeddings: torch.Tensor,
    reference_embeddings: torch.Tensor | None,
) -> torch.Tensor:
    if reference_embeddings is None or reference_embeddings.numel() == 0:
        return embeddings
    if reference_embeddings.ndim != 2 or reference_embeddings.size(
        1
    ) != embeddings.size(1):
        raise ValueError("reference embeddings do not align with graph embeddings")
    return torch.cat([embeddings, reference_embeddings.detach()], dim=0)


def _local_global_loss(
    token_embeddings: torch.Tensor,
    graph_embeddings: torch.Tensor,
    token_graph: torch.Tensor,
    reference_embeddings: torch.Tensor | None,
    *,
    temperature: float,
) -> torch.Tensor:
    candidates = _with_reference(graph_embeddings, reference_embeddings)
    if candidates.size(0) < 2:
        return token_embeddings.new_zeros(())
    token_unit = F.normalize(token_embeddings, dim=1)
    candidate_unit = F.normalize(candidates, dim=1)
    logits = token_unit @ candidate_unit.T / temperature
    return F.cross_entropy(logits, token_graph)


def self_supervised_loss(
    model: WeightedHypergraphEncoder,
    batch: HypergraphBatch,
    *,
    mask_probability: float = 0.2,
    consistency_weight: float = 0.1,
    variance_weight: float = 0.1,
    covariance_weight: float = 0.01,
    local_global_weight: float = 0.1,
    local_global_temperature: float = 0.2,
    reference_embeddings: torch.Tensor | None = None,
    generator: torch.Generator | None = None,
) -> SelfSupervisedLoss:
    if (
        min(
            consistency_weight,
            variance_weight,
            covariance_weight,
            local_global_weight,
        )
        < 0
    ):
        raise ValueError("loss weights must be non-negative")
    if local_global_temperature <= 0:
        raise ValueError("local_global_temperature must be positive")
    masked_first, selected_first = mask_incidence_weights(
        batch.incidence_weight,
        probability=mask_probability,
        generator=generator,
    )
    masked_second, selected_second = mask_incidence_weights(
        batch.incidence_weight,
        probability=mask_probability,
        generator=generator,
    )
    first = model.encode(batch, incidence_weight=masked_first)
    second = model.encode(batch, incidence_weight=masked_second)
    predicted_first = model.reconstruct_incidence(
        batch,
        first,
        selected=selected_first,
    )
    predicted_second = model.reconstruct_incidence(
        batch,
        second,
        selected=selected_second,
    )
    reconstruction = 0.5 * (
        F.mse_loss(
            predicted_first,
            batch.incidence_weight[selected_first],
        )
        + F.mse_loss(
            predicted_second,
            batch.incidence_weight[selected_second],
        )
    )
    consistency = (1.0 - F.cosine_similarity(first.graph, second.graph)).mean()
    first_population = _with_reference(first.graph, reference_embeddings)
    second_population = _with_reference(second.graph, reference_embeddings)
    variance = 0.5 * (
        _variance_loss(first_population) + _variance_loss(second_population)
    )
    covariance = 0.5 * (
        _covariance_loss(first_population) + _covariance_loss(second_population)
    )
    response_graph = batch.node_graph[batch.response_mask]
    local_global = 0.5 * (
        _local_global_loss(
            first.response_token,
            first.graph,
            response_graph,
            reference_embeddings,
            temperature=local_global_temperature,
        )
        + _local_global_loss(
            second.response_token,
            second.graph,
            response_graph,
            reference_embeddings,
            temperature=local_global_temperature,
        )
    )
    total = (
        reconstruction
        + consistency_weight * consistency
        + variance_weight * variance
        + covariance_weight * covariance
        + local_global_weight * local_global
    )
    return SelfSupervisedLoss(
        total=total,
        reconstruction=reconstruction,
        consistency=consistency,
        variance=variance,
        covariance=covariance,
        local_global=local_global,
        queue_embeddings=(0.5 * (first.graph + second.graph)).detach(),
    )


__all__ = ["SelfSupervisedLoss", "mask_incidence_weights", "self_supervised_loss"]
