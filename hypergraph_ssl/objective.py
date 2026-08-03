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


def self_supervised_loss(
    model: WeightedHypergraphEncoder,
    batch: HypergraphBatch,
    *,
    mask_probability: float = 0.2,
    consistency_weight: float = 0.1,
    variance_weight: float = 0.1,
    generator: torch.Generator | None = None,
) -> SelfSupervisedLoss:
    if consistency_weight < 0 or variance_weight < 0:
        raise ValueError("loss weights must be non-negative")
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
    predicted_first = model.reconstruct_incidence(batch, first)
    predicted_second = model.reconstruct_incidence(batch, second)
    reconstruction = 0.5 * (
        F.mse_loss(
            predicted_first[selected_first],
            batch.incidence_weight[selected_first],
        )
        + F.mse_loss(
            predicted_second[selected_second],
            batch.incidence_weight[selected_second],
        )
    )
    consistency = (1.0 - F.cosine_similarity(first.graph, second.graph)).mean()
    variance = 0.5 * (_variance_loss(first.graph) + _variance_loss(second.graph))
    total = reconstruction + consistency_weight * consistency + variance_weight * variance
    return SelfSupervisedLoss(
        total=total,
        reconstruction=reconstruction,
        consistency=consistency,
        variance=variance,
    )


__all__ = ["SelfSupervisedLoss", "mask_incidence_weights", "self_supervised_loss"]
