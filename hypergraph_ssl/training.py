"""GPU-capable label-free training loop for the hypergraph encoder."""

from __future__ import annotations

import copy
import math
from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import nn

from .batch import collate_graphs
from .model import WeightedHypergraphEncoder
from .objective import self_supervised_loss
from .store import PreparedGraphStore


@dataclass(frozen=True)
class TrainingConfig:
    epochs: int = 30
    patience: int = 5
    batch_size: int = 4
    max_batch_incidences: int | None = 250_000
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    mask_probability: float = 0.2
    consistency_weight: float = 0.1
    variance_weight: float = 0.1
    gradient_clip: float = 1.0
    seed: int = 42

    def __post_init__(self) -> None:
        if min(self.epochs, self.patience, self.batch_size) <= 0:
            raise ValueError("epochs, patience, and batch_size must be positive")
        if self.max_batch_incidences is not None and self.max_batch_incidences <= 0:
            raise ValueError("max_batch_incidences must be positive")
        if self.learning_rate <= 0 or self.weight_decay < 0:
            raise ValueError("optimizer hyperparameters are invalid")
        if not 0 < self.mask_probability <= 1:
            raise ValueError("mask_probability must lie in (0, 1]")
        if min(self.consistency_weight, self.variance_weight) < 0:
            raise ValueError("self-supervised loss weights must be non-negative")
        if self.gradient_clip <= 0:
            raise ValueError("gradient_clip must be positive")


@dataclass
class TrainingResult:
    history: list[dict[str, float | int]]
    best_epoch: int
    best_validation_loss: float


def seed_everything(seed: int, device: torch.device) -> None:
    """Seed before model construction as well as before the training loop."""

    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)


def _run_partition(
    model: WeightedHypergraphEncoder,
    store: PreparedGraphStore,
    *,
    partition: str,
    device: torch.device,
    config: TrainingConfig,
    optimizer: torch.optim.Optimizer | None,
    epoch: int,
) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)
    totals = {name: 0.0 for name in ("total", "reconstruction", "consistency", "variance")}
    graph_count = 0
    seed_base = config.seed + (epoch * 1_000_000 if training else 50_000_000)
    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        batches = store.iter_batches(
            partition,
            batch_size=config.batch_size,
            max_batch_incidences=config.max_batch_incidences,
            shuffle=training,
            seed=config.seed + epoch,
        )
        for batch_index, raw_graphs in enumerate(batches):
            batch = collate_graphs(raw_graphs).to(device)
            if batch.incidence_weight.numel() == 0:
                continue
            generator = torch.Generator(device="cpu").manual_seed(
                seed_base + batch_index
            )
            loss = self_supervised_loss(
                model,
                batch,
                mask_probability=config.mask_probability,
                consistency_weight=config.consistency_weight,
                variance_weight=config.variance_weight,
                generator=generator,
            )
            if not torch.isfinite(loss.total):
                raise RuntimeError(f"non-finite {partition} loss")
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.total.backward()
                nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip)
                optimizer.step()
            weight = batch.num_graphs
            graph_count += weight
            for name in totals:
                totals[name] += float(getattr(loss, name).detach().cpu()) * weight
    if graph_count == 0:
        raise RuntimeError(f"{partition} contains no trainable incidences")
    return {name: value / graph_count for name, value in totals.items()}


def fit_encoder(
    model: WeightedHypergraphEncoder,
    store: PreparedGraphStore,
    *,
    device: torch.device,
    config: TrainingConfig,
    on_epoch: Callable[[dict[str, float | int]], None] | None = None,
) -> TrainingResult:
    """Fit without opening or accepting any evaluation-label artifact."""

    seed_everything(config.seed, device)
    model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    history: list[dict[str, float | int]] = []
    best_state = None
    best_loss = math.inf
    best_epoch = 0
    stale_epochs = 0
    for epoch in range(1, config.epochs + 1):
        train_metrics = _run_partition(
            model,
            store,
            partition="train",
            device=device,
            config=config,
            optimizer=optimizer,
            epoch=epoch,
        )
        validation_metrics = _run_partition(
            model,
            store,
            partition="validation",
            device=device,
            config=config,
            optimizer=None,
            epoch=epoch,
        )
        row: dict[str, float | int] = {"epoch": epoch}
        row.update({f"train_{name}": value for name, value in train_metrics.items()})
        row.update(
            {f"validation_{name}": value for name, value in validation_metrics.items()}
        )
        history.append(row)
        if on_epoch is not None:
            on_epoch(dict(row))
        validation_loss = validation_metrics["total"]
        if validation_loss < best_loss:
            best_loss = validation_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= config.patience:
                break
    if best_state is None:
        raise RuntimeError("training produced no finite checkpoint")
    model.load_state_dict(best_state)
    return TrainingResult(
        history=history,
        best_epoch=best_epoch,
        best_validation_loss=best_loss,
    )


__all__ = ["TrainingConfig", "TrainingResult", "fit_encoder", "seed_everything"]
