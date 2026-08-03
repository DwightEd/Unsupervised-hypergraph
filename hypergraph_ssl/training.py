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
    covariance_weight: float = 0.01
    local_global_weight: float = 0.1
    local_global_temperature: float = 0.2
    variance_queue_size: int = 256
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
        if (
            min(
                self.consistency_weight,
                self.variance_weight,
                self.covariance_weight,
                self.local_global_weight,
            )
            < 0
        ):
            raise ValueError("self-supervised loss weights must be non-negative")
        if self.local_global_temperature <= 0:
            raise ValueError("local_global_temperature must be positive")
        if self.variance_queue_size <= 0:
            raise ValueError("variance_queue_size must be positive")
        if self.gradient_clip <= 0:
            raise ValueError("gradient_clip must be positive")


@dataclass
class TrainingResult:
    history: list[dict[str, float | int]]
    best_epoch: int
    best_validation_loss: float
    parameter_update_l2: float = 0.0
    optimizer_steps: int = 0


class _EmbeddingQueue:
    def __init__(self, capacity: int) -> None:
        self.capacity = capacity
        self._values: torch.Tensor | None = None

    def values(self) -> torch.Tensor | None:
        return self._values

    def add(self, values: torch.Tensor) -> None:
        detached = values.detach()
        if self._values is None:
            combined = detached
        else:
            combined = torch.cat([self._values, detached], dim=0)
        self._values = combined[-self.capacity :]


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
) -> dict[str, float | int]:
    training = optimizer is not None
    model.train(training)
    loss_names = (
        "total",
        "reconstruction",
        "consistency",
        "variance",
        "covariance",
        "local_global",
    )
    totals = {name: 0.0 for name in loss_names}
    graph_count = 0
    batch_count = 0
    singleton_batches = 0
    queue_reference_total = 0
    optimizer_steps = 0
    gradient_norm_total = 0.0
    queue = _EmbeddingQueue(config.variance_queue_size)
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
                covariance_weight=config.covariance_weight,
                local_global_weight=config.local_global_weight,
                local_global_temperature=config.local_global_temperature,
                reference_embeddings=queue.values(),
                generator=generator,
            )
            if not torch.isfinite(loss.total):
                raise RuntimeError(f"non-finite {partition} loss")
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.total.backward()
                gradient_norm = nn.utils.clip_grad_norm_(
                    model.parameters(), config.gradient_clip
                )
                optimizer.step()
                optimizer_steps += 1
                gradient_norm_total += float(gradient_norm.detach().cpu())
            reference = queue.values()
            queue_reference_total += 0 if reference is None else reference.size(0)
            queue.add(loss.queue_embeddings)
            weight = batch.num_graphs
            graph_count += weight
            batch_count += 1
            singleton_batches += int(weight == 1)
            for name in loss_names:
                totals[name] += float(getattr(loss, name).detach().cpu()) * weight
    if graph_count == 0:
        raise RuntimeError(f"{partition} contains no trainable incidences")
    metrics: dict[str, float | int] = {
        name: value / graph_count for name, value in totals.items()
    }
    metrics.update(
        {
            "batches": batch_count,
            "effective_batch_size": graph_count / batch_count,
            "singleton_batch_fraction": singleton_batches / batch_count,
            "queue_reference_mean": queue_reference_total / batch_count,
            "optimizer_steps": optimizer_steps,
            "gradient_norm": (
                gradient_norm_total / optimizer_steps if optimizer_steps else 0.0
            ),
        }
    )
    return metrics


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
    initial_state = {
        name: value.detach().cpu().clone()
        for name, value in model.state_dict().items()
        if value.is_floating_point()
    }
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
    squared_update = sum(
        float(
            (model.state_dict()[name].detach().cpu() - initial).float().square().sum()
        )
        for name, initial in initial_state.items()
    )
    return TrainingResult(
        history=history,
        best_epoch=best_epoch,
        best_validation_loss=best_loss,
        parameter_update_l2=math.sqrt(squared_update),
        optimizer_steps=sum(int(row["train_optimizer_steps"]) for row in history),
    )


__all__ = ["TrainingConfig", "TrainingResult", "fit_encoder", "seed_everything"]
