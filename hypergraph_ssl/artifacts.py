"""Safe tensor/JSON artifacts for the direct hypergraph SSL pipeline."""

from __future__ import annotations

import os
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch

from .model import WeightedHypergraphEncoder
from .training import TrainingConfig, TrainingResult


CHECKPOINT_SCHEMA = "hypergraph-ssl-encoder-checkpoint-v1"


def _atomic_torch_save(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def save_encoder_checkpoint(
    path: str | Path,
    model: WeightedHypergraphEncoder,
    result: TrainingResult,
    training_config: TrainingConfig,
    *,
    prepared_manifest: dict[str, Any],
) -> dict[str, Any]:
    output = Path(path)
    if output.exists():
        raise FileExistsError(f"refusing to overwrite checkpoint: {output}")
    state = {
        name: tensor.detach().cpu() for name, tensor in model.state_dict().items()
    }
    artifact = {
        "schema": CHECKPOINT_SCHEMA,
        "model_config": dict(model.config),
        "model_state": state,
        "training_config": asdict(training_config),
        "history": result.history,
        "best_epoch": result.best_epoch,
        "best_validation_loss": result.best_validation_loss,
        "prepared_contract": {
            key: prepared_manifest.get(key)
            for key in ("schema", "tau", "num_layers", "num_heads", "seed")
        },
    }
    _atomic_torch_save(output, artifact)
    return artifact


def load_encoder_checkpoint(
    path: str | Path,
    *,
    device: torch.device,
) -> tuple[WeightedHypergraphEncoder, dict[str, Any]]:
    artifact = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(artifact, dict) or artifact.get("schema") != CHECKPOINT_SCHEMA:
        raise ValueError("unsupported encoder checkpoint")
    config = artifact.get("model_config")
    state = artifact.get("model_state")
    if not isinstance(config, dict) or not isinstance(state, dict):
        raise ValueError("encoder checkpoint is malformed")
    model = WeightedHypergraphEncoder(**config)
    model.load_state_dict(state, strict=True)
    model.to(device)
    return model, artifact


__all__ = [
    "CHECKPOINT_SCHEMA",
    "load_encoder_checkpoint",
    "save_encoder_checkpoint",
]
