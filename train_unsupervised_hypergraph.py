"""Train the original HyperCHARM with a label-free one-class objective."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import random
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn

from hypergraph_anomaly_scoring import (
    contiguous_anomaly_segments,
    quantile_threshold,
)
from unsupervised_hypergraph import (
    HyperCHARMEmbeddingAdapter,
    LossWeights,
    ReferenceDistribution,
    compute_batched_unsupervised_objective,
    prepare_graph,
    robust_reference_distribution,
    score_hypergraph,
)

PIPELINE_SOURCE_FILES = (
    "build_ragtruth_hypergraphs.py",
    "get_response_attention.py",
    "validate_ragtruth_hypergraphs.py",
    "train_unsupervised_hypergraph.py",
    "unsupervised_hypergraph.py",
    "train_hypergraph.py",
    "hypergraph_anomaly_scoring.py",
    "evaluate_unsupervised_predictions.py",
    "run_ragtruth_train_test.sh",
)


@dataclass(frozen=True)
class NormalizationStats:
    """Feature statistics fitted on the label-free fit split only."""

    node_mean: torch.Tensor
    node_scale: torch.Tensor
    hyperedge_mean: torch.Tensor
    hyperedge_scale: torch.Tensor

    def as_dict(self) -> dict[str, list[float]]:
        return {
            "node_mean": self.node_mean.tolist(),
            "node_scale": self.node_scale.tolist(),
            "hyperedge_mean": self.hyperedge_mean.tolist(),
            "hyperedge_scale": self.hyperedge_scale.tolist(),
        }


def _label_free_fields(graph: dict[str, Any]) -> dict[str, Any]:
    """Return a strict whitelist so labels cannot enter the training path."""

    incidence = graph.get("he_incidence_index", graph.get("he_index"))
    counts = graph.get("he_member_counts", graph.get("he_count"))
    values = {
        "x": graph.get("x"),
        "he_incidence_index": incidence,
        "he_attr": graph.get("he_attr"),
        "he_mark": graph.get("he_mark"),
        "he_member_counts": counts,
        "response_idx": graph.get("response_idx"),
    }
    missing = [key for key, value in values.items() if value is None and key != "he_mark"]
    if missing:
        raise KeyError("missing hypergraph fields: " + ", ".join(missing))
    return values


def load_raw_graph(path: Path) -> dict[str, Any]:
    graph = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(graph, dict):
        raise TypeError(f"{path} does not contain a hypergraph dictionary")
    return _label_free_fields(graph)


def _streaming_feature_stats(
    files: list[Path],
) -> NormalizationStats:
    if not files:
        raise ValueError("normalization requires at least one fit file")

    node_sum: torch.Tensor | None = None
    node_square_sum: torch.Tensor | None = None
    edge_sum: torch.Tensor | None = None
    edge_square_sum: torch.Tensor | None = None
    node_count = 0
    edge_count = 0

    for path in files:
        graph = load_raw_graph(path)
        x = torch.as_tensor(graph["x"], dtype=torch.float64).clamp(-5.0, 5.0)
        edge_attr = torch.as_tensor(
            graph["he_attr"],
            dtype=torch.float64,
        ).clamp(0.0, 1.0)
        if x.ndim != 2 or edge_attr.ndim != 2:
            raise ValueError(f"{path}: x and he_attr must be 2-D")

        if node_sum is None:
            node_sum = torch.zeros(x.size(1), dtype=torch.float64)
            node_square_sum = torch.zeros_like(node_sum)
        if edge_sum is None:
            edge_sum = torch.zeros(edge_attr.size(1), dtype=torch.float64)
            edge_square_sum = torch.zeros_like(edge_sum)
        if x.size(1) != node_sum.numel():
            raise ValueError(f"{path}: inconsistent node feature dimension")
        if edge_attr.size(1) != edge_sum.numel():
            raise ValueError(f"{path}: inconsistent hyperedge feature dimension")

        node_sum += x.sum(dim=0)
        node_square_sum += x.square().sum(dim=0)
        node_count += x.size(0)
        if edge_attr.size(0):
            edge_sum += edge_attr.sum(dim=0)
            edge_square_sum += edge_attr.square().sum(dim=0)
            edge_count += edge_attr.size(0)

    assert node_sum is not None and node_square_sum is not None
    assert edge_sum is not None and edge_square_sum is not None
    if node_count == 0:
        raise ValueError("fit files contain no nodes")

    node_mean = node_sum / node_count
    node_variance = (node_square_sum / node_count - node_mean.square()).clamp_min(0)
    node_scale = node_variance.sqrt().clamp_min(1e-6)
    if edge_count:
        edge_mean = edge_sum / edge_count
        edge_variance = (
            edge_square_sum / edge_count - edge_mean.square()
        ).clamp_min(0)
        edge_scale = edge_variance.sqrt().clamp_min(1e-6)
    else:
        edge_mean = torch.zeros_like(edge_sum)
        edge_scale = torch.ones_like(edge_sum)

    return NormalizationStats(
        node_mean=node_mean.to(torch.float32),
        node_scale=node_scale.to(torch.float32),
        hyperedge_mean=edge_mean.to(torch.float32),
        hyperedge_scale=edge_scale.to(torch.float32),
    )


def fit_normalization_stats(files: list[Path]) -> NormalizationStats:
    """Fit global normalization only on the model-fitting files."""

    return _streaming_feature_stats(files)


def normalize_graph(
    graph: dict[str, Any],
    stats: NormalizationStats,
) -> dict[str, Any]:
    """Normalize a whitelisted graph with fixed fit-split statistics."""

    safe = _label_free_fields(graph)
    x = torch.as_tensor(safe["x"]).detach().clone().to(torch.float32).clamp(-5.0, 5.0)
    edge_attr = (
        torch.as_tensor(safe["he_attr"])
        .detach()
        .clone()
        .to(torch.float32)
        .clamp(0.0, 1.0)
    )
    if x.ndim != 2 or x.size(1) != stats.node_mean.numel():
        raise ValueError("node feature dimension does not match normalization stats")
    if edge_attr.ndim != 2 or edge_attr.size(1) != stats.hyperedge_mean.numel():
        raise ValueError(
            "hyperedge feature dimension does not match normalization stats"
        )

    normalized = {
        "x": (x - stats.node_mean) / stats.node_scale,
        "he_incidence_index": (
            torch.as_tensor(safe["he_incidence_index"])
            .detach()
            .clone()
            .to(torch.long)
        ),
        "he_attr": (
            edge_attr - stats.hyperedge_mean
        ) / stats.hyperedge_scale,
        "he_member_counts": (
            torch.as_tensor(safe["he_member_counts"])
            .detach()
            .clone()
            .to(torch.float32)
        ),
        "response_idx": int(torch.as_tensor(safe["response_idx"]).reshape(-1)[0]),
    }
    if safe["he_mark"] is not None:
        normalized["he_mark"] = (
            torch.as_tensor(safe["he_mark"])
            .detach()
            .clone()
            .to(torch.float32)
        )
    return normalized


def load_graph(path: Path, stats: NormalizationStats) -> dict[str, Any]:
    return normalize_graph(load_raw_graph(path), stats)


def split_files(
    files: list[Path],
    *,
    val_ratio: float,
    calibration_ratio: float,
    seed: int,
) -> tuple[list[Path], list[Path], list[Path]]:
    """Create deterministic fit/validation/calibration splits without labels."""

    if not files:
        raise ValueError("at least one training file is required")
    if not 0.0 <= val_ratio < 1.0:
        raise ValueError("val_ratio must be in [0, 1)")
    if not 0.0 <= calibration_ratio < 1.0:
        raise ValueError("calibration_ratio must be in [0, 1)")
    if val_ratio + calibration_ratio >= 1.0:
        raise ValueError("val_ratio + calibration_ratio must be less than one")

    shuffled = sorted(files)
    random.Random(seed).shuffle(shuffled)
    if len(shuffled) == 1:
        return shuffled, [], []

    val_count = max(1, round(len(shuffled) * val_ratio)) if val_ratio else 0
    calibration_count = (
        max(1, round(len(shuffled) * calibration_ratio))
        if calibration_ratio
        else 0
    )
    while val_count + calibration_count > len(shuffled) - 1:
        if calibration_count > val_count and calibration_count > 0:
            calibration_count -= 1
        elif val_count > 0:
            val_count -= 1
        elif calibration_count > 0:
            calibration_count -= 1

    validation = shuffled[:val_count]
    calibration = shuffled[val_count : val_count + calibration_count]
    fit = shuffled[val_count + calibration_count :]
    return fit, validation, calibration


def build_original_hypercharm(
    node_dim: int,
    hyperedge_dim: int,
    *,
    hidden_dim: int,
    num_layers: int,
    dropout: float,
    residual_mp: bool,
) -> nn.Module:
    """Instantiate the original HyperCHARM computation with a torch-native base."""

    from train_hypergraph import HyperCHARM

    hyperparameters = {
        "hidden_dim": hidden_dim,
        "gnn_layers": num_layers,
        "residual_mp": residual_mp,
        "dropout": dropout,
    }
    return HyperCHARM(node_dim, hyperedge_dim, hyperparameters)


def freeze_prediction_head(model: nn.Module) -> None:
    """Freeze the supervised head; the original backbone remains trainable."""

    prediction_head = getattr(model, "pred", None)
    if prediction_head is None:
        raise TypeError("the original HyperCHARM model must expose pred")
    for parameter in prediction_head.parameters():
        parameter.requires_grad_(False)


@torch.no_grad()
def estimate_reference_distribution(
    adapter: HyperCHARMEmbeddingAdapter,
    files: list[Path],
    stats: NormalizationStats,
    *,
    max_tokens: int,
    seed: int,
    epsilon: float,
) -> ReferenceDistribution:
    """Estimate the fixed robust center/scale from fit response tokens."""

    if max_tokens <= 0:
        raise ValueError("max_tokens must be positive")
    ordered = list(files)
    random.Random(seed).shuffle(ordered)
    collected: list[torch.Tensor] = []
    remaining = max_tokens
    was_training = adapter.training
    adapter.eval()

    for path in ordered:
        if remaining <= 0:
            break
        graph = load_graph(path, stats)
        data = prepare_graph(adapter, graph)
        embeddings = adapter(data)[data.response_idx :].detach().cpu()
        if embeddings.size(0) > remaining:
            generator = torch.Generator().manual_seed(seed + len(collected))
            indices = torch.randperm(
                embeddings.size(0),
                generator=generator,
            )[:remaining]
            embeddings = embeddings[indices]
        collected.append(embeddings)
        remaining -= embeddings.size(0)

    if was_training:
        adapter.train()
    if not collected:
        raise ValueError("fit files contain no response-token embeddings")
    return robust_reference_distribution(
        torch.cat(collected, dim=0),
        epsilon=epsilon,
    )


def build_prediction(
    adapter: HyperCHARMEmbeddingAdapter,
    graph: dict[str, Any],
    reference: ReferenceDistribution,
    *,
    sample_name: str,
    node_threshold: float,
    response_threshold: float,
    response_mode: str,
    top_k: int,
    min_segment_length: int,
    extraction_fingerprint: str | None = None,
    checkpoint_sha256: str | None = None,
    run_id: str | None = None,
) -> dict[str, Any]:
    """Build token, hyperedge, segment, and response anomaly output."""

    scores = score_hypergraph(
        adapter,
        graph,
        reference,
        response_mode=response_mode,
        top_k=top_k,
    )
    response_idx = int(graph["response_idx"])
    node_values = scores.node.detach().cpu().tolist()
    edge_values = scores.hyperedge.detach().cpu().tolist()
    anomalous_nodes = [
        index
        for index in range(response_idx, len(node_values))
        if node_values[index] > node_threshold
    ]
    segments = contiguous_anomaly_segments(
        node_values,
        response_idx,
        node_threshold,
        min_length=min_segment_length,
    )
    prediction = {
        "sample": sample_name,
        "response_idx": response_idx,
        "node_threshold": node_threshold,
        "response_threshold": response_threshold,
        "node_scores": node_values,
        "hyperedge_scores": edge_values,
        "anomalous_node_indices": anomalous_nodes,
        "segments": segments,
        "has_anomalous_node": bool(anomalous_nodes),
        "response_score": scores.response,
        # Token decisions are explanatory only.  Keeping this response decision
        # separate avoids a response-length-dependent any-token false-positive.
        "is_anomalous_response": scores.response > response_threshold,
    }
    if extraction_fingerprint is not None:
        prediction["extraction_fingerprint"] = extraction_fingerprint
    if checkpoint_sha256 is not None:
        prediction["checkpoint_sha256"] = checkpoint_sha256
    if run_id is not None:
        prediction["run_id"] = run_id
    return prediction


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _stable_fingerprint(payload: dict[str, Any]) -> str:
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _git_revision(project_dir: Path) -> str:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=project_dir,
        check=True,
        capture_output=True,
        text=True,
    )
    revision = result.stdout.strip()
    if len(revision) != 40:
        raise RuntimeError("git rev-parse did not return a full commit id")
    return revision


def _atomic_text_write(path: Path, text: str) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(text, encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_torch_save(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        torch.save(payload, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _iter_loaded_graph_batches(
    files: list[Path],
    stats: NormalizationStats,
    *,
    batch_size: int,
    max_batch_incidences: int | None,
):
    """Yield greedy graph batches without splitting an oversized graph."""

    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if max_batch_incidences is not None and max_batch_incidences <= 0:
        raise ValueError("max_batch_incidences must be positive when provided")
    batch: list[tuple[int, dict[str, Any]]] = []
    batch_incidences = 0
    for index, path in enumerate(files):
        graph = load_graph(path, stats)
        incidences = int(graph["he_incidence_index"].size(1))
        over_budget = (
            max_batch_incidences is not None
            and batch
            and batch_incidences + incidences > max_batch_incidences
        )
        if batch and (len(batch) >= batch_size or over_budget):
            yield batch
            batch = []
            batch_incidences = 0
        batch.append((index, graph))
        batch_incidences += incidences
    if batch:
        yield batch


def _validation_loss(
    adapter: HyperCHARMEmbeddingAdapter,
    files: list[Path],
    stats: NormalizationStats,
    reference: ReferenceDistribution,
    *,
    contamination: float,
    corruption_ratio: float,
    feature_noise_scale: float,
    incidence_swap_ratio: float,
    ranking_margin: float,
    variance_floor: float,
    weights: LossWeights,
    seed: int,
    batch_size: int,
    max_batch_incidences: int | None,
) -> float:
    if not files:
        return math.nan
    adapter.eval()
    total = 0.0
    graph_count = 0
    with torch.no_grad():
        for batch in _iter_loaded_graph_batches(
            files,
            stats,
            batch_size=batch_size,
            max_batch_incidences=max_batch_incidences,
        ):
            indices, graphs = zip(*batch)
            losses = compute_batched_unsupervised_objective(
                adapter,
                list(graphs),
                reference,
                contamination=contamination,
                corruption_ratio=corruption_ratio,
                feature_noise_scale=feature_noise_scale,
                incidence_swap_ratio=incidence_swap_ratio,
                ranking_margin=ranking_margin,
                variance_floor=variance_floor,
                weights=weights,
                generators=[
                    torch.Generator().manual_seed(seed + index)
                    for index in indices
                ],
            )
            total += float(losses.total.item()) * len(batch)
            graph_count += len(batch)
    return total / graph_count


def fit_model(
    adapter: HyperCHARMEmbeddingAdapter,
    train_files: list[Path],
    val_files: list[Path],
    stats: NormalizationStats,
    reference: ReferenceDistribution,
    optimizer: torch.optim.Optimizer,
    *,
    epochs: int,
    patience: int,
    contamination: float,
    corruption_ratio: float,
    feature_noise_scale: float,
    incidence_swap_ratio: float,
    ranking_margin: float,
    variance_floor: float,
    seed: int,
    weights: LossWeights | None = None,
    max_grad_norm: float = 1.0,
    batch_size: int = 1,
    max_batch_incidences: int | None = None,
) -> list[dict[str, float | int]]:
    """Fit using labels neither for loss nor checkpoint selection."""

    weights = weights or LossWeights()
    if not train_files:
        raise ValueError("train_files must not be empty")
    if epochs <= 0 or patience <= 0:
        raise ValueError("epochs and patience must be positive")

    history: list[dict[str, float | int]] = []
    best_value = math.inf
    best_state = copy.deepcopy(adapter.model.state_dict())
    stale_epochs = 0
    order_rng = random.Random(seed)

    for epoch in range(1, epochs + 1):
        adapter.train()
        epoch_files = list(train_files)
        order_rng.shuffle(epoch_files)
        component_sums = {
            "total": 0.0,
            "core": 0.0,
            "ranking": 0.0,
            "consistency": 0.0,
            "variance": 0.0,
        }
        trained_graphs = 0
        for batch in _iter_loaded_graph_batches(
            epoch_files,
            stats,
            batch_size=batch_size,
            max_batch_incidences=max_batch_incidences,
        ):
            indices, graphs = zip(*batch)
            losses = compute_batched_unsupervised_objective(
                adapter,
                list(graphs),
                reference,
                contamination=contamination,
                corruption_ratio=corruption_ratio,
                feature_noise_scale=feature_noise_scale,
                incidence_swap_ratio=incidence_swap_ratio,
                ranking_margin=ranking_margin,
                variance_floor=variance_floor,
                weights=weights,
                generators=[
                    torch.Generator().manual_seed(
                        seed + epoch * 100_000 + index
                    )
                    for index in indices
                ],
            )
            optimizer.zero_grad()
            losses.total.backward()
            torch.nn.utils.clip_grad_norm_(
                (parameter for parameter in adapter.parameters() if parameter.requires_grad),
                max_grad_norm,
            )
            optimizer.step()
            for name in component_sums:
                component_sums[name] += float(getattr(losses, name).item()) * len(
                    batch
                )
            trained_graphs += len(batch)

        train_loss = component_sums["total"] / trained_graphs
        val_loss = _validation_loss(
            adapter,
            val_files,
            stats,
            reference,
            contamination=contamination,
            corruption_ratio=corruption_ratio,
            feature_noise_scale=feature_noise_scale,
            incidence_swap_ratio=incidence_swap_ratio,
            ranking_margin=ranking_margin,
            variance_floor=variance_floor,
            weights=weights,
            seed=seed + 10_000_000,
            batch_size=batch_size,
            max_batch_incidences=max_batch_incidences,
        )
        selection_loss = train_loss if math.isnan(val_loss) else val_loss
        row: dict[str, float | int] = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": selection_loss,
        }
        for name in ("core", "ranking", "consistency", "variance"):
            row[f"train_{name}"] = component_sums[name] / trained_graphs
        history.append(row)

        if selection_loss < best_value:
            best_value = selection_loss
            best_state = copy.deepcopy(adapter.model.state_dict())
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= patience:
                break

    adapter.model.load_state_dict(best_state)
    return history


@torch.no_grad()
def estimate_unlabeled_thresholds(
    adapter: HyperCHARMEmbeddingAdapter,
    files: list[Path],
    stats: NormalizationStats,
    reference: ReferenceDistribution,
    *,
    response_mode: str,
    top_k: int,
    node_quantile: float,
    response_quantile: float,
) -> tuple[float, float]:
    """Calibrate fixed thresholds on an independent unlabeled split."""

    if not files:
        raise ValueError("threshold calibration requires at least one file")
    response_nodes: list[float] = []
    responses: list[float] = []
    for path in files:
        graph = load_graph(path, stats)
        scores = score_hypergraph(
            adapter,
            graph,
            reference,
            response_mode=response_mode,
            top_k=top_k,
        )
        response_idx = int(graph["response_idx"])
        response_nodes.extend(
            scores.node[response_idx:].detach().cpu().tolist()
        )
        responses.append(scores.response)
    return (
        quantile_threshold(response_nodes, quantile=node_quantile),
        quantile_threshold(responses, quantile=response_quantile),
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Robust one-class anomaly detection using the original HyperCHARM "
            "forward equations and checkpoint state schema."
        )
    )
    parser.add_argument("--train-dir", type=Path, required=True)
    parser.add_argument("--test-dir", type=Path)
    parser.add_argument(
        "--allow-unvalidated-artifacts",
        action="store_true",
        help=(
            "Bypass extraction validation only for unit/smoke tests. Formal "
            "training requires validation_report.json in train and test dirs."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("unsupervised_hypergraph_outputs"),
    )
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--calibration-ratio", type=float, default=0.1)
    parser.add_argument(
        "--allow-calibration-fallback",
        action="store_true",
        help=(
            "Allow tiny smoke-test datasets to calibrate on validation or fit "
            "files when the independent calibration split is empty."
        ),
    )
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--max-batch-incidences", type=int)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.25)
    parser.add_argument(
        "--no-residual-mp",
        action="store_false",
        dest="residual_mp",
        help="Disable the original HyperCHARM residual message-passing path.",
    )
    parser.set_defaults(residual_mp=True)
    parser.add_argument("--contamination", type=float, default=0.10)
    parser.add_argument("--corruption-ratio", type=float, default=0.15)
    parser.add_argument("--feature-noise-scale", type=float, default=0.10)
    parser.add_argument("--incidence-swap-ratio", type=float, default=0.25)
    parser.add_argument("--ranking-margin", type=float, default=1.0)
    parser.add_argument("--variance-floor", type=float, default=0.25)
    parser.add_argument("--core-loss-weight", type=float, default=1.0)
    parser.add_argument("--ranking-loss-weight", type=float, default=1.0)
    parser.add_argument("--consistency-loss-weight", type=float, default=0.1)
    parser.add_argument("--variance-loss-weight", type=float, default=0.1)
    parser.add_argument("--reference-max-tokens", type=int, default=50_000)
    parser.add_argument("--reference-epsilon", type=float, default=1e-3)
    parser.add_argument(
        "--response-mode",
        choices=("max", "mean", "topk_mean"),
        default="topk_mean",
    )
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--node-quantile", type=float, default=0.99)
    parser.add_argument("--response-quantile", type=float, default=0.95)
    parser.add_argument("--min-segment-length", type=int, default=1)
    return parser.parse_args()


def require_validated_graph_directory(
    graph_dir: Path,
    *,
    expected_split: str,
) -> dict[str, Any]:
    """Reject graph directories without a matching fail-closed validation report."""

    graph_dir = graph_dir.resolve()
    report_path = graph_dir / "validation_report.json"
    manifest_path = graph_dir / "manifest.json"
    if not report_path.is_file() or not manifest_path.is_file():
        raise RuntimeError(
            f"{graph_dir} has no manifest.json and validation_report.json; "
            "run validate_ragtruth_hypergraphs.py before training"
        )
    report = json.loads(report_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if report.get("status") != "pass":
        raise RuntimeError(f"{report_path} does not contain a passing validation")
    if report.get("split") != expected_split:
        raise RuntimeError(
            f"{report_path} split={report.get('split')!r}, "
            f"expected {expected_split!r}"
        )
    if Path(str(report.get("graph_dir", ""))).resolve() != graph_dir:
        raise RuntimeError(f"{report_path} graph_dir mismatch")
    if manifest.get("state") != "complete" or not bool(
        manifest.get("complete_no_truncation")
    ):
        raise RuntimeError(f"{manifest_path} is not a complete no-truncation run")
    if report.get("manifest_sha256") != _sha256_file(manifest_path):
        raise RuntimeError("validation report is stale for the current manifest")
    fingerprint = manifest.get("extraction_fingerprint")
    if not fingerprint or report.get("extraction_fingerprint") != fingerprint:
        raise RuntimeError("manifest/validation extraction fingerprints differ")
    graph_count = len(list(graph_dir.glob("*.pt")))
    if graph_count <= 0:
        raise RuntimeError(f"{graph_dir} contains no .pt graph artifacts")
    if int(report.get("graph_files", -1)) != graph_count:
        raise RuntimeError("validation report graph count is stale")
    if int(report.get("invalid", -1)) != 0 or int(
        report.get("truncated", -1)
    ) != 0:
        raise RuntimeError("validation report contains invalid/truncated artifacts")
    if report.get("input_policy") != "full_context_no_truncation":
        raise RuntimeError("validation report input policy is not full context")
    if (
        report.get("construction_policy")
        != "original_layer_head_response_hyperedges"
    ):
        raise RuntimeError("validation report construction policy is not original")
    if report.get("quality_policy") != "official_good_only":
        raise RuntimeError("validation report quality policy is not official-good-only")
    if (
        report.get("label_policy")
        != "all_ragtruth_spans_including_implicit_true"
    ):
        raise RuntimeError("validation report label policy is not official-compatible")
    expected_files = manifest.get("expected_files")
    if not isinstance(expected_files, list) or set(expected_files) != {
        path.name for path in graph_dir.glob("*.pt")
    }:
        raise RuntimeError("manifest expected-file inventory is stale")
    stored_hashes = manifest.get("graph_files_sha256")
    if not isinstance(stored_hashes, dict) or set(stored_hashes) != set(
        expected_files
    ):
        raise RuntimeError("manifest graph-file hash inventory is invalid")
    for name in expected_files:
        if _sha256_file(graph_dir / name) != stored_hashes[name]:
            raise RuntimeError(f"{graph_dir / name} differs from its manifest hash")
    if report.get("graph_inventory_fingerprint") != _stable_fingerprint(
        stored_hashes
    ):
        raise RuntimeError("validation report graph inventory is stale")
    return report


def require_compatible_extraction_manifests(
    train_manifest: dict[str, Any],
    test_manifest: dict[str, Any],
) -> None:
    """Require train/test graphs to differ only by the declared split."""

    train_spec = train_manifest.get("extraction_spec")
    test_spec = test_manifest.get("extraction_spec")
    if not isinstance(train_spec, dict) or not isinstance(test_spec, dict):
        raise RuntimeError("train/test manifests must contain extraction specs")
    if train_spec.get("split") != "train" or test_spec.get("split") != "test":
        raise RuntimeError("train/test extraction specs declare the wrong splits")

    train_invariants = dict(train_spec)
    test_invariants = dict(test_spec)
    train_invariants.pop("split")
    test_invariants.pop("split")
    if train_invariants != test_invariants:
        differing_keys = sorted(
            key
            for key in train_invariants.keys() | test_invariants.keys()
            if train_invariants.get(key) != test_invariants.get(key)
        )
        raise RuntimeError(
            "train/test extraction specifications differ outside split: "
            + ", ".join(differing_keys)
        )


def _select_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return torch.device(requested)


def main() -> None:
    args = _parse_args()
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    train_validation: dict[str, Any] | None = None
    test_validation: dict[str, Any] | None = None
    if not args.allow_unvalidated_artifacts:
        train_validation = require_validated_graph_directory(
            args.train_dir,
            expected_split="train",
        )
        if args.test_dir:
            test_validation = require_validated_graph_directory(
                args.test_dir,
                expected_split="test",
            )
        train_manifest = json.loads(
            (args.train_dir / "manifest.json").read_text(encoding="utf-8")
        )
        train_response_ids = set(train_manifest.get("response_ids", []))
        if len(train_response_ids) != len(train_manifest.get("response_ids", [])):
            raise RuntimeError("training manifest contains duplicate response ids")
        if args.test_dir:
            test_manifest = json.loads(
                (args.test_dir / "manifest.json").read_text(encoding="utf-8")
            )
            require_compatible_extraction_manifests(
                train_manifest,
                test_manifest,
            )
            test_response_ids = set(test_manifest.get("response_ids", []))
            overlap = sorted(train_response_ids & test_response_ids)
            if overlap:
                raise RuntimeError(
                    f"train/test response-id overlap detected: {overlap[:10]}"
                )

    all_train_files = sorted(args.train_dir.glob("*.pt"))
    fit_files, val_files, calibration_files = split_files(
        all_train_files,
        val_ratio=args.val_ratio,
        calibration_ratio=args.calibration_ratio,
        seed=args.seed,
    )
    if not val_files:
        print(
            "[Warning] validation split is empty; checkpoint selection uses "
            "fit loss"
        )
    if not calibration_files and not args.allow_calibration_fallback:
        raise RuntimeError(
            "the independent calibration split is empty; add more training "
            "files, lower the split ratios, or explicitly pass "
            "--allow-calibration-fallback for a smoke test"
        )
    normalization = fit_normalization_stats(fit_files)
    sample = load_graph(fit_files[0], normalization)
    node_dim = int(sample["x"].size(1))
    hyperedge_dim = int(sample["he_attr"].size(1))

    device = _select_device(args.device)
    model = build_original_hypercharm(
        node_dim,
        hyperedge_dim,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        dropout=args.dropout,
        residual_mp=args.residual_mp,
    ).to(device)
    freeze_prediction_head(model)
    adapter = HyperCHARMEmbeddingAdapter(model)
    reference = estimate_reference_distribution(
        adapter,
        fit_files,
        normalization,
        max_tokens=args.reference_max_tokens,
        seed=args.seed,
        epsilon=args.reference_epsilon,
    )

    trainable_parameters = [
        parameter for parameter in model.parameters() if parameter.requires_grad
    ]
    optimizer = torch.optim.AdamW(
        trainable_parameters,
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    loss_weights = LossWeights(
        core=args.core_loss_weight,
        ranking=args.ranking_loss_weight,
        consistency=args.consistency_loss_weight,
        variance=args.variance_loss_weight,
    )
    history = fit_model(
        adapter,
        fit_files,
        val_files,
        normalization,
        reference,
        optimizer,
        epochs=args.epochs,
        patience=args.patience,
        contamination=args.contamination,
        corruption_ratio=args.corruption_ratio,
        feature_noise_scale=args.feature_noise_scale,
        incidence_swap_ratio=args.incidence_swap_ratio,
        ranking_margin=args.ranking_margin,
        variance_floor=args.variance_floor,
        seed=args.seed,
        weights=loss_weights,
        batch_size=args.batch_size,
        max_batch_incidences=args.max_batch_incidences,
    )
    for row in history:
        print(
            f"[Epoch {row['epoch']}] train={row['train_loss']:.6f} "
            f"val={row['val_loss']:.6f} core={row['train_core']:.6f} "
            f"rank={row['train_ranking']:.6f}"
        )

    threshold_files = calibration_files
    threshold_split = "calibration"
    if not threshold_files:
        threshold_files = val_files or fit_files
        threshold_split = "validation" if val_files else "fit_fallback"
        print(
            "[Warning] calibration split is empty; thresholds use "
            f"{threshold_split} files"
        )
    node_threshold, response_threshold = estimate_unlabeled_thresholds(
        adapter,
        threshold_files,
        normalization,
        reference,
        response_mode=args.response_mode,
        top_k=args.top_k,
        node_quantile=args.node_quantile,
        response_quantile=args.response_quantile,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    config = vars(args).copy()
    config["train_dir"] = str(args.train_dir)
    config["test_dir"] = str(args.test_dir) if args.test_dir else None
    config["output_dir"] = str(args.output_dir)
    config["model_class"] = "train_hypergraph.HyperCHARM"
    config["objective"] = "robust_deep_svdd_with_hypergraph_corruption_ranking"
    config["fit_files"] = len(fit_files)
    config["validation_files"] = len(val_files)
    config["calibration_files"] = len(calibration_files)
    config["fit_file_names"] = [path.name for path in fit_files]
    config["validation_file_names"] = [path.name for path in val_files]
    config["calibration_file_names"] = [
        path.name for path in calibration_files
    ]
    config["checkpoint_selection_split"] = (
        "validation" if val_files else "fit_fallback"
    )
    config["threshold_split"] = threshold_split
    config["node_threshold"] = node_threshold
    config["response_threshold"] = response_threshold
    config["node_dim"] = node_dim
    config["hyperedge_attr_dim"] = hyperedge_dim
    config["embedding_dim"] = int(reference.center.numel())
    config["normalization"] = normalization.as_dict()
    project_dir = Path(__file__).resolve().parent
    config["git_commit"] = _git_revision(project_dir)
    config["training_source_sha256"] = {
        name: _sha256_file(project_dir / name)
        for name in PIPELINE_SOURCE_FILES
    }
    config["train_extraction_fingerprint"] = (
        train_validation["extraction_fingerprint"]
        if train_validation is not None
        else None
    )
    config["test_extraction_fingerprint"] = (
        test_validation["extraction_fingerprint"]
        if test_validation is not None
        else None
    )
    config["train_graph_inventory_fingerprint"] = (
        train_validation["graph_inventory_fingerprint"]
        if train_validation is not None
        else None
    )
    config["test_graph_inventory_fingerprint"] = (
        test_validation["graph_inventory_fingerprint"]
        if test_validation is not None
        else None
    )
    run_id = _stable_fingerprint(config)
    config["run_id"] = run_id
    checkpoint_path = args.output_dir / "model.pt"
    _atomic_torch_save(
        checkpoint_path,
        {
            "model_state": model.state_dict(),
            "reference_center": reference.center.detach().cpu(),
            "reference_scale": reference.scale.detach().cpu(),
            "normalization": {
                "node_mean": normalization.node_mean,
                "node_scale": normalization.node_scale,
                "hyperedge_mean": normalization.hyperedge_mean,
                "hyperedge_scale": normalization.hyperedge_scale,
            },
            "config": config,
            "history": history,
        },
    )
    checkpoint_sha256 = _sha256_file(checkpoint_path)
    config["checkpoint_sha256"] = checkpoint_sha256
    _atomic_text_write(
        args.output_dir / "config.json",
        json.dumps(config, ensure_ascii=False, indent=2) + "\n",
    )

    if args.test_dir:
        test_files = sorted(args.test_dir.glob("*.pt"))
        prediction_path = args.output_dir / "predictions.jsonl"
        temporary_prediction_path = prediction_path.with_name(
            f".{prediction_path.name}.{os.getpid()}.tmp"
        )
        try:
            with temporary_prediction_path.open("w", encoding="utf-8") as handle:
                for path in test_files:
                    graph = load_graph(path, normalization)
                    prediction = build_prediction(
                        adapter,
                        graph,
                        reference,
                        sample_name=path.name,
                        node_threshold=node_threshold,
                        response_threshold=response_threshold,
                        response_mode=args.response_mode,
                        top_k=args.top_k,
                        min_segment_length=args.min_segment_length,
                        extraction_fingerprint=(
                            test_validation["extraction_fingerprint"]
                            if test_validation is not None
                            else None
                        ),
                        checkpoint_sha256=checkpoint_sha256,
                        run_id=run_id,
                    )
                    handle.write(json.dumps(prediction, ensure_ascii=False) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary_prediction_path, prediction_path)
        finally:
            temporary_prediction_path.unlink(missing_ok=True)
        print(f"Saved {len(test_files)} predictions to {prediction_path}")

    adapter.close()
    print(
        f"node_threshold={node_threshold:.6f} "
        f"response_threshold={response_threshold:.6f}"
    )


if __name__ == "__main__":
    main()
