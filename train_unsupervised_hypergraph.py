"""Train label-free anomaly detection on the project's saved attention hypergraphs."""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
from pathlib import Path
from typing import Any

import torch

from hypergraph_anomaly_scoring import (
    contiguous_anomaly_segments,
    robust_threshold,
)
from unsupervised_hypergraph import (
    LossWeights,
    UnsupervisedHypergraphDetector,
    compute_unsupervised_objective,
    score_hypergraph,
)


def _standardize(values: torch.Tensor) -> torch.Tensor:
    if not values.numel():
        return values
    mean = values.mean(dim=0, keepdim=True)
    std = values.std(dim=0, keepdim=True, unbiased=False)
    return (values - mean) / std.clamp_min(1e-6)


def normalize_graph(graph: dict[str, Any]) -> dict[str, Any]:
    """Clone and normalize the fields consumed by the unsupervised model."""
    normalized = dict(graph)
    x = graph["x"].detach().clone().to(torch.float32).clamp(-5.0, 5.0)
    edge_attr = graph["he_attr"].detach().clone().to(torch.float32).clamp(0.0, 1.0)
    normalized["x"] = _standardize(x)
    normalized["he_attr"] = _standardize(edge_attr)
    return normalized


def split_files(
    files: list[Path],
    *,
    val_ratio: float,
    seed: int,
) -> tuple[list[Path], list[Path]]:
    """Random, deterministic split that never reads hallucination labels."""
    if not files:
        raise ValueError("at least one training file is required")
    if not 0.0 <= val_ratio < 1.0:
        raise ValueError("val_ratio must be in [0, 1)")

    shuffled = sorted(files)
    random.Random(seed).shuffle(shuffled)
    if len(shuffled) == 1 or val_ratio == 0.0:
        return shuffled, []
    val_count = max(1, round(len(shuffled) * val_ratio))
    val_count = min(val_count, len(shuffled) - 1)
    return shuffled[val_count:], shuffled[:val_count]


def build_prediction(
    model: UnsupervisedHypergraphDetector,
    graph: dict[str, Any],
    *,
    sample_name: str,
    node_threshold: float,
    response_threshold: float,
    response_mode: str,
    top_k: int,
    min_segment_length: int,
) -> dict[str, Any]:
    """Build token, hyperedge, segment, and response anomaly output."""
    scores = score_hypergraph(
        model,
        graph,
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
    has_anomalous_node = bool(anomalous_nodes)
    return {
        "sample": sample_name,
        "response_idx": response_idx,
        "node_threshold": node_threshold,
        "response_threshold": response_threshold,
        "node_scores": node_values,
        "hyperedge_scores": edge_values,
        "anomalous_node_indices": anomalous_nodes,
        "segments": segments,
        "has_anomalous_node": has_anomalous_node,
        "response_score": scores.response,
        "is_anomalous_response": (
            has_anomalous_node or scores.response > response_threshold
        ),
    }


def load_graph(path: Path) -> dict[str, Any]:
    graph = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(graph, dict):
        raise TypeError(f"{path} does not contain a hypergraph dictionary")
    return normalize_graph(graph)


def _validation_loss(
    model: UnsupervisedHypergraphDetector,
    files: list[Path],
    *,
    node_mask_ratio: float,
    hyperedge_mask_ratio: float,
    weights: LossWeights,
    seed: int,
) -> float:
    if not files:
        return math.nan
    model.eval()
    values: list[float] = []
    with torch.no_grad():
        for index, path in enumerate(files):
            graph = load_graph(path)
            losses = compute_unsupervised_objective(
                model,
                graph,
                node_mask_ratio=node_mask_ratio,
                hyperedge_mask_ratio=hyperedge_mask_ratio,
                weights=weights,
                generator=torch.Generator().manual_seed(seed + index),
            )
            values.append(float(losses.total.item()))
    return sum(values) / len(values)


def fit_model(
    model: UnsupervisedHypergraphDetector,
    train_files: list[Path],
    val_files: list[Path],
    optimizer: torch.optim.Optimizer,
    *,
    epochs: int,
    patience: int,
    node_mask_ratio: float,
    hyperedge_mask_ratio: float,
    seed: int,
    weights: LossWeights | None = None,
    max_grad_norm: float = 1.0,
) -> list[dict[str, float | int]]:
    """Fit on unlabeled graph files and select by self-supervised validation loss."""
    weights = weights or LossWeights()
    if not train_files:
        raise ValueError("train_files must not be empty")
    if epochs <= 0 or patience <= 0:
        raise ValueError("epochs and patience must be positive")

    history: list[dict[str, float | int]] = []
    best_value = math.inf
    best_state = copy.deepcopy(model.state_dict())
    stale_epochs = 0
    order_rng = random.Random(seed)
    mask_generator = torch.Generator().manual_seed(seed)

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_files = list(train_files)
        order_rng.shuffle(epoch_files)
        train_values: list[float] = []
        for path in epoch_files:
            graph = load_graph(path)
            losses = compute_unsupervised_objective(
                model,
                graph,
                node_mask_ratio=node_mask_ratio,
                hyperedge_mask_ratio=hyperedge_mask_ratio,
                weights=weights,
                generator=mask_generator,
            )
            optimizer.zero_grad()
            losses.total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()
            train_values.append(float(losses.total.item()))

        train_loss = sum(train_values) / len(train_values)
        val_loss = _validation_loss(
            model,
            val_files,
            node_mask_ratio=node_mask_ratio,
            hyperedge_mask_ratio=hyperedge_mask_ratio,
            weights=weights,
            seed=seed + 100_000,
        )
        selection_loss = train_loss if math.isnan(val_loss) else val_loss
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": selection_loss,
            }
        )

        if selection_loss < best_value:
            best_value = selection_loss
            best_state = copy.deepcopy(model.state_dict())
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= patience:
                break

    model.load_state_dict(best_state)
    return history


def estimate_unlabeled_thresholds(
    model: UnsupervisedHypergraphDetector,
    files: list[Path],
    *,
    response_mode: str,
    top_k: int,
    mad_scale: float,
) -> tuple[float, float]:
    response_nodes: list[float] = []
    responses: list[float] = []
    for path in files:
        graph = load_graph(path)
        scores = score_hypergraph(
            model,
            graph,
            response_mode=response_mode,
            top_k=top_k,
        )
        response_idx = int(graph["response_idx"])
        response_nodes.extend(scores.node[response_idx:].detach().cpu().tolist())
        responses.append(scores.response)
    return (
        robust_threshold(response_nodes, mad_scale=mad_scale),
        robust_threshold(responses, mad_scale=mad_scale),
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Label-free reconstruction and contrastive anomaly detection on "
            "the existing attention hypergraphs."
        )
    )
    parser.add_argument("--train-dir", type=Path, required=True)
    parser.add_argument("--test-dir", type=Path)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("unsupervised_hypergraph_outputs"),
    )
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--node-mask-ratio", type=float, default=0.15)
    parser.add_argument("--hyperedge-mask-ratio", type=float, default=0.15)
    parser.add_argument("--node-loss-weight", type=float, default=1.0)
    parser.add_argument("--hyperedge-loss-weight", type=float, default=0.5)
    parser.add_argument("--incidence-loss-weight", type=float, default=1.0)
    parser.add_argument("--contrastive-loss-weight", type=float, default=0.2)
    parser.add_argument(
        "--response-mode",
        choices=("max", "mean", "topk_mean"),
        default="max",
    )
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--mad-scale", type=float, default=3.5)
    parser.add_argument("--min-segment-length", type=int, default=1)
    return parser.parse_args()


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

    all_train_files = sorted(args.train_dir.glob("*.pt"))
    train_files, val_files = split_files(
        all_train_files,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )
    sample = load_graph(train_files[0])
    node_dim = int(sample["x"].size(1))
    hyperedge_attr_dim = int(sample["he_attr"].size(1))
    hyperedge_mark = sample.get("he_mark")
    hyperedge_mark_dim = (
        int(hyperedge_mark.size(1))
        if torch.is_tensor(hyperedge_mark) and hyperedge_mark.ndim == 2
        else 0
    )

    device = _select_device(args.device)
    model = UnsupervisedHypergraphDetector(
        node_dim=node_dim,
        hyperedge_attr_dim=hyperedge_attr_dim,
        hyperedge_mark_dim=hyperedge_mark_dim,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    loss_weights = LossWeights(
        node_reconstruction=args.node_loss_weight,
        hyperedge_reconstruction=args.hyperedge_loss_weight,
        incidence_reconstruction=args.incidence_loss_weight,
        contrastive=args.contrastive_loss_weight,
    )
    history = fit_model(
        model,
        train_files,
        val_files,
        optimizer,
        epochs=args.epochs,
        patience=args.patience,
        node_mask_ratio=args.node_mask_ratio,
        hyperedge_mask_ratio=args.hyperedge_mask_ratio,
        seed=args.seed,
        weights=loss_weights,
    )
    for row in history:
        print(
            f"[Epoch {row['epoch']}] train={row['train_loss']:.6f} "
            f"val={row['val_loss']:.6f}"
        )

    node_threshold, response_threshold = estimate_unlabeled_thresholds(
        model,
        train_files,
        response_mode=args.response_mode,
        top_k=args.top_k,
        mad_scale=args.mad_scale,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    config = vars(args).copy()
    config["train_dir"] = str(args.train_dir)
    config["test_dir"] = str(args.test_dir) if args.test_dir else None
    config["output_dir"] = str(args.output_dir)
    config["node_threshold"] = node_threshold
    config["response_threshold"] = response_threshold
    config["node_dim"] = node_dim
    config["hyperedge_attr_dim"] = hyperedge_attr_dim
    config["hyperedge_mark_dim"] = hyperedge_mark_dim

    torch.save(
        {
            "model_state": model.state_dict(),
            "config": config,
            "history": history,
        },
        args.output_dir / "model.pt",
    )
    (args.output_dir / "config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    if args.test_dir:
        test_files = sorted(args.test_dir.glob("*.pt"))
        prediction_path = args.output_dir / "predictions.jsonl"
        with prediction_path.open("w", encoding="utf-8") as handle:
            for path in test_files:
                graph = load_graph(path)
                prediction = build_prediction(
                    model,
                    graph,
                    sample_name=path.name,
                    node_threshold=node_threshold,
                    response_threshold=response_threshold,
                    response_mode=args.response_mode,
                    top_k=args.top_k,
                    min_segment_length=args.min_segment_length,
                )
                handle.write(json.dumps(prediction, ensure_ascii=False) + "\n")
        print(f"Saved {len(test_files)} predictions to {prediction_path}")

    print(
        f"node_threshold={node_threshold:.6f} "
        f"response_threshold={response_threshold:.6f}"
    )


if __name__ == "__main__":
    main()
