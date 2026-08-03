"""Command line interface for direct hypergraph self-supervised experiments."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import torch

from .artifacts import load_encoder_checkpoint, save_encoder_checkpoint
from .data import prepare_partial_cache
from .embedding import extract_embedding_set
from .evaluation import evaluate_predictions
from .model import WeightedHypergraphEncoder
from .pipeline import fit_mixture_bundle, score_embedding_set
from .store import PreparedGraphStore
from .summary import format_summary, summarize_experiment
from .training import TrainingConfig, fit_encoder, seed_everything


def _select_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return torch.device(requested)


def _atomic_text(path: Path, content: str) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite output: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(content, encoding="utf-8")
    os.replace(temporary, path)


def _read_json_lines(path: Path) -> list[dict[str, Any]]:
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not all(isinstance(row, dict) for row in rows):
        raise ValueError(f"JSONL rows must be objects: {path}")
    return rows


def _require_checkpoint_contract(
    artifact: dict[str, Any],
    store: PreparedGraphStore,
) -> None:
    expected = artifact.get("prepared_contract", {})
    for key in ("schema", "tau", "num_layers", "num_heads"):
        if expected.get(key) != store.manifest.get(key):
            raise ValueError(f"checkpoint/prepared contract mismatch: {key}")


def _prepare(args: argparse.Namespace) -> None:
    def print_progress(current: int, total: int) -> None:
        if current == 1 or current == total or current % 25 == 0:
            print(
                json.dumps(
                    {"event": "prepare_progress", "current": current, "total": total}
                ),
                flush=True,
            )

    report = prepare_partial_cache(
        args.input_dir,
        args.output_dir,
        tau=args.tau,
        validation_fraction=args.validation_fraction,
        test_fraction=args.test_fraction,
        seed=args.seed,
        max_samples=args.max_samples,
        on_sample=print_progress,
    )
    print(json.dumps(report, sort_keys=True), flush=True)


def _train(args: argparse.Namespace) -> None:
    device = _select_device(args.device)
    store = PreparedGraphStore(args.prepared_dir)
    seed_everything(args.seed, device)
    layers = int(store.manifest["num_layers"])
    heads = int(store.manifest["num_heads"])
    model = WeightedHypergraphEncoder(
        node_input_dim=layers * heads,
        attention_layers=layers,
        attention_heads=heads,
        hidden_dim=args.hidden_dim,
        embedding_dim=args.embedding_dim,
        message_passing_steps=args.message_passing_steps,
        dropout=args.dropout,
        aggregation_chunk_size=args.aggregation_chunk_size,
    )
    config = TrainingConfig(
        epochs=args.epochs,
        patience=args.patience,
        batch_size=args.batch_size,
        max_batch_incidences=args.max_batch_incidences,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        mask_probability=args.mask_probability,
        consistency_weight=args.consistency_weight,
        variance_weight=args.variance_weight,
        covariance_weight=args.covariance_weight,
        local_global_weight=args.local_global_weight,
        local_global_temperature=args.local_global_temperature,
        variance_queue_size=args.variance_queue_size,
        gradient_clip=args.gradient_clip,
        seed=args.seed,
    )

    def print_epoch(row: dict[str, float | int]) -> None:
        print(json.dumps({"event": "epoch", **row}, sort_keys=True), flush=True)

    result = fit_encoder(
        model,
        store,
        device=device,
        config=config,
        on_epoch=print_epoch,
    )
    artifact = save_encoder_checkpoint(
        args.output,
        model,
        result,
        config,
        prepared_manifest=store.manifest,
    )
    summary = {
        "event": "training_complete",
        "output": str(Path(args.output).resolve()),
        "device": str(device),
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "best_epoch": result.best_epoch,
        "best_validation_loss": result.best_validation_loss,
        "epochs_ran": len(result.history),
        "optimizer_steps": result.optimizer_steps,
        "parameter_update_l2": result.parameter_update_l2,
        "final_train_effective_batch_size": result.history[-1][
            "train_effective_batch_size"
        ],
        "final_train_singleton_batch_fraction": result.history[-1][
            "train_singleton_batch_fraction"
        ],
        "final_train_queue_reference_mean": result.history[-1][
            "train_queue_reference_mean"
        ],
        "message_passing_steps": artifact["model_config"]["message_passing_steps"],
        "cuda_peak_memory_bytes": (
            int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0
        ),
    }
    print(json.dumps(summary, sort_keys=True), flush=True)


def _fit_mixture(args: argparse.Namespace) -> None:
    device = _select_device(args.device)
    store = PreparedGraphStore(args.prepared_dir)
    model, checkpoint = load_encoder_checkpoint(args.checkpoint, device=device)
    _require_checkpoint_contract(checkpoint, store)
    embeddings = extract_embedding_set(
        model,
        store,
        partition="train",
        device=device,
        batch_size=args.batch_size,
        max_batch_incidences=args.max_batch_incidences,
    )
    bundle = fit_mixture_bundle(
        embeddings,
        seed=args.seed,
        n_init=args.n_init,
        reg_covar=args.reg_covar,
        max_fit_tokens=args.max_fit_tokens,
    )
    _atomic_text(args.output, json.dumps(bundle, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "event": "mixture_complete",
                "output": str(args.output.resolve()),
                "response_weights": bundle["response"]["weights"],
                "response_component_anchor": bundle["response"]["component_anchor"],
                "token_weights": bundle["token"]["weights"],
                "token_component_anchor": bundle["token"]["component_anchor"],
            },
            sort_keys=True,
        ),
        flush=True,
    )


def _score(args: argparse.Namespace) -> None:
    device = _select_device(args.device)
    store = PreparedGraphStore(args.prepared_dir)
    model, checkpoint = load_encoder_checkpoint(args.checkpoint, device=device)
    _require_checkpoint_contract(checkpoint, store)
    bundle = json.loads(args.mixture.read_text(encoding="utf-8"))
    embeddings = extract_embedding_set(
        model,
        store,
        partition=args.partition,
        device=device,
        batch_size=args.batch_size,
        max_batch_incidences=args.max_batch_incidences,
    )
    predictions = score_embedding_set(bundle, embeddings, threshold=args.threshold)
    content = "".join(json.dumps(row, sort_keys=True) + "\n" for row in predictions)
    _atomic_text(args.output, content)
    print(
        json.dumps(
            {
                "event": "scoring_complete",
                "partition": args.partition,
                "samples": len(predictions),
                "output": str(args.output.resolve()),
            },
            sort_keys=True,
        ),
        flush=True,
    )


def _evaluate(args: argparse.Namespace) -> None:
    predictions = _read_json_lines(args.predictions)
    all_labels = _read_json_lines(args.evaluation_labels)
    prediction_ids = {str(row["response_id"]) for row in predictions}
    labels = [row for row in all_labels if str(row["response_id"]) in prediction_ids]
    report = evaluate_predictions(predictions, labels)
    _atomic_text(args.output, json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, sort_keys=True), flush=True)


def _summarize(args: argparse.Namespace) -> None:
    report = summarize_experiment(args.runs_dir)
    content = json.dumps(report, indent=2, sort_keys=True) + "\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(content, encoding="utf-8")
    os.replace(temporary, args.output)
    print(format_summary(report), flush=True)
    print(
        json.dumps(
            {
                "event": "summary_complete",
                "completed_runs": report["completed_runs"],
                "output": str(args.output.resolve()),
            },
            sort_keys=True,
        ),
        flush=True,
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m hypergraph_ssl",
        description="Direct label-free learning on weighted attention hypergraphs",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    prepare = subparsers.add_parser(
        "prepare", help="build a label-isolated graph store"
    )
    prepare.add_argument("--input-dir", type=Path, required=True)
    prepare.add_argument("--output-dir", type=Path, required=True)
    prepare.add_argument("--tau", type=float, required=True)
    prepare.add_argument("--validation-fraction", type=float, default=0.2)
    prepare.add_argument("--test-fraction", type=float, default=0.2)
    prepare.add_argument("--seed", type=int, default=20260803)
    prepare.add_argument("--max-samples", type=int)
    prepare.set_defaults(func=_prepare)

    train = subparsers.add_parser("train", help="fit the masked hypergraph encoder")
    train.add_argument("--prepared-dir", type=Path, required=True)
    train.add_argument("--output", type=Path, required=True)
    train.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--epochs", type=int, default=30)
    train.add_argument("--patience", type=int, default=5)
    train.add_argument("--batch-size", type=int, default=4)
    train.add_argument("--max-batch-incidences", type=int, default=250_000)
    train.add_argument("--learning-rate", type=float, default=1e-4)
    train.add_argument("--weight-decay", type=float, default=1e-4)
    train.add_argument("--hidden-dim", type=int, default=128)
    train.add_argument("--embedding-dim", type=int, default=64)
    train.add_argument("--message-passing-steps", type=int, default=2)
    train.add_argument("--dropout", type=float, default=0.1)
    train.add_argument("--aggregation-chunk-size", type=int, default=250_000)
    train.add_argument("--mask-probability", type=float, default=0.2)
    train.add_argument("--consistency-weight", type=float, default=0.1)
    train.add_argument("--variance-weight", type=float, default=0.1)
    train.add_argument("--covariance-weight", type=float, default=0.01)
    train.add_argument("--local-global-weight", type=float, default=0.1)
    train.add_argument("--local-global-temperature", type=float, default=0.2)
    train.add_argument("--variance-queue-size", type=int, default=256)
    train.add_argument("--gradient-clip", type=float, default=1.0)
    train.set_defaults(func=_train)

    mixture = subparsers.add_parser("fit-mixture", help="fit free-proportion modes")
    mixture.add_argument("--prepared-dir", type=Path, required=True)
    mixture.add_argument("--checkpoint", type=Path, required=True)
    mixture.add_argument("--output", type=Path, required=True)
    mixture.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    mixture.add_argument("--seed", type=int, default=42)
    mixture.add_argument("--batch-size", type=int, default=4)
    mixture.add_argument("--max-batch-incidences", type=int, default=250_000)
    mixture.add_argument("--n-init", type=int, default=10)
    mixture.add_argument("--reg-covar", type=float, default=1e-5)
    mixture.add_argument("--max-fit-tokens", type=int, default=200_000)
    mixture.set_defaults(func=_fit_mixture)

    score = subparsers.add_parser("score", help="score one frozen partition")
    score.add_argument("--prepared-dir", type=Path, required=True)
    score.add_argument("--checkpoint", type=Path, required=True)
    score.add_argument("--mixture", type=Path, required=True)
    score.add_argument("--output", type=Path, required=True)
    score.add_argument(
        "--partition", choices=("train", "validation", "test"), default="test"
    )
    score.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    score.add_argument("--batch-size", type=int, default=4)
    score.add_argument("--max-batch-incidences", type=int, default=250_000)
    score.add_argument("--threshold", type=float, default=0.5)
    score.set_defaults(func=_score)

    evaluate = subparsers.add_parser("evaluate", help="attach labels post hoc")
    evaluate.add_argument("--predictions", type=Path, required=True)
    evaluate.add_argument("--evaluation-labels", type=Path, required=True)
    evaluate.add_argument("--output", type=Path, required=True)
    evaluate.set_defaults(func=_evaluate)

    summarize = subparsers.add_parser(
        "summarize", help="aggregate multi-seed and ablation evaluations"
    )
    summarize.add_argument("--runs-dir", type=Path, required=True)
    summarize.add_argument("--output", type=Path, required=True)
    summarize.set_defaults(func=_summarize)
    return parser


def main() -> None:
    args = _parser().parse_args()
    args.func(args)


__all__ = ["main"]
