"""CLI for the attention-only versus attributed-graph node pilot."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from hypergraph_ssl.evaluation import evaluate_predictions

from .model import (
    AttributeGraphMixtureBundle,
    VARIANTS,
    fit_mixture_bundle_streaming,
    score_graph,
)
from .store import PreparedAttributeGraphStore, prepare_partial_cache


def _atomic_text(path: Path, content: str) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(content, encoding="utf-8")
    os.replace(temporary, path)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not all(isinstance(row, dict) for row in rows):
        raise ValueError(f"JSONL rows must be objects: {path}")
    return rows


def _prepare(args: argparse.Namespace) -> None:
    def progress(current: int, total: int) -> None:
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
        on_sample=progress,
    )
    print(json.dumps(report, sort_keys=True), flush=True)


def _fit(args: argparse.Namespace) -> None:
    store = PreparedAttributeGraphStore(args.prepared_dir)
    bundle = fit_mixture_bundle_streaming(
        lambda: store.iter_partition("train"),
        seed=args.seed,
        n_init=args.n_init,
        reg_covar=args.reg_covar,
        response_temperature=args.response_temperature,
    )
    artifact = bundle.to_dict()
    artifact["prepared_contract"] = {
        key: store.manifest[key]
        for key in ("schema", "graph_schema", "tau", "num_layers", "num_heads")
    }
    _atomic_text(
        Path(args.output),
        json.dumps(artifact, indent=2, sort_keys=True) + "\n",
    )
    print(
        json.dumps(
            {
                "event": "mixture_fit_complete",
                "output": str(Path(args.output).resolve()),
                "variants": {
                    name: {
                        "weights": model.weights.tolist(),
                        "component_anchor": model.component_anchor.tolist(),
                    }
                    for name, model in bundle.variants.items()
                },
            },
            sort_keys=True,
        ),
        flush=True,
    )


def _load_bundle(path: Path, store: PreparedAttributeGraphStore) -> AttributeGraphMixtureBundle:
    payload = json.loads(path.read_text(encoding="utf-8"))
    contract = payload.get("prepared_contract", {})
    for key in ("schema", "graph_schema", "tau", "num_layers", "num_heads"):
        if contract.get(key) != store.manifest.get(key):
            raise ValueError(f"model/prepared contract mismatch: {key}")
    return AttributeGraphMixtureBundle.from_dict(payload)


def _score(args: argparse.Namespace) -> None:
    store = PreparedAttributeGraphStore(args.prepared_dir)
    bundle = _load_bundle(Path(args.model), store)
    rows = []
    for graph in store.iter_partition(args.partition):
        token_scores, response_score = score_graph(
            bundle,
            graph,
            variant=args.variant,
        )
        rows.append(
            {
                "response_id": graph["response_id"],
                "source_id": graph["source_id"],
                "variant": args.variant,
                "response_score": response_score,
                "token_scores": token_scores.tolist(),
            }
        )
    if not rows:
        raise ValueError(f"partition contains no graphs: {args.partition}")
    _atomic_text(
        Path(args.output),
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
    )
    print(
        json.dumps(
            {
                "event": "scoring_complete",
                "variant": args.variant,
                "partition": args.partition,
                "samples": len(rows),
                "output": str(Path(args.output).resolve()),
            },
            sort_keys=True,
        ),
        flush=True,
    )


def _evaluate(args: argparse.Namespace) -> None:
    predictions = _read_jsonl(Path(args.predictions))
    prediction_ids = {str(row["response_id"]) for row in predictions}
    labels = [
        row
        for row in _read_jsonl(Path(args.evaluation_labels))
        if str(row["response_id"]) in prediction_ids
    ]
    report = evaluate_predictions(predictions, labels)
    report["artifact_type"] = "attribute_graph_posthoc_evaluation_v1"
    report["variant"] = str(predictions[0].get("variant", "unknown"))
    _atomic_text(
        Path(args.output),
        json.dumps(report, indent=2, sort_keys=True) + "\n",
    )
    print(json.dumps(report, sort_keys=True), flush=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compare attention-only node mixtures with an attributed graph"
    )
    commands = parser.add_subparsers(dest="command", required=True)

    prepare = commands.add_parser("prepare")
    prepare.add_argument("--input-dir", required=True)
    prepare.add_argument("--output-dir", required=True)
    prepare.add_argument("--tau", type=float, required=True)
    prepare.add_argument("--validation-fraction", type=float, default=0.2)
    prepare.add_argument("--test-fraction", type=float, default=0.2)
    prepare.add_argument("--seed", type=int, default=20260803)
    prepare.add_argument("--max-samples", type=int)
    prepare.set_defaults(handler=_prepare)

    fit = commands.add_parser("fit")
    fit.add_argument("--prepared-dir", required=True)
    fit.add_argument("--output", required=True)
    fit.add_argument("--seed", type=int, default=42)
    fit.add_argument("--n-init", type=int, default=20)
    fit.add_argument("--reg-covar", type=float, default=1e-5)
    fit.add_argument("--response-temperature", type=float, default=0.1)
    fit.set_defaults(handler=_fit)

    score = commands.add_parser("score")
    score.add_argument("--prepared-dir", required=True)
    score.add_argument("--model", required=True)
    score.add_argument("--variant", choices=VARIANTS, required=True)
    score.add_argument(
        "--partition", choices=("train", "validation", "test"), default="test"
    )
    score.add_argument("--output", required=True)
    score.set_defaults(handler=_score)

    evaluate = commands.add_parser("evaluate")
    evaluate.add_argument("--predictions", required=True)
    evaluate.add_argument("--evaluation-labels", required=True)
    evaluate.add_argument("--output", required=True)
    evaluate.set_defaults(handler=_evaluate)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.handler(args)


__all__ = ["build_parser", "main"]
