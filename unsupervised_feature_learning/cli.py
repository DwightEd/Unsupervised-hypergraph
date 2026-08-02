"""Command-line feature audit and one-class scoring pipeline."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import torch

from .artifacts import (
    detector_from_artifact,
    load_detector_artifact,
    load_feature_artifact,
    require_matching_schema,
    save_detector_artifact,
    save_feature_artifact,
)
from .detectors import (
    QuantileCalibrator,
    RobustDiagonalDetector,
    ShrinkageMahalanobisDetector,
)
from .features import ResponseFeatureExtractor


def _json_value(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            raise ValueError("contract metadata must be scalar")
        return _json_value(value.item())
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("contract metadata must be finite")
        return value
    raise ValueError(f"unsupported contract metadata type: {type(value).__name__}")


def _contract(raw: dict[str, Any], kind: str) -> tuple[tuple[str, Any], ...]:
    if kind == "graph":
        names = ("construction_policy", "builder_schema", "input_policy", "tau")
    else:
        names = ("input_policy", "attention_floor", "cache_dtype")
    return tuple(
        (name, _json_value(raw[name]) if name in raw else "<missing>")
        for name in names
    )


def _safe_graph_load(path: Path) -> dict[str, Any]:
    raw = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(raw, dict):
        raise TypeError(f"{path} does not contain a tensor dictionary")
    return raw


def _write_json(path: Path, value: Any):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _write_jsonl(path: Path, rows: list[dict[str, Any]]):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = "".join(
        json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows
    )
    path.write_text(payload, encoding="utf-8")


def _read_index(path: Path, expected_rows: int) -> list[dict[str, Any]]:
    records = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(records) != expected_rows:
        raise ValueError("feature index row count does not match feature values")
    for row_index, record in enumerate(records):
        if set(record) != {"row", "relative_path"} or record["row"] != row_index:
            raise ValueError("feature index has an invalid row contract")
    return records


def _extract(args: argparse.Namespace) -> int:
    input_dir = Path(args.input_dir).resolve()
    output = Path(args.output).resolve()
    index_output = Path(args.index_output).resolve()
    files = sorted(
        path
        for path in input_dir.rglob("*.pt")
        if path.resolve() not in {output, index_output}
    )
    if not files:
        raise ValueError(f"no .pt files found under {input_dir}")
    extractor = ResponseFeatureExtractor(args.schema, tau=args.tau)
    vectors = []
    index_rows = []
    expected_contract = None
    for row, path in enumerate(files):
        raw = _safe_graph_load(path)
        contract = _contract(raw, args.kind)
        if expected_contract is None:
            expected_contract = contract
        elif contract != expected_contract:
            raise ValueError(
                f"mixed extraction contracts: {path} differs from the first input"
            )
        vectors.append(extractor.transform_one(raw, kind=args.kind).values)
        index_rows.append(
            {"row": row, "relative_path": path.relative_to(input_dir).as_posix()}
        )
    values = torch.stack(vectors)
    config: dict[str, Any] = {"kind": args.kind}
    if args.tau is not None:
        config["tau"] = float(args.tau)
    save_feature_artifact(
        output,
        values=values,
        schema=extractor.schema,
        config=config,
    )
    _write_jsonl(index_output, index_rows)
    print(
        json.dumps(
            {
                "state": "complete",
                "samples": len(files),
                "dimension": extractor.schema.dimension,
                "schema_id": extractor.schema.schema_id,
                "output": str(output),
                "index_output": str(index_output),
            },
            sort_keys=True,
        )
    )
    return 0


def _inspect(args: argparse.Namespace) -> int:
    artifact = load_feature_artifact(args.features)
    values = artifact["values"].to(torch.float64)
    rows = []
    for index, name in enumerate(artifact["feature_names"]):
        column = values[:, index]
        quantiles = torch.quantile(
            column,
            torch.tensor([0.10, 0.50, 0.90], dtype=torch.float64),
        )
        rows.append(
            {
                "name": name,
                "mean": float(column.mean()),
                "std": float(column.std(unbiased=False)),
                "q10": float(quantiles[0]),
                "q50": float(quantiles[1]),
                "q90": float(quantiles[2]),
                "zero_fraction": float((column == 0).to(torch.float64).mean()),
            }
        )
    summary = {
        "artifact_type": "feature_summary_v1",
        "schema_id": artifact["schema_id"],
        "schema_sha256": artifact["schema_sha256"],
        "rows": int(values.size(0)),
        "dimensions": int(values.size(1)),
        "constant_dimensions": sum(row["std"] == 0.0 for row in rows),
        "features": rows,
    }
    _write_json(Path(args.output), summary)
    return 0


def _fit(args: argparse.Namespace) -> int:
    artifact = load_feature_artifact(args.features)
    if args.detector == "robust-diagonal":
        detector = RobustDiagonalDetector(eps=args.eps)
    else:
        detector = ShrinkageMahalanobisDetector(
            shrinkage=args.shrinkage,
            eps=args.eps,
        )
    detector.fit(artifact["values"])
    save_detector_artifact(
        args.output,
        detector=detector,
        schema_sha256=artifact["schema_sha256"],
        schema_id=artifact["schema_id"],
        reference_assumption=args.reference_assumption,
    )
    return 0


def _calibrate(args: argparse.Namespace) -> int:
    detector_artifact = load_detector_artifact(args.detector)
    features = load_feature_artifact(args.features)
    require_matching_schema(features, detector_artifact)
    detector = detector_from_artifact(detector_artifact)
    scores = detector.score_samples(features["values"])
    calibrator = QuantileCalibrator().fit(scores, quantile=args.quantile)
    save_detector_artifact(
        args.output,
        detector=detector,
        schema_sha256=detector_artifact["schema_sha256"],
        schema_id=detector_artifact["schema_id"],
        reference_assumption=detector_artifact["reference_assumption"],
        calibration={
            "quantile": float(calibrator.quantile),
            "threshold": float(calibrator.threshold),
        },
    )
    return 0


def _score(args: argparse.Namespace) -> int:
    detector_artifact = load_detector_artifact(args.detector)
    features = load_feature_artifact(args.features)
    require_matching_schema(features, detector_artifact)
    detector = detector_from_artifact(detector_artifact)
    scores = detector.score_samples(features["values"])
    index_rows = (
        _read_index(Path(args.index), scores.numel())
        if args.index is not None
        else [{"row": row} for row in range(scores.numel())]
    )
    calibration = detector_artifact["calibration"]
    rows = []
    for row, score in zip(index_rows, scores.tolist(), strict=True):
        result = dict(row)
        result["anomaly_score"] = float(score)
        if calibration is not None:
            result["is_anomaly"] = bool(score > calibration["threshold"])
        rows.append(result)
    _write_jsonl(Path(args.output), rows)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Label-isolated attention-hypergraph feature learning"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    extract = subparsers.add_parser("extract", help="extract fixed-width features")
    extract.add_argument("--input-dir", required=True)
    extract.add_argument("--kind", required=True, choices=("graph", "cache"))
    extract.add_argument(
        "--schema",
        required=True,
        choices=("graph_core_v1", "graph_depth6_v1", "cache_enriched_v1"),
    )
    extract.add_argument("--tau", type=float)
    extract.add_argument("--output", required=True)
    extract.add_argument("--index-output", required=True)
    extract.set_defaults(handler=_extract)

    inspect = subparsers.add_parser("inspect", help="summarize unlabeled features")
    inspect.add_argument("--features", required=True)
    inspect.add_argument("--output", required=True)
    inspect.set_defaults(handler=_inspect)

    fit = subparsers.add_parser("fit", help="fit a one-class reference model")
    fit.add_argument("--features", required=True)
    fit.add_argument(
        "--detector",
        required=True,
        choices=("robust-diagonal", "shrinkage-mahalanobis"),
    )
    fit.add_argument("--shrinkage", type=float, default=0.1)
    fit.add_argument("--eps", type=float, default=1e-5)
    fit.add_argument(
        "--reference-assumption",
        required=True,
        choices=("clean-reference", "mostly-normal"),
        help="claim recorded in the artifact; neither choice is prevalence-free",
    )
    fit.add_argument("--output", required=True)
    fit.set_defaults(handler=_fit)

    calibrate = subparsers.add_parser(
        "calibrate", help="fit an unlabeled quantile on a separate reference split"
    )
    calibrate.add_argument("--detector", required=True)
    calibrate.add_argument("--features", required=True)
    calibrate.add_argument("--quantile", type=float, default=0.95)
    calibrate.add_argument("--output", required=True)
    calibrate.set_defaults(handler=_calibrate)

    score = subparsers.add_parser("score", help="score features without reading labels")
    score.add_argument("--detector", required=True)
    score.add_argument("--features", required=True)
    score.add_argument("--index")
    score.add_argument("--output", required=True)
    score.set_defaults(handler=_score)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "extract":
        if args.kind == "cache" and args.schema != "cache_enriched_v1":
            raise ValueError("cache inputs require --schema cache_enriched_v1")
        if args.kind == "graph" and args.schema == "cache_enriched_v1":
            raise ValueError("cache_enriched_v1 requires --kind cache")
        if args.kind == "cache" and args.tau is None:
            raise ValueError("cache feature extraction requires --tau")
        if args.kind == "graph" and args.tau is not None:
            raise ValueError("graph feature extraction does not accept --tau")
    return int(args.handler(args))


__all__ = ["build_parser", "main"]

