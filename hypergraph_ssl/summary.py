"""Aggregate post-hoc metrics across seeds and ablation variants."""

from __future__ import annotations

import json
import statistics
from pathlib import Path
from typing import Any

SUMMARY_SCHEMA = "hypergraph-ssl-full-summary-v1"
AGGREGATED_METRICS = (
    "auroc",
    "orientation_free_auroc",
    "average_precision",
    "orientation_free_average_precision",
    "average_precision_lift",
    "f1_at_0_5",
    "ari",
    "nmi",
)


def _finite_metric(value: Any, *, path: Path, name: str) -> float | None:
    if value is None:
        return None
    if not isinstance(value, (int, float)):
        raise TypeError(f"metric {name} is not numeric: {path}")
    numeric = float(value)
    if not (-float("inf") < numeric < float("inf")):
        raise ValueError(f"metric {name} is not finite: {path}")
    return numeric


def _statistics(values: list[float]) -> dict[str, float | int]:
    return {
        "mean": statistics.fmean(values),
        "std": statistics.stdev(values) if len(values) > 1 else 0.0,
        "min": min(values),
        "max": max(values),
        "count": len(values),
    }


def _seed_from_directory(path: Path) -> int:
    prefix = "seed_"
    if not path.name.startswith(prefix):
        raise ValueError(f"run directory must be named seed_<integer>: {path}")
    try:
        return int(path.name[len(prefix) :])
    except ValueError as error:
        raise ValueError(f"invalid seed directory: {path}") from error


def summarize_experiment(runs_dir: str | Path) -> dict[str, Any]:
    root = Path(runs_dir).resolve(strict=True)
    evaluations = sorted(root.glob("*/seed_*/test.evaluation.json"))
    if not evaluations:
        raise ValueError(f"no completed evaluation runs found under {root}")

    grouped: dict[str, list[dict[str, Any]]] = {}
    observed_runs: set[tuple[str, int]] = set()
    for evaluation_path in evaluations:
        run_dir = evaluation_path.parent
        variant = run_dir.parent.name
        seed = _seed_from_directory(run_dir)
        identity = (variant, seed)
        if identity in observed_runs:
            raise ValueError(f"duplicate variant/seed run: {identity}")
        observed_runs.add(identity)
        evaluation = json.loads(evaluation_path.read_text(encoding="utf-8"))
        if evaluation.get("artifact_type") != "hypergraph_ssl_posthoc_evaluation_v1":
            raise ValueError(f"unsupported evaluation artifact: {evaluation_path}")
        mixture_path = run_dir / "mixture.json"
        mixture = (
            json.loads(mixture_path.read_text(encoding="utf-8"))
            if mixture_path.is_file()
            else {}
        )
        grouped.setdefault(variant, []).append(
            {
                "seed": seed,
                "evaluation": evaluation,
                "response_orientation_margin": mixture.get("response", {}).get(
                    "orientation_margin"
                ),
                "token_orientation_margin": mixture.get("token", {}).get(
                    "orientation_margin"
                ),
            }
        )

    variants: dict[str, Any] = {}
    for variant, rows in sorted(grouped.items()):
        rows.sort(key=lambda row: row["seed"])
        variant_report: dict[str, Any] = {
            "runs": len(rows),
            "seeds": [row["seed"] for row in rows],
        }
        for level in ("response", "token"):
            metric_report = {}
            for metric in AGGREGATED_METRICS:
                values = [
                    value
                    for row in rows
                    if (
                        value := _finite_metric(
                            row["evaluation"][level].get(metric),
                            path=root / variant / f"seed_{row['seed']}",
                            name=f"{level}.{metric}",
                        )
                    )
                    is not None
                ]
                if values:
                    metric_report[metric] = _statistics(values)
            variant_report[level] = metric_report
        orientation = {}
        for level in ("response", "token"):
            values = [
                float(row[f"{level}_orientation_margin"])
                for row in rows
                if row[f"{level}_orientation_margin"] is not None
            ]
            if values:
                orientation[level] = _statistics(values)
        variant_report["orientation_margin"] = orientation
        variants[variant] = variant_report
    return {
        "schema": SUMMARY_SCHEMA,
        "runs_dir": str(root),
        "completed_runs": len(evaluations),
        "variants": variants,
    }


def format_summary(report: dict[str, Any]) -> str:
    lines = [
        "variant\truns\tresponse_AUROC\tresponse_perm_AUROC\ttoken_AUROC\ttoken_perm_AUROC"
    ]
    for variant, values in report["variants"].items():
        response = values["response"]
        token = values["token"]

        def metric(level: dict[str, Any], name: str) -> str:
            summary = level.get(name)
            if summary is None:
                return "NA"
            return f"{summary['mean']:.4f}+/-{summary['std']:.4f}"

        lines.append(
            "\t".join(
                [
                    variant,
                    str(values["runs"]),
                    metric(response, "auroc"),
                    metric(response, "orientation_free_auroc"),
                    metric(token, "auroc"),
                    metric(token, "orientation_free_auroc"),
                ]
            )
        )
    return "\n".join(lines)


__all__ = ["SUMMARY_SCHEMA", "format_summary", "summarize_experiment"]
