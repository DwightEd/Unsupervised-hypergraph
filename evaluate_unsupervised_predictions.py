"""Evaluate saved anomaly predictions against held-out RAGTruth labels."""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch


class AlignmentError(ValueError):
    """Raised when graph files and prediction records cannot be aligned."""


def _binary_values(values: Sequence[Any], *, name: str) -> list[int]:
    binary: list[int] = []
    for index, value in enumerate(values):
        number = float(value)
        if not math.isfinite(number) or number not in (0.0, 1.0):
            raise ValueError(f"{name}[{index}] must be 0 or 1, got {value!r}")
        binary.append(int(number))
    return binary


def _score_values(values: Sequence[Any], *, name: str) -> list[float]:
    scores: list[float] = []
    for index, value in enumerate(values):
        number = float(value)
        if not math.isfinite(number):
            raise ValueError(f"{name}[{index}] must be finite, got {value!r}")
        scores.append(number)
    return scores


def _validated_ranking_inputs(
    labels: Sequence[Any],
    scores: Sequence[Any],
) -> tuple[list[int], list[float]]:
    binary_labels = _binary_values(labels, name="labels")
    numeric_scores = _score_values(scores, name="scores")
    if len(binary_labels) != len(numeric_scores):
        raise ValueError("labels and scores must have equal lengths")
    if not binary_labels:
        raise ValueError("at least one label and score are required")
    return binary_labels, numeric_scores


def roc_auc_score(
    labels: Sequence[Any],
    scores: Sequence[Any],
) -> float | None:
    """Compute binary AUROC with average ranks for tied scores."""
    binary_labels, numeric_scores = _validated_ranking_inputs(labels, scores)
    positive_count = sum(binary_labels)
    negative_count = len(binary_labels) - positive_count
    if positive_count == 0 or negative_count == 0:
        return None

    ranked = sorted(zip(numeric_scores, binary_labels), key=lambda item: item[0])
    positive_rank_sum = 0.0
    start = 0
    while start < len(ranked):
        end = start + 1
        while end < len(ranked) and ranked[end][0] == ranked[start][0]:
            end += 1
        average_rank = ((start + 1) + end) / 2.0
        positive_rank_sum += average_rank * sum(label for _, label in ranked[start:end])
        start = end

    return (positive_rank_sum - positive_count * (positive_count + 1) / 2.0) / (
        positive_count * negative_count
    )


def average_precision_score(
    labels: Sequence[Any],
    scores: Sequence[Any],
) -> float | None:
    """Compute binary average precision, grouping equal-score examples."""
    binary_labels, numeric_scores = _validated_ranking_inputs(labels, scores)
    positive_count = sum(binary_labels)
    if positive_count == 0:
        return None

    ranked = sorted(
        zip(numeric_scores, binary_labels),
        key=lambda item: item[0],
        reverse=True,
    )
    true_positives = 0
    false_positives = 0
    previous_recall = 0.0
    average_precision = 0.0
    start = 0
    while start < len(ranked):
        end = start + 1
        while end < len(ranked) and ranked[end][0] == ranked[start][0]:
            end += 1
        group_positives = sum(label for _, label in ranked[start:end])
        true_positives += group_positives
        false_positives += (end - start) - group_positives
        recall = true_positives / positive_count
        precision = true_positives / (true_positives + false_positives)
        average_precision += (recall - previous_recall) * precision
        previous_recall = recall
        start = end
    return average_precision


def _classification_metrics(
    labels: Sequence[Any],
    predictions: Sequence[Any],
) -> dict[str, Any]:
    binary_labels = _binary_values(labels, name="labels")
    binary_predictions = _binary_values(predictions, name="predictions")
    if len(binary_labels) != len(binary_predictions):
        raise ValueError("labels and predictions must have equal lengths")
    if not binary_labels:
        raise ValueError("at least one label and prediction are required")

    true_positives = sum(
        label == 1 and prediction == 1
        for label, prediction in zip(binary_labels, binary_predictions)
    )
    true_negatives = sum(
        label == 0 and prediction == 0
        for label, prediction in zip(binary_labels, binary_predictions)
    )
    false_positives = sum(
        label == 0 and prediction == 1
        for label, prediction in zip(binary_labels, binary_predictions)
    )
    false_negatives = sum(
        label == 1 and prediction == 0
        for label, prediction in zip(binary_labels, binary_predictions)
    )
    positive_count = true_positives + false_negatives
    negative_count = true_negatives + false_positives
    predicted_positive_count = true_positives + false_positives

    precision = (
        true_positives / predicted_positive_count if predicted_positive_count else 0.0
    )
    recall = true_positives / positive_count if positive_count else 0.0
    specificity = true_negatives / negative_count if negative_count else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
    balanced_accuracy = (
        (recall + specificity) / 2.0 if positive_count and negative_count else None
    )
    return {
        "num_examples": len(binary_labels),
        "positive_count": positive_count,
        "negative_count": negative_count,
        "positive_rate": positive_count / len(binary_labels),
        "predicted_positive_count": predicted_positive_count,
        "predicted_positive_rate": predicted_positive_count / len(binary_labels),
        "accuracy": (true_positives + true_negatives) / len(binary_labels),
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1": f1,
        "balanced_accuracy": balanced_accuracy,
        "confusion_matrix": {
            "tn": true_negatives,
            "fp": false_positives,
            "fn": false_negatives,
            "tp": true_positives,
        },
    }


def _metric_bundle(
    labels: Sequence[Any],
    scores: Sequence[Any],
    predictions: Sequence[Any],
) -> dict[str, Any]:
    metrics = _classification_metrics(labels, predictions)
    metrics["roc_auc"] = roc_auc_score(labels, scores)
    average_precision = average_precision_score(labels, scores)
    metrics["average_precision"] = average_precision
    metrics["aupr"] = average_precision
    return metrics


def _read_predictions(path: Path) -> dict[str, dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"prediction file does not exist: {path}")
    predictions: dict[str, dict[str, Any]] = {}
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                prediction = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"invalid JSON on line {line_number} of {path}: {error}"
                ) from error
            if not isinstance(prediction, dict):
                raise TypeError(f"line {line_number} of {path} is not a JSON object")
            if "sample" not in prediction:
                raise ValueError(f"line {line_number} of {path} has no 'sample' field")
            sample = Path(str(prediction["sample"])).name
            if sample in predictions:
                raise AlignmentError(f"duplicate prediction for {sample}")
            predictions[sample] = prediction
    if not predictions:
        raise ValueError(f"prediction file is empty: {path}")
    return predictions


def _load_graph(path: Path) -> dict[str, Any]:
    graph = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(graph, dict):
        raise TypeError(f"{path} does not contain a hypergraph dictionary")
    return graph


def _alignment_message(
    missing_predictions: list[str],
    predictions_without_graph: list[str],
) -> str:
    problems: list[str] = []
    if missing_predictions:
        problems.append("graphs without predictions: " + ", ".join(missing_predictions))
    if predictions_without_graph:
        problems.append(
            "predictions without graphs: " + ", ".join(predictions_without_graph)
        )
    return "; ".join(problems)


def _response_label(graph: dict[str, Any], response_idx: int) -> int:
    if "response_label" in graph:
        return _binary_values(
            [graph["response_label"]],
            name="response_label",
        )[0]
    token_labels = torch.as_tensor(graph["y_token"]).flatten()
    return int(bool(token_labels[response_idx:].bool().any().item()))


def _collect_record(
    graph_path: Path,
    prediction: dict[str, Any],
) -> dict[str, Any]:
    graph = _load_graph(graph_path)
    response_idx = int(graph["response_idx"])
    prediction_response_idx = int(prediction["response_idx"])
    if response_idx != prediction_response_idx:
        raise AlignmentError(
            f"{graph_path.name}: graph response_idx={response_idx}, "
            f"prediction response_idx={prediction_response_idx}"
        )

    token_labels = torch.as_tensor(graph["y_token"]).flatten().tolist()
    node_scores = _score_values(
        prediction["node_scores"],
        name=f"{graph_path.name}.node_scores",
    )
    if len(token_labels) != len(node_scores):
        raise AlignmentError(
            f"{graph_path.name}: {len(token_labels)} token labels but "
            f"{len(node_scores)} node scores"
        )
    if not 0 <= response_idx < len(token_labels):
        raise AlignmentError(
            f"{graph_path.name}: response_idx={response_idx} is outside "
            f"{len(token_labels)} tokens"
        )

    response_token_labels = _binary_values(
        token_labels[response_idx:],
        name=f"{graph_path.name}.y_token",
    )
    response_token_scores = node_scores[response_idx:]
    node_threshold = float(prediction["node_threshold"])
    response_threshold = float(prediction["response_threshold"])
    _score_values(
        [node_threshold, response_threshold],
        name=f"{graph_path.name}.thresholds",
    )
    return {
        "sample": graph_path.name,
        "task_type": str(graph.get("task_type", "unknown")),
        "response_label": _response_label(graph, response_idx),
        "response_score": _score_values(
            [prediction["response_score"]],
            name=f"{graph_path.name}.response_score",
        )[0],
        "response_prediction": _binary_values(
            [prediction["is_anomalous_response"]],
            name=f"{graph_path.name}.is_anomalous_response",
        )[0],
        "token_labels": response_token_labels,
        "token_scores": response_token_scores,
        "token_predictions": [
            int(score > node_threshold) for score in response_token_scores
        ],
        "node_threshold": node_threshold,
        "response_threshold": response_threshold,
    }


def _evaluate_records(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    response_labels = [record["response_label"] for record in records]
    response_scores = [record["response_score"] for record in records]
    response_predictions = [record["response_prediction"] for record in records]
    token_labels = [label for record in records for label in record["token_labels"]]
    token_scores = [score for record in records for score in record["token_scores"]]
    token_predictions = [
        prediction for record in records for prediction in record["token_predictions"]
    ]
    return {
        "num_samples": len(records),
        "response": _metric_bundle(
            response_labels,
            response_scores,
            response_predictions,
        ),
        "token": _metric_bundle(
            token_labels,
            token_scores,
            token_predictions,
        ),
    }


def evaluate_predictions(
    graph_dir: Path,
    predictions_path: Path,
    *,
    allow_partial: bool = False,
) -> dict[str, Any]:
    """Evaluate predictions, requiring exact graph alignment by default."""
    graph_dir = Path(graph_dir)
    predictions_path = Path(predictions_path)
    graph_paths = {path.name: path for path in sorted(graph_dir.glob("*.pt"))}
    if not graph_paths:
        raise FileNotFoundError(f"no .pt graph files found in {graph_dir}")
    predictions = _read_predictions(predictions_path)

    missing_predictions = sorted(graph_paths.keys() - predictions.keys())
    predictions_without_graph = sorted(predictions.keys() - graph_paths.keys())
    if (missing_predictions or predictions_without_graph) and not allow_partial:
        raise AlignmentError(
            _alignment_message(missing_predictions, predictions_without_graph)
        )
    aligned_names = sorted(graph_paths.keys() & predictions.keys())
    if not aligned_names:
        raise AlignmentError("no prediction records match graph filenames")

    records = [
        _collect_record(graph_paths[name], predictions[name]) for name in aligned_names
    ]
    result = _evaluate_records(records)
    task_names = sorted({record["task_type"] for record in records})
    result["by_task"] = {
        task_name: _evaluate_records(
            [record for record in records if record["task_type"] == task_name]
        )
        for task_name in task_names
    }
    result["thresholds"] = {
        "node": sorted({record["node_threshold"] for record in records}),
        "response": sorted({record["response_threshold"] for record in records}),
    }
    result["alignment"] = {
        "graph_files": len(graph_paths),
        "prediction_records": len(predictions),
        "evaluated": len(records),
        "missing_predictions": missing_predictions,
        "predictions_without_graph": predictions_without_graph,
    }
    return result


def _format_metric(value: float | None) -> str:
    return "undefined" if value is None else f"{value:.6f}"


def _print_summary(name: str, metrics: dict[str, Any]) -> None:
    print(
        f"{name}: "
        f"AUROC={_format_metric(metrics['roc_auc'])} "
        f"AUPR={_format_metric(metrics['aupr'])} "
        f"F1={_format_metric(metrics['f1'])} "
        f"precision={_format_metric(metrics['precision'])} "
        f"recall={_format_metric(metrics['recall'])}"
    )


def render_evaluation_report(result: dict[str, Any]) -> str:
    """Render a compact, human-readable held-out evaluation report."""

    columns = (
        "scope",
        "level",
        "examples",
        "positives",
        "AUROC",
        "AUPR",
        "F1",
        "precision",
        "recall",
        "accuracy",
    )
    rows = ["\t".join(columns)]

    def append_metrics(
        scope: str,
        level: str,
        metrics: dict[str, Any],
    ) -> None:
        rows.append(
            "\t".join(
                (
                    scope,
                    level,
                    str(metrics["num_examples"]),
                    str(metrics["positive_count"]),
                    _format_metric(metrics["roc_auc"]),
                    _format_metric(metrics["aupr"]),
                    _format_metric(metrics["f1"]),
                    _format_metric(metrics["precision"]),
                    _format_metric(metrics["recall"]),
                    _format_metric(metrics["accuracy"]),
                )
            )
        )

    append_metrics("overall", "response", result["response"])
    append_metrics("overall", "token", result["token"])
    for task_name, task_result in result["by_task"].items():
        append_metrics(task_name, "response", task_result["response"])
        append_metrics(task_name, "token", task_result["token"])

    alignment = result["alignment"]
    node_thresholds = ", ".join(
        _format_metric(value) for value in result["thresholds"]["node"]
    )
    response_thresholds = ", ".join(
        _format_metric(value) for value in result["thresholds"]["response"]
    )
    return "\n".join(
        (
            "Unsupervised Hypergraph Hallucination Detection",
            "Held-out RAGTruth test evaluation",
            "Labels are used only for this post-hoc report, never for training, "
            "checkpoint selection, calibration, or prediction.",
            "",
            *rows,
            "",
            f"node_thresholds\t{node_thresholds}",
            f"response_thresholds\t{response_thresholds}",
            f"graph_files\t{alignment['graph_files']}",
            f"prediction_records\t{alignment['prediction_records']}",
            f"evaluated_samples\t{alignment['evaluated']}",
            "",
        )
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Post-hoc evaluation of unsupervised anomaly scores against "
            "held-out RAGTruth response and token labels."
        )
    )
    parser.add_argument("--graph-dir", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        help="Defaults to evaluation_metrics.json beside the prediction file.",
    )
    parser.add_argument(
        "--report-output",
        type=Path,
        help="Defaults to evaluation_report.txt beside the metrics JSON.",
    )
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="Evaluate only matched graph/prediction pairs.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    output_path = args.output or args.predictions.parent / "evaluation_metrics.json"
    report_path = args.report_output or output_path.with_name("evaluation_report.txt")
    result = evaluate_predictions(
        args.graph_dir,
        args.predictions,
        allow_partial=args.allow_partial,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(render_evaluation_report(result), encoding="utf-8")

    print(f"Evaluated {result['num_samples']} samples.")
    _print_summary("Response", result["response"])
    _print_summary("Token", result["token"])
    for task_name, task_result in result["by_task"].items():
        _print_summary(f"{task_name} response", task_result["response"])
    print(f"Saved metrics to {output_path}")
    print(f"Saved report to {report_path}")


if __name__ == "__main__":
    main()
