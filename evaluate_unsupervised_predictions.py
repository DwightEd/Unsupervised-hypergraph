"""Evaluate saved anomaly predictions against held-out RAGTruth labels."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch

from hypergraph_anomaly_scoring import aggregate_response_score
from train_unsupervised_hypergraph import PIPELINE_SOURCE_FILES


class AlignmentError(ValueError):
    """Raised when graph files and prediction records cannot be aligned."""


class ArtifactValidationError(RuntimeError):
    """Raised when extraction provenance has not passed fail-closed validation."""


MANIFEST_NAME = "manifest.json"
VALIDATION_REPORT_NAME = "validation_report.json"
SCORE_REPLAY_RTOL = 1e-4
SCORE_REPLAY_ATOL = 1e-5
REQUIRED_TRAINING_SOURCES = set(PIPELINE_SOURCE_FILES)


def _read_json_object(path: Path, *, description: str) -> dict[str, Any]:
    if not path.is_file():
        raise ArtifactValidationError(f"missing {description}: {path}")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ArtifactValidationError(
            f"cannot read {description} {path}: {error}"
        ) from error
    if not isinstance(value, dict):
        raise ArtifactValidationError(f"{description} is not a JSON object: {path}")
    return value


def _fingerprint(payload: dict[str, Any]) -> str:
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _required_count(
    value: Any,
    *,
    name: str,
) -> int:
    if isinstance(value, bool):
        raise ArtifactValidationError(f"{name} must be a non-negative integer")
    try:
        count = int(value)
    except (TypeError, ValueError) as error:
        raise ArtifactValidationError(
            f"{name} must be a non-negative integer"
        ) from error
    if count < 0 or count != value:
        raise ArtifactValidationError(f"{name} must be a non-negative integer")
    return count


def _verify_training_source_provenance(
    config: dict[str, Any],
    *,
    project_dir: Path,
) -> None:
    source_hashes = config.get("training_source_sha256")
    if not isinstance(source_hashes, dict) or set(source_hashes) != (
        REQUIRED_TRAINING_SOURCES
    ):
        raise ArtifactValidationError(
            "training config has an incomplete source-hash inventory"
        )
    for name, expected_hash in source_hashes.items():
        path = project_dir / name
        if not path.is_file() or _sha256_file(path) != expected_hash:
            raise ArtifactValidationError(
                f"training source differs from config provenance: {name}"
            )
    try:
        from train_unsupervised_hypergraph import _git_revision
    except ImportError as error:
        raise ArtifactValidationError(
            "cannot import training provenance verifier"
        ) from error
    if config.get("git_commit") != _git_revision(project_dir):
        raise ArtifactValidationError(
            "current Git commit differs from training provenance"
        )


def _score_tensor(
    values: Any,
    *,
    name: str,
) -> torch.Tensor:
    scores = torch.as_tensor(values, dtype=torch.float64).flatten()
    if not torch.isfinite(scores).all():
        raise ArtifactValidationError(f"{name} contains non-finite scores")
    return scores


def _assert_replayed_scores_close(
    stored: Any,
    replayed: Any,
    *,
    name: str,
) -> float:
    stored_tensor = _score_tensor(stored, name=f"{name}.stored")
    replayed_tensor = _score_tensor(replayed, name=f"{name}.replayed")
    if stored_tensor.shape != replayed_tensor.shape:
        raise ArtifactValidationError(
            f"{name} shape differs from checkpoint replay"
        )
    if not torch.allclose(
        stored_tensor,
        replayed_tensor,
        rtol=SCORE_REPLAY_RTOL,
        atol=SCORE_REPLAY_ATOL,
    ):
        maximum_error = float(
            (stored_tensor - replayed_tensor).abs().max().item()
        )
        raise ArtifactValidationError(
            f"{name} differs from checkpoint replay "
            f"(max_abs_error={maximum_error:.8g})"
        )
    if stored_tensor.numel() == 0:
        return 0.0
    return float((stored_tensor - replayed_tensor).abs().max().item())


def _verify_checkpoint_replay(
    *,
    checkpoint_path: Path,
    config: dict[str, Any],
    graph_paths: dict[str, Path],
    predictions: dict[str, dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Load the saved detector and reproduce every serialized anomaly score."""

    try:
        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True,
        )
    except BaseException as error:
        raise ArtifactValidationError(
            f"cannot load checkpoint for score replay: {error}"
        ) from error
    if not isinstance(checkpoint, dict):
        raise ArtifactValidationError("model.pt is not a checkpoint dictionary")

    required_checkpoint_fields = {
        "model_state",
        "reference_center",
        "reference_scale",
        "normalization",
        "config",
    }
    missing = sorted(required_checkpoint_fields - checkpoint.keys())
    if missing:
        raise ArtifactValidationError(
            "checkpoint is missing fields: " + ", ".join(missing)
        )
    expected_checkpoint_config = dict(config)
    expected_checkpoint_config.pop("checkpoint_sha256", None)
    if checkpoint["config"] != expected_checkpoint_config:
        raise ArtifactValidationError(
            "checkpoint-embedded config differs from config.json"
        )

    try:
        from train_unsupervised_hypergraph import (
            NormalizationStats,
            build_original_hypercharm,
            freeze_prediction_head,
            load_graph,
        )
        from unsupervised_hypergraph import (
            HyperCHARMEmbeddingAdapter,
            ReferenceDistribution,
            score_hypergraph,
        )
    except ImportError as error:
        raise ArtifactValidationError(
            "cannot import original HyperCHARM replay path"
        ) from error

    normalization_payload = checkpoint["normalization"]
    if not isinstance(normalization_payload, dict):
        raise ArtifactValidationError(
            "checkpoint normalization is not a dictionary"
        )
    try:
        normalization = NormalizationStats(
            node_mean=torch.as_tensor(
                normalization_payload["node_mean"],
                dtype=torch.float32,
            ),
            node_scale=torch.as_tensor(
                normalization_payload["node_scale"],
                dtype=torch.float32,
            ),
            hyperedge_mean=torch.as_tensor(
                normalization_payload["hyperedge_mean"],
                dtype=torch.float32,
            ),
            hyperedge_scale=torch.as_tensor(
                normalization_payload["hyperedge_scale"],
                dtype=torch.float32,
            ),
        )
        reference = ReferenceDistribution(
            center=torch.as_tensor(
                checkpoint["reference_center"],
                dtype=torch.float32,
            ),
            scale=torch.as_tensor(
                checkpoint["reference_scale"],
                dtype=torch.float32,
            ),
        )
    except (KeyError, TypeError, ValueError) as error:
        raise ArtifactValidationError(
            "checkpoint normalization/reference is invalid"
        ) from error

    if normalization.as_dict() != config.get("normalization"):
        raise ArtifactValidationError(
            "checkpoint normalization differs from config.json"
        )
    if config.get("model_class") != "train_hypergraph.HyperCHARM":
        raise ArtifactValidationError(
            "training config does not declare the original HyperCHARM"
        )

    requested_device = str(config.get("device", ""))
    if requested_device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    elif requested_device == "cuda":
        if not torch.cuda.is_available():
            raise ArtifactValidationError(
                "checkpoint replay requires the configured CUDA device"
            )
        device = torch.device("cuda")
    elif requested_device == "cpu":
        device = torch.device("cpu")
    else:
        raise ArtifactValidationError(
            f"unsupported configured replay device: {requested_device!r}"
        )

    try:
        model = build_original_hypercharm(
            int(config["node_dim"]),
            int(config["hyperedge_attr_dim"]),
            hidden_dim=int(config["hidden_dim"]),
            num_layers=int(config["num_layers"]),
            dropout=float(config["dropout"]),
            residual_mp=bool(config["residual_mp"]),
        ).to(device)
        model.load_state_dict(checkpoint["model_state"], strict=True)
        freeze_prediction_head(model)
    except BaseException as error:
        raise ArtifactValidationError(
            f"cannot reconstruct original HyperCHARM checkpoint: {error}"
        ) from error

    adapter = HyperCHARMEmbeddingAdapter(model)
    max_node_error = 0.0
    max_hyperedge_error = 0.0
    max_response_error = 0.0
    replayed_predictions: dict[str, dict[str, Any]] = {}
    try:
        for name in sorted(graph_paths):
            graph = load_graph(graph_paths[name], normalization)
            replayed = score_hypergraph(
                adapter,
                graph,
                reference,
                response_mode=str(config["response_mode"]),
                top_k=int(config["top_k"]),
            )
            prediction = predictions[name]
            max_node_error = max(
                max_node_error,
                _assert_replayed_scores_close(
                    prediction["node_scores"],
                    replayed.node.detach().cpu(),
                    name=f"{name}.node_scores",
                ),
            )
            max_hyperedge_error = max(
                max_hyperedge_error,
                _assert_replayed_scores_close(
                    prediction["hyperedge_scores"],
                    replayed.hyperedge.detach().cpu(),
                    name=f"{name}.hyperedge_scores",
                ),
            )
            max_response_error = max(
                max_response_error,
                _assert_replayed_scores_close(
                    [prediction["response_score"]],
                    [replayed.response],
                    name=f"{name}.response_score",
                ),
            )
            replayed_predictions[name] = {
                "node_scores": replayed.node.detach().cpu().tolist(),
                "hyperedge_scores": replayed.hyperedge.detach().cpu().tolist(),
                "response_score": float(replayed.response),
            }
    finally:
        adapter.close()

    return (
        {
            "status": "pass",
            "device": str(device),
            "samples_replayed": len(graph_paths),
            "rtol": SCORE_REPLAY_RTOL,
            "atol": SCORE_REPLAY_ATOL,
            "max_node_abs_error": max_node_error,
            "max_hyperedge_abs_error": max_hyperedge_error,
            "max_response_abs_error": max_response_error,
            "metrics_score_source": "checkpoint_replay",
        },
        replayed_predictions,
    )


def _require_validated_artifacts(
    graph_dir: Path,
    graph_paths: dict[str, Path],
) -> dict[str, Any]:
    """Validate extraction provenance before any held-out labels are read."""

    manifest_path = graph_dir / MANIFEST_NAME
    report_path = graph_dir / VALIDATION_REPORT_NAME
    manifest = _read_json_object(
        manifest_path,
        description="extraction manifest",
    )
    report = _read_json_object(
        report_path,
        description="validation report",
    )

    if manifest.get("state") != "complete":
        raise ArtifactValidationError(
            f"{manifest_path} state must be 'complete', "
            f"got {manifest.get('state')!r}"
        )
    if not bool(manifest.get("complete_no_truncation")):
        raise ArtifactValidationError(
            f"{manifest_path} does not certify complete no-truncation extraction"
        )
    if Path(str(manifest.get("output_dir", ""))).resolve() != graph_dir:
        raise ArtifactValidationError(f"{manifest_path} output_dir mismatch")

    extraction_spec = manifest.get("extraction_spec")
    if not isinstance(extraction_spec, dict):
        raise ArtifactValidationError(f"{manifest_path} has no extraction_spec")
    fingerprint = manifest.get("extraction_fingerprint")
    if not isinstance(fingerprint, str) or not fingerprint:
        raise ArtifactValidationError(
            f"{manifest_path} has no extraction_fingerprint"
        )
    if _fingerprint(extraction_spec) != fingerprint:
        raise ArtifactValidationError(
            f"{manifest_path} extraction_fingerprint is invalid"
        )

    graph_count = len(graph_paths)
    if _required_count(
        manifest.get("graph_files"),
        name=f"{manifest_path}.graph_files",
    ) != graph_count:
        raise ArtifactValidationError(f"{manifest_path} graph count is stale")
    if _required_count(
        manifest.get("matched_samples"),
        name=f"{manifest_path}.matched_samples",
    ) != graph_count:
        raise ArtifactValidationError(
            f"{manifest_path} matched-sample count is incomplete"
        )
    if _required_count(
        manifest.get("failed", 0),
        name=f"{manifest_path}.failed",
    ) != 0:
        raise ArtifactValidationError(f"{manifest_path} records extraction failures")
    expected_files = manifest.get("expected_files")
    if not isinstance(expected_files, list) or set(expected_files) != set(
        graph_paths
    ):
        raise ArtifactValidationError(
            f"{manifest_path} expected-file inventory is stale"
        )
    graph_hashes = manifest.get("graph_files_sha256")
    if not isinstance(graph_hashes, dict) or set(graph_hashes) != set(
        graph_paths
    ):
        raise ArtifactValidationError(
            f"{manifest_path} graph-file hash inventory is invalid"
        )
    for name, path in graph_paths.items():
        if graph_hashes[name] != _sha256_file(path):
            raise ArtifactValidationError(
                f"{path} differs from its extraction-manifest hash"
            )

    if report.get("status") != "pass":
        raise ArtifactValidationError(
            f"{report_path} status must be 'pass', got {report.get('status')!r}"
        )
    if Path(str(report.get("graph_dir", ""))).resolve() != graph_dir:
        raise ArtifactValidationError(f"{report_path} graph_dir mismatch")
    if report.get("extraction_fingerprint") != fingerprint:
        raise ArtifactValidationError(
            "manifest/validation extraction fingerprints differ"
        )
    if _required_count(
        report.get("graph_files"),
        name=f"{report_path}.graph_files",
    ) != graph_count:
        raise ArtifactValidationError(f"{report_path} graph count is stale")
    if _required_count(
        report.get("matched_samples"),
        name=f"{report_path}.matched_samples",
    ) != graph_count:
        raise ArtifactValidationError(
            f"{report_path} matched-sample count is incomplete"
        )
    if _required_count(
        report.get("invalid"),
        name=f"{report_path}.invalid",
    ) != 0:
        raise ArtifactValidationError(f"{report_path} contains invalid artifacts")
    if _required_count(
        report.get("truncated"),
        name=f"{report_path}.truncated",
    ) != 0:
        raise ArtifactValidationError(f"{report_path} contains truncated artifacts")
    if report.get("manifest_sha256") != _sha256_file(manifest_path):
        raise ArtifactValidationError(
            f"{report_path} is stale for the current extraction manifest"
        )
    if report.get("graph_inventory_fingerprint") != _fingerprint(graph_hashes):
        raise ArtifactValidationError(
            f"{report_path} is stale for the current graph inventory"
        )

    spec_split = extraction_spec.get("split")
    if not isinstance(spec_split, str) or report.get("split") != spec_split:
        raise ArtifactValidationError("manifest/validation split metadata differ")
    if spec_split != "test":
        raise ArtifactValidationError(
            f"held-out evaluation requires split='test', got {spec_split!r}"
        )
    for field in (
        "input_policy",
        "construction_policy",
        "quality_policy",
        "label_policy",
    ):
        expected = extraction_spec.get(field)
        if not isinstance(expected, str) or report.get(field) != expected:
            raise ArtifactValidationError(
                f"manifest/validation {field} metadata differ"
            )

    return {
        "status": "pass",
        "allow_unvalidated_artifacts": False,
        "manifest": str(manifest_path),
        "validation_report": str(report_path),
        "split": spec_split,
        "extraction_fingerprint": fingerprint,
        "input_policy": extraction_spec["input_policy"],
        "construction_policy": extraction_spec["construction_policy"],
        "quality_policy": extraction_spec["quality_policy"],
        "label_policy": extraction_spec["label_policy"],
        "dataset_files_sha256": extraction_spec.get("dataset_files_sha256"),
        "manifest_sha256": report["manifest_sha256"],
        "graph_inventory_fingerprint": report[
            "graph_inventory_fingerprint"
        ],
    }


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


def _validated_graph_labels(
    graph: dict[str, Any],
    *,
    graph_name: str,
    response_idx: int,
) -> tuple[list[int], int]:
    if "y_token" not in graph:
        raise AlignmentError(f"{graph_name} has no y_token")
    token_labels = _binary_values(
        torch.as_tensor(graph["y_token"]).flatten().tolist(),
        name=f"{graph_name}.y_token",
    )
    if not 0 <= response_idx < len(token_labels):
        raise AlignmentError(
            f"{graph_name}: response_idx={response_idx} is outside "
            f"{len(token_labels)} tokens"
        )

    derived_response_label = int(any(token_labels[response_idx:]))
    if "response_label" not in graph:
        raise AlignmentError(
            f"{graph_name} has no response_label to verify against y_token"
        )
    stored_response_label = _binary_values(
        [graph["response_label"]],
        name=f"{graph_name}.response_label",
    )[0]
    if stored_response_label != derived_response_label:
        raise AlignmentError(
            f"{graph_name}: response_label={stored_response_label} disagrees "
            f"with y_token response slice={derived_response_label}"
        )
    return token_labels, derived_response_label


def _collect_record(
    graph_path: Path,
    prediction: dict[str, Any],
    *,
    expected_fingerprint: str | None,
    expected_split: str | None,
    require_run_provenance: bool,
) -> dict[str, Any]:
    graph = _load_graph(graph_path)
    response_idx = int(graph["response_idx"])
    prediction_response_idx = int(prediction["response_idx"])
    if response_idx != prediction_response_idx:
        raise AlignmentError(
            f"{graph_path.name}: graph response_idx={response_idx}, "
            f"prediction response_idx={prediction_response_idx}"
        )

    graph_fingerprint = graph.get("extraction_fingerprint")
    if not isinstance(graph_fingerprint, str) or not graph_fingerprint:
        raise AlignmentError(
            f"{graph_path.name} has no extraction_fingerprint"
        )
    prediction_fingerprint = prediction.get("extraction_fingerprint")
    if not isinstance(prediction_fingerprint, str) or not prediction_fingerprint:
        raise AlignmentError(
            f"{graph_path.name} prediction has no extraction_fingerprint"
        )
    if prediction_fingerprint != graph_fingerprint:
        raise AlignmentError(
            f"{graph_path.name}: graph/prediction extraction fingerprints differ"
        )
    if (
        expected_fingerprint is not None
        and graph_fingerprint != expected_fingerprint
    ):
        raise AlignmentError(
            f"{graph_path.name}: artifact extraction fingerprint differs "
            "from the validated manifest"
        )
    if expected_split is not None and graph.get("split") != expected_split:
        raise AlignmentError(
            f"{graph_path.name}: graph split={graph.get('split')!r}, "
            f"expected {expected_split!r}"
        )
    checkpoint_sha256 = prediction.get("checkpoint_sha256")
    run_id = prediction.get("run_id")
    if require_run_provenance and (
        not isinstance(checkpoint_sha256, str)
        or not checkpoint_sha256
        or not isinstance(run_id, str)
        or not run_id
    ):
        raise AlignmentError(
            f"{graph_path.name}: prediction lacks checkpoint_sha256/run_id"
        )

    token_labels, response_label = _validated_graph_labels(
        graph,
        graph_name=graph_path.name,
        response_idx=response_idx,
    )
    node_scores = _score_values(
        prediction["node_scores"],
        name=f"{graph_path.name}.node_scores",
    )
    if len(token_labels) != len(node_scores):
        raise AlignmentError(
            f"{graph_path.name}: {len(token_labels)} token labels but "
            f"{len(node_scores)} node scores"
        )

    response_token_labels = token_labels[response_idx:]
    response_token_scores = node_scores[response_idx:]
    node_threshold = float(prediction["node_threshold"])
    response_threshold = float(prediction["response_threshold"])
    _score_values(
        [node_threshold, response_threshold],
        name=f"{graph_path.name}.thresholds",
    )
    response_score = _score_values(
        [prediction["response_score"]],
        name=f"{graph_path.name}.response_score",
    )[0]
    response_prediction = _binary_values(
        [prediction["is_anomalous_response"]],
        name=f"{graph_path.name}.is_anomalous_response",
    )[0]
    derived_response_prediction = int(response_score > response_threshold)
    if response_prediction != derived_response_prediction:
        raise AlignmentError(
            f"{graph_path.name}: is_anomalous_response={response_prediction} "
            f"disagrees with response_score > response_threshold="
            f"{derived_response_prediction}"
        )

    return {
        "sample": graph_path.name,
        "task_type": str(graph.get("task_type", "unknown")),
        "response_idx": response_idx,
        "all_node_scores": node_scores,
        "response_label": response_label,
        "response_score": response_score,
        "response_prediction": response_prediction,
        "token_labels": response_token_labels,
        "token_scores": response_token_scores,
        "token_predictions": [
            int(score > node_threshold) for score in response_token_scores
        ],
        "node_threshold": node_threshold,
        "response_threshold": response_threshold,
        "extraction_fingerprint": graph_fingerprint,
        "checkpoint_sha256": checkpoint_sha256,
        "run_id": run_id,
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


def _metric_records_from_checkpoint_replay(
    records: Sequence[dict[str, Any]],
    replayed_predictions: dict[str, dict[str, Any]],
    *,
    node_threshold: float,
    response_threshold: float,
) -> list[dict[str, Any]]:
    """Replace serialized scores with checkpoint-replayed scores for metrics."""

    record_names = {str(record["sample"]) for record in records}
    if set(replayed_predictions) != record_names:
        raise ArtifactValidationError(
            "checkpoint replay inventory differs from evaluated records"
        )

    replay_records: list[dict[str, Any]] = []
    for record in records:
        name = str(record["sample"])
        replayed = replayed_predictions[name]
        all_node_scores = _score_values(
            replayed.get("node_scores"),
            name=f"{name}.checkpoint_replay.node_scores",
        )
        response_idx = int(record["response_idx"])
        if len(all_node_scores) != len(record["all_node_scores"]):
            raise ArtifactValidationError(
                f"{name}: checkpoint-replayed node count differs from labels"
            )
        response_score = _score_values(
            [replayed.get("response_score")],
            name=f"{name}.checkpoint_replay.response_score",
        )[0]
        updated = dict(record)
        updated["all_node_scores"] = all_node_scores
        updated["response_score"] = response_score
        updated["response_prediction"] = int(
            response_score > response_threshold
        )
        updated["token_scores"] = all_node_scores[response_idx:]
        updated["token_predictions"] = [
            int(score > node_threshold)
            for score in updated["token_scores"]
        ]
        replay_records.append(updated)
    return replay_records


def evaluate_predictions(
    graph_dir: Path,
    predictions_path: Path,
    *,
    allow_partial: bool = False,
    allow_unvalidated_artifacts: bool = False,
) -> dict[str, Any]:
    """Evaluate predictions with fail-closed provenance and consistency checks."""
    graph_dir = Path(graph_dir).resolve()
    predictions_path = Path(predictions_path)
    graph_paths = {path.name: path for path in sorted(graph_dir.glob("*.pt"))}
    if not graph_paths:
        raise FileNotFoundError(f"no .pt graph files found in {graph_dir}")

    if allow_unvalidated_artifacts:
        artifact_validation = {
            "status": "bypassed",
            "allow_unvalidated_artifacts": True,
            "manifest": None,
            "validation_report": None,
            "split": None,
            "extraction_fingerprint": None,
            "input_policy": None,
            "construction_policy": None,
            "quality_policy": None,
            "label_policy": None,
            "dataset_files_sha256": None,
            "manifest_sha256": None,
            "graph_inventory_fingerprint": None,
        }
        expected_fingerprint = None
        expected_split = None
    else:
        artifact_validation = _require_validated_artifacts(
            graph_dir,
            graph_paths,
        )
        expected_fingerprint = artifact_validation["extraction_fingerprint"]
        expected_split = artifact_validation["split"]
        if allow_partial:
            raise ArtifactValidationError(
                "partial evaluation is disabled for validated held-out results"
            )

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
        _collect_record(
            graph_paths[name],
            predictions[name],
            expected_fingerprint=expected_fingerprint,
            expected_split=expected_split,
            require_run_provenance=not allow_unvalidated_artifacts,
        )
        for name in aligned_names
    ]

    fingerprints = {record["extraction_fingerprint"] for record in records}
    if len(fingerprints) != 1:
        raise AlignmentError(
            "evaluated samples contain mixed extraction fingerprints"
        )
    extraction_fingerprint = next(iter(fingerprints))
    if (
        expected_fingerprint is not None
        and extraction_fingerprint != expected_fingerprint
    ):
        raise AlignmentError(
            "prediction extraction fingerprint differs from validated artifacts"
        )

    threshold_pairs = {
        (record["node_threshold"], record["response_threshold"])
        for record in records
    }
    if len(threshold_pairs) != 1:
        raise AlignmentError(
            "prediction records contain mixed node/response thresholds"
        )
    node_threshold, response_threshold = next(iter(threshold_pairs))

    run_ids = {record["run_id"] for record in records}
    checkpoint_hashes = {record["checkpoint_sha256"] for record in records}
    if len(run_ids) != 1 or len(checkpoint_hashes) != 1:
        raise AlignmentError(
            "prediction records contain mixed run/checkpoint provenance"
        )
    run_id = next(iter(run_ids))
    checkpoint_sha256 = next(iter(checkpoint_hashes))
    if not allow_unvalidated_artifacts:
        checkpoint_path = predictions_path.parent / "model.pt"
        config_path = predictions_path.parent / "config.json"
        if not checkpoint_path.is_file() or not config_path.is_file():
            raise ArtifactValidationError(
                "validated evaluation requires model.pt and config.json next "
                "to predictions.jsonl"
            )
        if _sha256_file(checkpoint_path) != checkpoint_sha256:
            raise ArtifactValidationError(
                "prediction checkpoint hash differs from model.pt"
            )
        config = _read_json_object(config_path, description="training config")
        run_payload = dict(config)
        run_payload.pop("run_id", None)
        run_payload.pop("checkpoint_sha256", None)
        if (
            config.get("run_id") != run_id
            or config.get("checkpoint_sha256") != checkpoint_sha256
            or config.get("test_extraction_fingerprint")
            != extraction_fingerprint
            or _fingerprint(run_payload) != run_id
        ):
            raise ArtifactValidationError(
                "training config does not match prediction/graph provenance"
            )
        if (
            float(config.get("node_threshold", math.nan)) != node_threshold
            or float(config.get("response_threshold", math.nan))
            != response_threshold
        ):
            raise ArtifactValidationError(
                "prediction thresholds differ from config.json"
            )
        if (
            config.get("test_graph_inventory_fingerprint")
            != artifact_validation["graph_inventory_fingerprint"]
        ):
            raise ArtifactValidationError(
                "training config test inventory differs from validated graphs"
            )
        _verify_training_source_provenance(
            config,
            project_dir=Path(__file__).resolve().parent,
        )
        response_mode = str(config.get("response_mode", ""))
        top_k = int(config.get("top_k", 0))
        git_commit = str(config.get("git_commit", ""))
        if len(git_commit) != 40:
            raise ArtifactValidationError(
                "training config has no full Git commit provenance"
            )
        for record in records:
            recomputed_score = aggregate_response_score(
                record["all_node_scores"],
                record["response_idx"],
                mode=response_mode,
                top_k=top_k,
            )
            if not math.isclose(
                recomputed_score,
                record["response_score"],
                rel_tol=1e-12,
                abs_tol=1e-12,
            ):
                raise AlignmentError(
                    f"{record['sample']}: response_score differs from the "
                    "configured node-score aggregation"
                )
            if int(recomputed_score > response_threshold) != record[
                "response_prediction"
            ]:
                raise AlignmentError(
                    f"{record['sample']}: recomputed response decision differs"
                )
        checkpoint_replay, replayed_predictions = _verify_checkpoint_replay(
            checkpoint_path=checkpoint_path,
            config=config,
            graph_paths=graph_paths,
            predictions=predictions,
        )
        metric_records = _metric_records_from_checkpoint_replay(
            records,
            replayed_predictions,
            node_threshold=node_threshold,
            response_threshold=response_threshold,
        )
    else:
        response_mode = None
        top_k = None
        git_commit = None
        metric_records = records
        checkpoint_replay = {
            "status": "bypassed",
            "reason": "allow_unvalidated_artifacts",
            "metrics_score_source": "serialized_predictions",
        }

    result = _evaluate_records(metric_records)
    task_names = sorted({record["task_type"] for record in metric_records})
    result["by_task"] = {
        task_name: _evaluate_records(
            [
                record
                for record in metric_records
                if record["task_type"] == task_name
            ]
        )
        for task_name in task_names
    }
    result["thresholds"] = {
        "node": [node_threshold],
        "response": [response_threshold],
    }
    artifact_validation["extraction_fingerprint"] = extraction_fingerprint
    result["extraction_fingerprint"] = extraction_fingerprint
    result["run_id"] = run_id
    result["checkpoint_sha256"] = checkpoint_sha256
    result["predictions_sha256"] = _sha256_file(predictions_path)
    result["response_aggregation"] = {
        "mode": response_mode,
        "top_k": top_k,
    }
    result["git_commit"] = git_commit
    result["checkpoint_replay"] = checkpoint_replay
    result["metrics_score_source"] = checkpoint_replay[
        "metrics_score_source"
    ]
    result["artifact_validation"] = artifact_validation
    result["completion"] = "complete"
    result["claim_status"] = (
        "validated_held_out_result"
        if artifact_validation["status"] == "pass"
        else "unvalidated_not_claimable"
    )
    result["aggregation"] = {
        "response": "one_example_per_response",
        "token": "micro_over_all_response_tokens",
        "by_task": "same_metrics_within_each_ragtruth_task",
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
    artifact_validation = result["artifact_validation"]
    if artifact_validation["status"] == "pass":
        scope_line = "Held-out RAGTruth test evaluation"
    else:
        scope_line = "UNVALIDATED/SYNTHETIC EVALUATION - NOT CLAIMABLE"
    return "\n".join(
        (
            "Unsupervised Hypergraph Hallucination Detection",
            scope_line,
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
            f"artifact_validation\t{artifact_validation['status']}",
            f"checkpoint_replay\t{result['checkpoint_replay']['status']}",
            f"metrics_score_source\t{result['metrics_score_source']}",
            f"claim_status\t{result['claim_status']}",
            f"extraction_fingerprint\t{result['extraction_fingerprint']}",
            f"run_id\t{result['run_id']}",
            f"git_commit\t{result['git_commit']}",
            f"checkpoint_sha256\t{result['checkpoint_sha256']}",
            f"predictions_sha256\t{result['predictions_sha256']}",
            "",
        )
    )


def _atomic_write_text(path: Path, value: str) -> None:
    """Durably replace one output file without exposing partial contents."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            handle.write(value)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
        temporary_path = None
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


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
        "--allow-unvalidated-artifacts",
        action="store_true",
        help=(
            "Bypass manifest.json and validation_report.json only for synthetic "
            "unit/smoke tests. Fingerprint and record consistency checks remain "
            "mandatory."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    output_path = args.output or args.predictions.parent / "evaluation_metrics.json"
    report_path = args.report_output or output_path.with_name("evaluation_report.txt")
    result = evaluate_predictions(
        args.graph_dir,
        args.predictions,
        allow_partial=False,
        allow_unvalidated_artifacts=args.allow_unvalidated_artifacts,
    )
    _atomic_write_text(
        output_path,
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
    )
    _atomic_write_text(report_path, render_evaluation_report(result))

    print(f"Evaluated {result['num_samples']} samples.")
    _print_summary("Response", result["response"])
    _print_summary("Token", result["token"])
    for task_name, task_result in result["by_task"].items():
        _print_summary(f"{task_name} response", task_result["response"])
    print(f"Saved metrics to {output_path}")
    print(f"Saved report to {report_path}")


if __name__ == "__main__":
    main()
