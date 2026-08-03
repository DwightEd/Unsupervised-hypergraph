"""Strict post-hoc response/token evaluation; never imported by training."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    adjusted_rand_score,
    average_precision_score,
    normalized_mutual_info_score,
    precision_recall_fscore_support,
    roc_auc_score,
)


def _binary_metrics(labels: list[int], scores: list[float]) -> dict[str, Any]:
    y_true = np.asarray(labels, dtype=np.int64)
    y_score = np.asarray(scores, dtype=np.float64)
    if y_true.shape != y_score.shape or y_true.ndim != 1 or y_true.size == 0:
        raise ValueError("labels and scores must be aligned non-empty vectors")
    if not set(np.unique(y_true)).issubset({0, 1}):
        raise ValueError("evaluation labels must be binary")
    predictions = (y_score >= 0.5).astype(np.int64)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        predictions,
        average="binary",
        zero_division=0,
    )
    both_classes = np.unique(y_true).size == 2
    auroc = float(roc_auc_score(y_true, y_score)) if both_classes else None
    average_precision = (
        float(average_precision_score(y_true, y_score)) if both_classes else None
    )
    flipped_average_precision = (
        float(average_precision_score(y_true, 1.0 - y_score)) if both_classes else None
    )
    random_baseline = float(y_true.mean())
    return {
        "samples": int(y_true.size),
        "positive_count": int(y_true.sum()),
        "positive_fraction": float(y_true.mean()),
        "auroc": auroc,
        "orientation_free_auroc": (
            max(auroc, 1.0 - auroc) if auroc is not None else None
        ),
        "average_precision": average_precision,
        "orientation_free_average_precision": (
            max(average_precision, flipped_average_precision)
            if average_precision is not None and flipped_average_precision is not None
            else None
        ),
        "average_precision_random_baseline": random_baseline,
        "average_precision_lift": (
            average_precision - random_baseline
            if average_precision is not None
            else None
        ),
        "precision_at_0_5": float(precision),
        "recall_at_0_5": float(recall),
        "f1_at_0_5": float(f1),
        "ari": float(adjusted_rand_score(y_true, predictions)),
        "nmi": float(normalized_mutual_info_score(y_true, predictions)),
    }


def evaluate_predictions(
    predictions: list[dict[str, Any]],
    labels: list[dict[str, Any]],
) -> dict[str, Any]:
    prediction_by_id = {str(row["response_id"]): row for row in predictions}
    label_by_id = {str(row["response_id"]): row for row in labels}
    if len(prediction_by_id) != len(predictions) or len(label_by_id) != len(labels):
        raise ValueError("response ids must be unique")
    if set(prediction_by_id) != set(label_by_id):
        raise ValueError("prediction and evaluation response ids do not match")

    response_labels = []
    response_scores = []
    token_labels = []
    token_scores = []
    for response_id in sorted(prediction_by_id):
        prediction = prediction_by_id[response_id]
        label = label_by_id[response_id]
        response_labels.append(int(label["response_label"]))
        response_scores.append(float(prediction["response_score"]))
        expected_tokens = [int(value) for value in label["response_token_labels"]]
        observed_scores = [float(value) for value in prediction["token_scores"]]
        if len(expected_tokens) != len(observed_scores):
            raise ValueError(f"token scores do not align for response {response_id}")
        token_labels.extend(expected_tokens)
        token_scores.extend(observed_scores)
    return {
        "artifact_type": "hypergraph_ssl_posthoc_evaluation_v1",
        "response": _binary_metrics(response_labels, response_scores),
        "token": _binary_metrics(token_labels, token_scores),
    }


__all__ = ["evaluate_predictions"]
