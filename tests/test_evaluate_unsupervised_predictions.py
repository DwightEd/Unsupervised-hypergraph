import json

import pytest
import torch

from evaluate_unsupervised_predictions import (
    AlignmentError,
    average_precision_score,
    evaluate_predictions,
    roc_auc_score,
)


def _write_prediction(path, prediction):
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(prediction) + "\n")


def test_ranking_metrics_handle_tied_scores():
    labels = [1, 0]
    scores = [0.5, 0.5]

    assert roc_auc_score(labels, scores) == pytest.approx(0.5)
    assert average_precision_score(labels, scores) == pytest.approx(0.5)


def test_evaluation_reports_response_token_and_per_task_metrics(tmp_path):
    graph_dir = tmp_path / "graphs"
    graph_dir.mkdir()
    torch.save(
        {
            "response_idx": 1,
            "y_token": torch.tensor([0.0, 0.0, 1.0]),
            "response_label": 1.0,
            "task_type": "QA",
        },
        graph_dir / "hypergraph_positive.pt",
    )
    torch.save(
        {
            "response_idx": 1,
            "y_token": torch.tensor([0.0, 0.0, 0.0]),
            "response_label": 0.0,
            "task_type": "Summary",
        },
        graph_dir / "hypergraph_negative.pt",
    )
    predictions_path = tmp_path / "predictions.jsonl"
    _write_prediction(
        predictions_path,
        {
            "sample": "hypergraph_positive.pt",
            "response_idx": 1,
            "node_threshold": 0.5,
            "response_threshold": 0.6,
            "node_scores": [0.0, 0.1, 0.9],
            "response_score": 0.9,
            "is_anomalous_response": True,
        },
    )
    _write_prediction(
        predictions_path,
        {
            "sample": "hypergraph_negative.pt",
            "response_idx": 1,
            "node_threshold": 0.5,
            "response_threshold": 0.6,
            "node_scores": [0.0, 0.2, 0.3],
            "response_score": 0.2,
            "is_anomalous_response": False,
        },
    )

    result = evaluate_predictions(graph_dir, predictions_path)

    assert result["num_samples"] == 2
    assert result["response"]["roc_auc"] == pytest.approx(1.0)
    assert result["response"]["average_precision"] == pytest.approx(1.0)
    assert result["response"]["f1"] == pytest.approx(1.0)
    assert result["response"]["confusion_matrix"] == {
        "tn": 1,
        "fp": 0,
        "fn": 0,
        "tp": 1,
    }
    assert result["token"]["num_examples"] == 4
    assert result["token"]["roc_auc"] == pytest.approx(1.0)
    assert result["token"]["f1"] == pytest.approx(1.0)
    assert set(result["by_task"]) == {"QA", "Summary"}
    assert result["alignment"]["evaluated"] == 2


def test_evaluation_rejects_missing_predictions_by_default(tmp_path):
    graph_dir = tmp_path / "graphs"
    graph_dir.mkdir()
    for name in ("first.pt", "second.pt"):
        torch.save(
            {
                "response_idx": 1,
                "y_token": torch.tensor([0.0, 0.0]),
                "task_type": "QA",
            },
            graph_dir / name,
        )
    predictions_path = tmp_path / "predictions.jsonl"
    _write_prediction(
        predictions_path,
        {
            "sample": "first.pt",
            "response_idx": 1,
            "node_threshold": 0.5,
            "response_threshold": 0.5,
            "node_scores": [0.0, 0.1],
            "response_score": 0.1,
            "is_anomalous_response": False,
        },
    )

    with pytest.raises(AlignmentError, match="second.pt"):
        evaluate_predictions(graph_dir, predictions_path)

    partial_result = evaluate_predictions(
        graph_dir,
        predictions_path,
        allow_partial=True,
    )
    assert partial_result["num_samples"] == 1
    assert partial_result["alignment"]["missing_predictions"] == ["second.pt"]


def test_response_label_can_be_derived_from_response_tokens(tmp_path):
    graph_dir = tmp_path / "graphs"
    graph_dir.mkdir()
    torch.save(
        {
            "response_idx": 1,
            "y_token": torch.tensor([0.0, 1.0]),
            "task_type": "Data2txt",
        },
        graph_dir / "sample.pt",
    )
    predictions_path = tmp_path / "predictions.jsonl"
    _write_prediction(
        predictions_path,
        {
            "sample": "sample.pt",
            "response_idx": 1,
            "node_threshold": 0.5,
            "response_threshold": 0.5,
            "node_scores": [0.0, 0.9],
            "response_score": 0.9,
            "is_anomalous_response": True,
        },
    )

    result = evaluate_predictions(graph_dir, predictions_path)

    assert result["response"]["positive_count"] == 1
    assert result["token"]["positive_count"] == 1
