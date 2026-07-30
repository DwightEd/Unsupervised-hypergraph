import hashlib
import json
import sys

import pytest
import torch

import evaluate_unsupervised_predictions as evaluator
from evaluate_unsupervised_predictions import (
    AlignmentError,
    ArtifactValidationError,
    average_precision_score,
    evaluate_predictions,
    main,
    render_evaluation_report,
    roc_auc_score,
)


FIXTURE_EXTRACTION_SPEC = {
    "split": "test",
    "input_policy": "full_context_no_truncation",
    "construction_policy": "original_layer_head_response_hyperedges",
    "quality_policy": "official_good_only",
    "label_policy": "all_ragtruth_spans_including_implicit_true",
    "fixture": "synthetic",
}
FIXTURE_FINGERPRINT = hashlib.sha256(
    json.dumps(
        FIXTURE_EXTRACTION_SPEC,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
).hexdigest()
FIXTURE_CHECKPOINT_BYTES = b"synthetic checkpoint"
FIXTURE_CHECKPOINT_SHA256 = hashlib.sha256(FIXTURE_CHECKPOINT_BYTES).hexdigest()
FIXTURE_CONFIG_BASE = {
    "test_extraction_fingerprint": FIXTURE_FINGERPRINT,
    "response_mode": "topk_mean",
    "top_k": 3,
    "git_commit": "a" * 40,
}
FIXTURE_RUN_ID = evaluator._fingerprint(FIXTURE_CONFIG_BASE)


def _write_prediction(path, prediction):
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(prediction) + "\n")


def _write_graph(
    path,
    labels,
    *,
    response_idx=1,
    response_label=None,
    task_type="QA",
    fingerprint=FIXTURE_FINGERPRINT,
):
    labels = list(labels)
    if response_label is None:
        response_label = float(any(labels[response_idx:]))
    torch.save(
        {
            "response_idx": response_idx,
            "y_token": torch.tensor(labels, dtype=torch.float32),
            "response_label": response_label,
            "task_type": task_type,
            "split": "test",
            "extraction_fingerprint": fingerprint,
        },
        path,
    )


def _prediction(
    sample,
    node_scores,
    response_score,
    *,
    response_idx=1,
    node_threshold=0.5,
    response_threshold=0.6,
    is_anomalous_response=None,
    fingerprint=FIXTURE_FINGERPRINT,
):
    if is_anomalous_response is None:
        is_anomalous_response = response_score > response_threshold
    return {
        "sample": sample,
        "response_idx": response_idx,
        "node_threshold": node_threshold,
        "response_threshold": response_threshold,
        "node_scores": node_scores,
        "response_score": response_score,
        "is_anomalous_response": is_anomalous_response,
        "extraction_fingerprint": fingerprint,
        "checkpoint_sha256": FIXTURE_CHECKPOINT_SHA256,
        "run_id": FIXTURE_RUN_ID,
    }


def _write_validated_metadata(
    graph_dir,
    *,
    manifest_state="complete",
    report_status="pass",
    fingerprint=FIXTURE_FINGERPRINT,
):
    graph_paths = sorted(graph_dir.glob("*.pt"))
    graph_count = len(graph_paths)
    graph_hashes = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in graph_paths
    }
    manifest = {
        "state": manifest_state,
        "output_dir": str(graph_dir.resolve()),
        "extraction_fingerprint": fingerprint,
        "extraction_spec": FIXTURE_EXTRACTION_SPEC,
        "matched_samples": graph_count,
        "graph_files": graph_count,
        "failed": 0,
        "complete_no_truncation": True,
        "expected_files": [path.name for path in graph_paths],
        "graph_files_sha256": graph_hashes,
    }
    report = {
        "status": report_status,
        "graph_dir": str(graph_dir.resolve()),
        "split": "test",
        "extraction_fingerprint": fingerprint,
        "graph_files": graph_count,
        "matched_samples": graph_count,
        "invalid": 0,
        "truncated": 0,
        "input_policy": "full_context_no_truncation",
        "construction_policy": "original_layer_head_response_hyperedges",
        "quality_policy": "official_good_only",
        "label_policy": "all_ragtruth_spans_including_implicit_true",
    }
    manifest_path = graph_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest),
        encoding="utf-8",
    )
    report["manifest_sha256"] = hashlib.sha256(
        manifest_path.read_bytes()
    ).hexdigest()
    report["graph_inventory_fingerprint"] = evaluator._fingerprint(
        graph_hashes
    )
    (graph_dir / "validation_report.json").write_text(
        json.dumps(report),
        encoding="utf-8",
    )
    checkpoint_path = graph_dir.parent / "model.pt"
    checkpoint_path.write_bytes(FIXTURE_CHECKPOINT_BYTES)
    config_base = {
        **FIXTURE_CONFIG_BASE,
        "node_threshold": 0.5,
        "response_threshold": 0.6,
        "test_graph_inventory_fingerprint": report[
            "graph_inventory_fingerprint"
        ],
        "training_source_sha256": {
            name: "0" * 64 for name in evaluator.REQUIRED_TRAINING_SOURCES
        },
        "device": "cpu",
    }
    run_id = evaluator._fingerprint(config_base)
    (graph_dir.parent / "config.json").write_text(
        json.dumps(
            {
                **config_base,
                "run_id": run_id,
                "checkpoint_sha256": FIXTURE_CHECKPOINT_SHA256,
            }
        ),
        encoding="utf-8",
    )
    predictions_path = graph_dir.parent / "predictions.jsonl"
    if predictions_path.is_file():
        predictions = [
            json.loads(line)
            for line in predictions_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        for prediction in predictions:
            prediction["run_id"] = run_id
        predictions_path.write_text(
            "".join(json.dumps(prediction) + "\n" for prediction in predictions),
            encoding="utf-8",
        )


def _evaluate_synthetic(graph_dir, predictions_path, **kwargs):
    return evaluate_predictions(
        graph_dir,
        predictions_path,
        allow_unvalidated_artifacts=True,
        **kwargs,
    )


def test_ranking_metrics_handle_tied_scores():
    labels = [1, 0]
    scores = [0.5, 0.5]

    assert roc_auc_score(labels, scores) == pytest.approx(0.5)
    assert average_precision_score(labels, scores) == pytest.approx(0.5)


def test_evaluation_reports_response_token_and_per_task_metrics(tmp_path):
    graph_dir = tmp_path / "graphs"
    graph_dir.mkdir()
    _write_graph(
        graph_dir / "hypergraph_positive.pt",
        [0.0, 0.0, 1.0],
        task_type="QA",
    )
    _write_graph(
        graph_dir / "hypergraph_negative.pt",
        [0.0, 0.0, 0.0],
        task_type="Summary",
    )
    predictions_path = tmp_path / "predictions.jsonl"
    _write_prediction(
        predictions_path,
        _prediction(
            "hypergraph_positive.pt",
            [0.0, 0.1, 0.9],
            0.9,
        ),
    )
    _write_prediction(
        predictions_path,
        _prediction(
            "hypergraph_negative.pt",
            [0.0, 0.2, 0.3],
            0.2,
        ),
    )

    result = _evaluate_synthetic(graph_dir, predictions_path)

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
    assert result["extraction_fingerprint"] == FIXTURE_FINGERPRINT

    report = render_evaluation_report(result)
    assert "scope\tlevel\texamples\tpositives\tAUROC\tAUPR" in report
    assert "overall\tresponse\t2\t1\t1.000000\t1.000000" in report
    assert "overall\ttoken\t4\t1\t1.000000\t1.000000" in report
    assert "evaluated_samples\t2" in report
    assert "artifact_validation\tbypassed" in report
    assert f"extraction_fingerprint\t{FIXTURE_FINGERPRINT}" in report


def test_evaluation_requires_complete_manifest_and_passing_validation_by_default(
    tmp_path,
    monkeypatch,
):
    graph_dir = tmp_path / "graphs"
    graph_dir.mkdir()
    _write_graph(graph_dir / "sample.pt", [0.0, 0.0])
    predictions_path = tmp_path / "predictions.jsonl"
    _write_prediction(
        predictions_path,
        _prediction("sample.pt", [0.0, 0.1], 0.1),
    )

    with pytest.raises(ArtifactValidationError, match="manifest"):
        evaluate_predictions(graph_dir, predictions_path)

    _write_validated_metadata(graph_dir, manifest_state="in_progress")
    with pytest.raises(ArtifactValidationError, match="state"):
        evaluate_predictions(graph_dir, predictions_path)

    _write_validated_metadata(graph_dir, report_status="fail")
    with pytest.raises(ArtifactValidationError, match="status"):
        evaluate_predictions(graph_dir, predictions_path)

    _write_validated_metadata(graph_dir)
    with pytest.raises(ArtifactValidationError, match="partial evaluation"):
        evaluate_predictions(
            graph_dir,
            predictions_path,
            allow_partial=True,
        )
    monkeypatch.setattr(
        evaluator,
        "_verify_training_source_provenance",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(
        evaluator,
        "_verify_checkpoint_replay",
        lambda **kwargs: (
            {
                "status": "pass",
                "samples_replayed": len(kwargs["graph_paths"]),
                "metrics_score_source": "checkpoint_replay",
            },
            {
                name: {
                    "node_scores": prediction["node_scores"],
                    "hyperedge_scores": prediction.get(
                        "hyperedge_scores",
                        [],
                    ),
                    "response_score": prediction["response_score"],
                }
                for name, prediction in kwargs["predictions"].items()
            },
        ),
    )
    result = evaluate_predictions(graph_dir, predictions_path)
    assert result["artifact_validation"]["status"] == "pass"
    assert result["artifact_validation"]["split"] == "test"
    assert result["extraction_fingerprint"] == FIXTURE_FINGERPRINT
    assert result["checkpoint_replay"]["status"] == "pass"


def test_formal_evaluation_rejects_non_loadable_checkpoint(
    tmp_path,
    monkeypatch,
):
    graph_dir = tmp_path / "graphs"
    graph_dir.mkdir()
    _write_graph(graph_dir / "sample.pt", [0.0, 0.0])
    predictions_path = tmp_path / "predictions.jsonl"
    _write_prediction(
        predictions_path,
        _prediction("sample.pt", [0.0, 0.1], 0.1),
    )
    _write_validated_metadata(graph_dir)
    monkeypatch.setattr(
        evaluator,
        "_verify_training_source_provenance",
        lambda *args, **kwargs: None,
    )

    with pytest.raises(ArtifactValidationError, match="cannot load checkpoint"):
        evaluate_predictions(graph_dir, predictions_path)


def test_formal_evaluation_rejects_threshold_different_from_config(
    tmp_path,
    monkeypatch,
):
    graph_dir = tmp_path / "graphs"
    graph_dir.mkdir()
    _write_graph(graph_dir / "sample.pt", [0.0, 0.0])
    predictions_path = tmp_path / "predictions.jsonl"
    _write_prediction(
        predictions_path,
        _prediction("sample.pt", [0.0, 0.1], 0.1),
    )
    _write_validated_metadata(graph_dir)
    prediction = json.loads(predictions_path.read_text(encoding="utf-8"))
    prediction["node_threshold"] = 0.2
    predictions_path.write_text(
        json.dumps(prediction) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ArtifactValidationError, match="thresholds differ"):
        evaluate_predictions(graph_dir, predictions_path)


def test_formal_evaluation_rejects_configured_test_inventory_mismatch(tmp_path):
    graph_dir = tmp_path / "graphs"
    graph_dir.mkdir()
    _write_graph(graph_dir / "sample.pt", [0.0, 0.0])
    predictions_path = tmp_path / "predictions.jsonl"
    _write_prediction(
        predictions_path,
        _prediction("sample.pt", [0.0, 0.1], 0.1),
    )
    _write_validated_metadata(graph_dir)

    config_path = tmp_path / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["test_graph_inventory_fingerprint"] = "f" * 64
    run_payload = dict(config)
    run_payload.pop("run_id")
    run_payload.pop("checkpoint_sha256")
    config["run_id"] = evaluator._fingerprint(run_payload)
    config_path.write_text(json.dumps(config), encoding="utf-8")
    prediction = json.loads(predictions_path.read_text(encoding="utf-8"))
    prediction["run_id"] = config["run_id"]
    predictions_path.write_text(
        json.dumps(prediction) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ArtifactValidationError, match="test inventory"):
        evaluate_predictions(graph_dir, predictions_path)


def test_replayed_node_score_mutation_is_rejected():
    with pytest.raises(ArtifactValidationError, match="checkpoint replay"):
        evaluator._assert_replayed_scores_close(
            [0.0, 0.9],
            [0.0, 0.1],
            name="sample.node_scores",
        )


def test_formal_metrics_use_checkpoint_replay_scores_not_tolerated_serialized_values():
    records = [
        {
            "sample": "negative.pt",
            "task_type": "QA",
            "response_idx": 0,
            "all_node_scores": [0.0],
            "response_label": 0,
            "response_score": 0.0,
            "response_prediction": 0,
            "token_labels": [0],
            "token_scores": [0.0],
            "token_predictions": [0],
        },
        {
            "sample": "positive.pt",
            "task_type": "QA",
            "response_idx": 0,
            "all_node_scores": [9e-6],
            "response_label": 1,
            "response_score": 4.5e-6,
            "response_prediction": 1,
            "token_labels": [1],
            "token_scores": [9e-6],
            "token_predictions": [1],
        },
    ]
    replayed = {
        "negative.pt": {
            "node_scores": [0.0],
            "hyperedge_scores": [],
            "response_score": 0.0,
        },
        "positive.pt": {
            "node_scores": [0.0],
            "hyperedge_scores": [],
            "response_score": 0.0,
        },
    }

    metric_records = evaluator._metric_records_from_checkpoint_replay(
        records,
        replayed,
        node_threshold=1e-6,
        response_threshold=1e-6,
    )
    metrics = evaluator._evaluate_records(metric_records)

    assert metrics["response"]["roc_auc"] == 0.5
    assert metrics["response"]["f1"] == 0.0
    assert metrics["token"]["roc_auc"] == 0.5
    assert metrics["token"]["f1"] == 0.0


def test_fabricated_training_source_hashes_are_rejected(tmp_path):
    for name in evaluator.REQUIRED_TRAINING_SOURCES:
        (tmp_path / name).write_text("source", encoding="utf-8")
    config = {
        "training_source_sha256": {
            name: "0" * 64 for name in evaluator.REQUIRED_TRAINING_SOURCES
        },
        "git_commit": "f" * 40,
    }

    with pytest.raises(ArtifactValidationError, match="training source differs"):
        evaluator._verify_training_source_provenance(
            config,
            project_dir=tmp_path,
        )


def test_evaluation_rejects_missing_predictions_by_default(tmp_path):
    graph_dir = tmp_path / "graphs"
    graph_dir.mkdir()
    for name in ("first.pt", "second.pt"):
        _write_graph(graph_dir / name, [0.0, 0.0])
    predictions_path = tmp_path / "predictions.jsonl"
    _write_prediction(
        predictions_path,
        _prediction("first.pt", [0.0, 0.1], 0.1),
    )

    with pytest.raises(AlignmentError, match="second.pt"):
        _evaluate_synthetic(graph_dir, predictions_path)

    partial_result = _evaluate_synthetic(
        graph_dir,
        predictions_path,
        allow_partial=True,
    )
    assert partial_result["num_samples"] == 1
    assert partial_result["alignment"]["missing_predictions"] == ["second.pt"]


@pytest.mark.parametrize("stored_label", [None, 0.0])
def test_evaluation_requires_response_label_to_match_response_token_slice(
    tmp_path,
    stored_label,
):
    graph_dir = tmp_path / "graphs"
    graph_dir.mkdir()
    graph_path = graph_dir / "sample.pt"
    if stored_label is None:
        torch.save(
            {
                "response_idx": 1,
                "y_token": torch.tensor([0.0, 1.0]),
                "task_type": "Data2txt",
                "extraction_fingerprint": FIXTURE_FINGERPRINT,
            },
            graph_path,
        )
    else:
        _write_graph(
            graph_path,
            [0.0, 1.0],
            response_label=stored_label,
            task_type="Data2txt",
        )
    predictions_path = tmp_path / "predictions.jsonl"
    _write_prediction(
        predictions_path,
        _prediction("sample.pt", [0.0, 0.9], 0.9),
    )

    with pytest.raises(AlignmentError, match="response_label"):
        _evaluate_synthetic(graph_dir, predictions_path)


def test_evaluation_recomputes_response_decision_from_score_and_threshold(tmp_path):
    graph_dir = tmp_path / "graphs"
    graph_dir.mkdir()
    _write_graph(graph_dir / "sample.pt", [0.0, 1.0])
    predictions_path = tmp_path / "predictions.jsonl"
    _write_prediction(
        predictions_path,
        _prediction(
            "sample.pt",
            [0.0, 0.9],
            0.9,
            response_threshold=0.6,
            is_anomalous_response=False,
        ),
    )

    with pytest.raises(AlignmentError, match="is_anomalous_response"):
        _evaluate_synthetic(graph_dir, predictions_path)


def test_evaluation_rejects_mixed_thresholds_across_samples(tmp_path):
    graph_dir = tmp_path / "graphs"
    graph_dir.mkdir()
    predictions_path = tmp_path / "predictions.jsonl"
    for index, threshold in enumerate((0.5, 0.7)):
        sample = f"sample_{index}.pt"
        _write_graph(graph_dir / sample, [0.0, 0.0])
        _write_prediction(
            predictions_path,
            _prediction(
                sample,
                [0.0, 0.1],
                0.1,
                response_threshold=threshold,
            ),
        )

    with pytest.raises(AlignmentError, match="mixed.*threshold"):
        _evaluate_synthetic(graph_dir, predictions_path)


@pytest.mark.parametrize("prediction_fingerprint", [None, "wrong-fingerprint"])
def test_evaluation_requires_prediction_fingerprint_to_match_graph(
    tmp_path,
    prediction_fingerprint,
):
    graph_dir = tmp_path / "graphs"
    graph_dir.mkdir()
    _write_graph(graph_dir / "sample.pt", [0.0, 0.0])
    predictions_path = tmp_path / "predictions.jsonl"
    prediction = _prediction("sample.pt", [0.0, 0.1], 0.1)
    if prediction_fingerprint is None:
        prediction.pop("extraction_fingerprint")
    else:
        prediction["extraction_fingerprint"] = prediction_fingerprint
    _write_prediction(predictions_path, prediction)

    with pytest.raises(AlignmentError, match="extraction_fingerprint|fingerprints"):
        _evaluate_synthetic(graph_dir, predictions_path)


def test_evaluation_rejects_mixed_extraction_fingerprints(tmp_path):
    graph_dir = tmp_path / "graphs"
    graph_dir.mkdir()
    predictions_path = tmp_path / "predictions.jsonl"
    for index, fingerprint in enumerate((FIXTURE_FINGERPRINT, "another-run")):
        sample = f"sample_{index}.pt"
        _write_graph(
            graph_dir / sample,
            [0.0, 0.0],
            fingerprint=fingerprint,
        )
        _write_prediction(
            predictions_path,
            _prediction(
                sample,
                [0.0, 0.1],
                0.1,
                fingerprint=fingerprint,
            ),
        )

    with pytest.raises(AlignmentError, match="mixed extraction fingerprints"):
        _evaluate_synthetic(graph_dir, predictions_path)


def test_cli_atomically_writes_json_and_human_readable_report(
    tmp_path,
    monkeypatch,
):
    graph_dir = tmp_path / "graphs"
    graph_dir.mkdir()
    predictions_path = tmp_path / "predictions.jsonl"
    for index, label in enumerate((0.0, 1.0)):
        sample_name = f"sample_{index}.pt"
        _write_graph(
            graph_dir / sample_name,
            [0.0, label],
        )
        score = 0.1 + 0.8 * label
        _write_prediction(
            predictions_path,
            _prediction(
                sample_name,
                [0.0, score],
                score,
                response_threshold=0.5,
            ),
        )

    metrics_path = tmp_path / "metrics.json"
    report_path = tmp_path / "report.txt"
    replace_calls = []
    real_replace = evaluator.os.replace

    def record_replace(source, destination):
        replace_calls.append((source, destination))
        real_replace(source, destination)

    monkeypatch.setattr(evaluator.os, "replace", record_replace)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "evaluate_unsupervised_predictions.py",
            "--graph-dir",
            str(graph_dir),
            "--predictions",
            str(predictions_path),
            "--output",
            str(metrics_path),
            "--report-output",
            str(report_path),
            "--allow-unvalidated-artifacts",
        ],
    )

    main()

    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    report = report_path.read_text(encoding="utf-8")
    assert metrics["response"]["roc_auc"] == pytest.approx(1.0)
    assert metrics["response"]["aupr"] == pytest.approx(1.0)
    assert metrics["token"]["roc_auc"] == pytest.approx(1.0)
    assert metrics["token"]["aupr"] == pytest.approx(1.0)
    assert "AUROC\tAUPR" in report
    assert "overall\tresponse\t2\t1\t1.000000\t1.000000" in report
    assert [str(destination) for _, destination in replace_calls] == [
        str(metrics_path),
        str(report_path),
    ]
    assert all(not source.exists() for source, _ in replace_calls)
    assert not list(tmp_path.glob(".*.tmp"))
