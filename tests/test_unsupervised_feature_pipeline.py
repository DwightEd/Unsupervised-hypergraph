from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess

import pytest
import torch

from unsupervised_feature_learning.artifacts import (
    load_detector_artifact,
    load_feature_artifact,
    save_detector_artifact,
    save_feature_artifact,
)
from unsupervised_feature_learning.cli import main
from unsupervised_feature_learning.detectors import (
    QuantileCalibrator,
    RobustDiagonalDetector,
    ShrinkageMahalanobisDetector,
)
from unsupervised_feature_learning.schemas import get_feature_schema


def _feature_matrix(rows: int = 4, columns: int = 64) -> torch.Tensor:
    base = torch.arange(rows * columns, dtype=torch.float32).reshape(rows, columns)
    values = torch.sin(base / 13.0)
    values[:, 0] = 1.0  # constant/singular dimension
    return values


def _small_graph(offset: float = 0.0) -> dict[str, object]:
    return {
        "token_ids": torch.tensor([10, 11, 12, 13]),
        "x": torch.tensor(
            [
                [0.10, 0.20],
                [0.15, 0.25],
                [0.30 + offset, 0.35],
                [0.40, 0.45 + offset],
            ],
            dtype=torch.float32,
        ),
        "he_incidence_index": torch.tensor(
            [[0, 2, 1, 2, 3], [0, 0, 1, 1, 1]], dtype=torch.long
        ),
        "he_attr": torch.tensor(
            [[0.20 + offset / 2, 0.30 + offset, 0.0], [0.30, 0.45, 1.0]],
            dtype=torch.float32,
        ),
        "he_mark": torch.tensor([[1.0, 0.0], [1.0, 0.0]]),
        "he_member_counts": torch.tensor([2.0, 3.0]),
        "response_idx": 2,
        "num_attention_layers": 1,
        "num_attention_heads": 2,
        "num_flattened_attention_heads": 2,
        "construction_policy": "original_layer_head_response_hyperedges",
        "tau": 0.10,
        "y_token": torch.tensor([0.0, 0.0, 1.0, 0.0]),
        "response_label": 1,
        "source_id": "for-evaluation-only",
        "split": "train",
    }


@pytest.mark.parametrize(
    "detector",
    [
        RobustDiagonalDetector(eps=1e-4),
        ShrinkageMahalanobisDetector(shrinkage=0.2, eps=1e-4),
    ],
)
def test_detectors_are_finite_deterministic_and_have_no_y_argument(detector):
    features = _feature_matrix(rows=3, columns=64)
    detector.fit(features)
    first = detector.score_samples(features)
    second = detector.score_samples(features)

    assert first.shape == (3,)
    assert torch.isfinite(first).all()
    assert torch.equal(first, second)
    with pytest.raises(TypeError):
        detector.fit(features, torch.tensor([0, 1, 0]))


def test_quantile_calibrator_uses_only_unlabeled_scores():
    calibrator = QuantileCalibrator().fit(
        torch.tensor([0.1, 0.2, 0.3, 0.4]), quantile=0.75
    )
    predictions = calibrator.predict(torch.tensor([0.1, 0.5]))
    assert calibrator.threshold == pytest.approx(0.325)
    assert torch.equal(predictions, torch.tensor([False, True]))


def test_feature_and_detector_artifacts_are_tensor_only_and_schema_bound(tmp_path):
    schema = get_feature_schema("graph_depth6_v1")
    feature_path = tmp_path / "features.pt"
    detector_path = tmp_path / "detector.pt"
    values = _feature_matrix(columns=schema.dimension)

    save_feature_artifact(
        feature_path,
        values=values,
        schema=schema,
        config={"kind": "graph"},
    )
    feature_artifact = load_feature_artifact(feature_path)
    detector = RobustDiagonalDetector().fit(feature_artifact["values"])
    save_detector_artifact(
        detector_path,
        detector=detector,
        schema_sha256=schema.sha256,
        schema_id=schema.schema_id,
        reference_assumption="clean-reference",
    )
    detector_artifact = load_detector_artifact(detector_path)

    serialized = repr((feature_artifact, detector_artifact)).lower()
    for forbidden in (
        "y_token",
        "response_label",
        "source_id",
        "split",
        "relative_path",
    ):
        assert forbidden not in serialized
    assert detector_artifact["schema_sha256"] == schema.sha256
    assert detector_artifact["reference_assumption"] == "clean-reference"

    tampered = dict(feature_artifact)
    tampered["schema_sha256"] = "0" * 64
    torch.save(tampered, feature_path)
    with pytest.raises(ValueError, match="schema hash"):
        load_feature_artifact(feature_path)


def test_detector_artifact_rejects_unknown_reference_claim(tmp_path):
    schema = get_feature_schema("graph_depth6_v1")
    detector = RobustDiagonalDetector().fit(_feature_matrix())
    with pytest.raises(ValueError, match="reference assumption"):
        save_detector_artifact(
            tmp_path / "detector.pt",
            detector=detector,
            schema_sha256=schema.sha256,
            schema_id=schema.schema_id,
            reference_assumption="prevalence-free",
        )


def test_cli_extract_inspect_fit_calibrate_and_score(tmp_path):
    graph_dir = tmp_path / "graphs"
    graph_dir.mkdir()
    for index, offset in enumerate((0.0, 0.01, 0.02, 0.03)):
        graph = _small_graph(offset)
        graph["response_label"] = index % 2
        torch.save(graph, graph_dir / f"sample_{index}.pt")

    features = tmp_path / "features.pt"
    index_path = tmp_path / "features.index.jsonl"
    summary_path = tmp_path / "summary.json"
    comparison_path = tmp_path / "feature_comparison.json"
    detector_path = tmp_path / "detector.pt"
    calibrated_path = tmp_path / "detector.calibrated.pt"
    scores_path = tmp_path / "scores.jsonl"

    assert (
        main(
            [
                "extract",
                "--input-dir",
                str(graph_dir),
                "--kind",
                "graph",
                "--schema",
                "graph_depth6_v1",
                "--output",
                str(features),
                "--index-output",
                str(index_path),
            ]
        )
        == 0
    )
    artifact = torch.load(features, map_location="cpu", weights_only=True)
    assert artifact["values"].shape == (4, 64)
    assert "y_token" not in repr(artifact)
    assert "sample_0.pt" not in repr(artifact)

    assert main(["inspect", "--features", str(features), "--output", str(summary_path)]) == 0
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["artifact_type"] == "feature_summary_v1"
    assert summary["rows"] == 4
    assert len(summary["features"]) == 64

    assert (
        main(
            [
                "compare",
                "--features",
                str(features),
                "--index",
                str(index_path),
                "--input-dir",
                str(graph_dir),
                "--output",
                str(comparison_path),
            ]
        )
        == 0
    )
    comparison = json.loads(comparison_path.read_text(encoding="utf-8"))
    assert comparison["artifact_type"] == "posthoc_feature_comparison_v1"
    assert comparison["label_use"] == "evaluation_only"
    assert comparison["negative_count"] == comparison["positive_count"] == 2
    assert len(comparison["features"]) == 64
    assert "sample_labels" not in comparison

    with pytest.raises(SystemExit):
        main(
            [
                "fit",
                "--features",
                str(features),
                "--detector",
                "shrinkage-mahalanobis",
                "--output",
                str(detector_path),
            ]
        )

    assert (
        main(
            [
                "fit",
                "--features",
                str(features),
                "--detector",
                "shrinkage-mahalanobis",
                "--shrinkage",
                "0.2",
                "--reference-assumption",
                "clean-reference",
                "--output",
                str(detector_path),
            ]
        )
        == 0
    )
    assert (
        main(
            [
                "calibrate",
                "--detector",
                str(detector_path),
                "--features",
                str(features),
                "--quantile",
                "0.75",
                "--output",
                str(calibrated_path),
            ]
        )
        == 0
    )
    assert (
        main(
            [
                "score",
                "--detector",
                str(calibrated_path),
                "--features",
                str(features),
                "--index",
                str(index_path),
                "--output",
                str(scores_path),
            ]
        )
        == 0
    )
    score_rows = [
        json.loads(line)
        for line in scores_path.read_text(encoding="utf-8").splitlines()
    ]
    assert len(score_rows) == 4
    assert all("anomaly_score" in row and "is_anomaly" in row for row in score_rows)
    assert all(Path(row["relative_path"]).suffix == ".pt" for row in score_rows)


def test_cli_rejects_mixed_graph_construction_contracts(tmp_path):
    graph_dir = tmp_path / "graphs"
    graph_dir.mkdir()
    first = _small_graph()
    second = _small_graph(0.01)
    second["tau"] = 0.20
    torch.save(first, graph_dir / "first.pt")
    torch.save(second, graph_dir / "second.pt")

    with pytest.raises(ValueError, match="mixed extraction contracts"):
        main(
            [
                "extract",
                "--input-dir",
                str(graph_dir),
                "--kind",
                "graph",
                "--schema",
                "graph_depth6_v1",
                "--output",
                str(tmp_path / "features.pt"),
                "--index-output",
                str(tmp_path / "features.index.jsonl"),
            ]
        )


def test_full_feature_audit_shell_script_is_strict_and_label_isolated():
    project_root = Path(__file__).resolve().parents[1]
    script = project_root / "run_unsupervised_feature_audit.sh"
    contents = script.read_text(encoding="utf-8")

    assert "set -euo pipefail" in contents
    assert "REFERENCE_ASSUMPTION" in contents
    for command in ("extract", "inspect", "fit", "calibrate", "score"):
        assert f" {command}" in contents
    assert "y_token" not in contents
    assert "response_label" not in contents

    bash = shutil.which("bash")
    if bash:
        subprocess.run([bash, "-n", str(script)], check=True)
