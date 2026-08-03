from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from unsupervised_feature_learning.artifacts import (
    contract_sha256,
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


def _builder_fingerprint(value: dict[str, object]) -> str:
    payload = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _write_formal_graph_directory(
    directory: Path,
    *,
    response_id: str = "formal-response",
    source_id: str = "for-evaluation-only",
    generator_model: str = "gpt-3.5-turbo",
    split: str = "train",
):
    directory.mkdir()
    graph = _small_graph()
    graph.update(
        {
            "response_id": response_id,
            "source_id": source_id,
            "split": split,
            "builder_schema": "original-all-layers-all-heads-full-context-v1",
            "input_policy": "full_context_no_truncation",
            "quality_policy": "official_good_only",
            "label_policy": "all_ragtruth_spans_including_implicit_true",
            "was_truncated": False,
        }
    )
    spec = {
        "builder_schema": graph["builder_schema"],
        "builder_sha256": "1" * 64,
        "input_policy": graph["input_policy"],
        "construction_policy": graph["construction_policy"],
        "quality_policy": graph["quality_policy"],
        "label_policy": graph["label_policy"],
        "system_prompt": "You are a helpful assistant.",
        "tokenization_policy": "render_full_chat_then_tokenize_full_response",
        "truncation": False,
        "all_layers": True,
        "all_heads": True,
        "head_aggregation": "none",
        "top_k": None,
        "tau_rule": "strict_greater_than",
        "tau": graph["tau"],
        "attention_source": "direct_model_forward",
        "attention_cache_dtype": None,
        "attention_cache_floor": None,
        "model_files_sha256": {"weights": "2" * 64},
        "model_class": "FormalModel",
        "tokenizer_class": "FormalTokenizer",
        "transformers_version": "4.46.3",
        "tokenizers_version": "0.20.3",
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "max_position_embeddings": 4096,
        "dtype": "torch.float16",
        "attn_implementation": "eager",
        "generator_model": generator_model,
        "task_type": "QA",
        "torch_version": torch.__version__,
        "split": split,
    }
    graph["extraction_fingerprint"] = _builder_fingerprint(spec)
    graph["generator_model"] = generator_model
    graph["task_type"] = spec["task_type"]
    torch.save(graph, directory / "formal.pt")
    manifest_path = directory / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "state": "complete",
                "extraction_fingerprint": graph["extraction_fingerprint"],
                "extraction_spec": spec,
                "graph_files": 1,
                "graph_files_sha256": {
                    "formal.pt": hashlib.sha256(
                        (directory / "formal.pt").read_bytes()
                    ).hexdigest()
                },
            }
        ),
        encoding="utf-8",
    )
    manifest_digest = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    (directory / "validation_report.json").write_text(
        json.dumps({"status": "pass", "manifest_sha256": manifest_digest}),
        encoding="utf-8",
    )


def _write_formal_cache_directory(
    directory: Path,
    *,
    response_id: str = "cache-response",
    source_id: str = "cache-source",
    generator_model: str = "gpt-3.5-turbo",
):
    directory.mkdir()
    spec = {
        "attention_cache_schema": "ragtruth-response-attention-cache-v1",
        "cache_dtype": "torch.float32",
        "attention_floor": 0.05,
        "input_policy": "full_context_no_truncation",
        "quality_policy": "official_good_only",
        "label_policy": "all_ragtruth_spans_including_implicit_true",
        "system_prompt": "You are a helpful assistant.",
        "tokenization_policy": "render_full_chat_then_tokenize_full_response",
        "truncation": False,
        "all_layers": True,
        "all_heads": True,
        "model_files_sha256": {"weights": "2" * 64},
        "model_class": "FormalModel",
        "tokenizer_class": "FormalTokenizer",
        "transformers_version": "4.46.3",
        "tokenizers_version": "0.20.3",
        "num_hidden_layers": 1,
        "num_attention_heads": 1,
        "max_position_embeddings": 4096,
        "dtype": "torch.float16",
        "attn_implementation": "eager",
        "generator_model": generator_model,
        "task_type": "QA",
        "torch_version": torch.__version__,
    }
    fingerprint = _builder_fingerprint(spec)
    cache = {
        "attention_cache_schema": spec["attention_cache_schema"],
        "attention_cache_fingerprint": fingerprint,
        "cache_dtype": spec["cache_dtype"],
        "source_id": source_id,
        "response_id": response_id,
        "split": "train",
        "task_type": spec["task_type"],
        "generator_model": generator_model,
        "quality": "good",
        "input_policy": spec["input_policy"],
        "was_truncated": False,
        "token_ids": torch.tensor([10, 11, 12, 13]),
        "y_token": torch.tensor([0.0, 0.0, 0.0, 1.0]),
        "response_idx": 2,
        "num_attention_layers": 1,
        "num_attention_heads": 1,
        "attention_diagonal": torch.tensor([[[0.10, 0.10, 0.20, 0.20]]]),
        "response_row_ptr": torch.tensor([0, 1, 2], dtype=torch.int64),
        "response_column_indices": torch.tensor([0, 0], dtype=torch.int32),
        "response_values": torch.tensor([0.20, 0.20]),
        "attention_floor": spec["attention_floor"],
    }
    cache_path = directory / "attention_formal.pt"
    torch.save(cache, cache_path)
    cache_hash = hashlib.sha256(cache_path.read_bytes()).hexdigest()
    (directory / "manifest.json").write_text(
        json.dumps(
            {
                "state": "complete",
                "attention_cache_fingerprint": fingerprint,
                "attention_cache_spec": spec,
                "cache_files": 1,
                "cache_file_names": [cache_path.name],
                "cache_files_sha256": {cache_path.name: cache_hash},
            }
        ),
        encoding="utf-8",
    )


def _refresh_formal_graph_inventory(directory: Path):
    manifest_path = directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    graph_paths = sorted(directory.glob("*.pt"))
    manifest["graph_files"] = len(graph_paths)
    manifest["graph_files_sha256"] = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in graph_paths
    }
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    (directory / "validation_report.json").write_text(
        json.dumps(
            {
                "status": "pass",
                "manifest_sha256": hashlib.sha256(
                    manifest_path.read_bytes()
                ).hexdigest(),
            }
        ),
        encoding="utf-8",
    )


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


def test_robust_detector_uses_the_conventional_even_sample_median():
    detector = RobustDiagonalDetector(eps=1e-4).fit(torch.tensor([[0.0], [10.0]]))
    scores = detector.score_samples(torch.tensor([[0.0], [10.0]]))
    assert detector.location.item() == pytest.approx(5.0)
    assert detector.scale.item() > 1.0
    assert scores[0].item() == pytest.approx(scores[1].item())


def test_shrinkage_mahalanobis_is_invariant_to_column_units():
    reference = _feature_matrix(rows=8, columns=6)
    held_out = _feature_matrix(rows=3, columns=6) + 0.17
    scales = torch.tensor([1.0, 10.0, 0.1, 3.0, 7.0, 0.5])
    offsets = torch.tensor([4.0, -2.0, 1.0, 0.0, 8.0, -5.0])

    original = ShrinkageMahalanobisDetector(shrinkage=0.2).fit(reference)
    transformed = ShrinkageMahalanobisDetector(shrinkage=0.2).fit(
        reference * scales + offsets
    )
    assert torch.allclose(
        original.score_samples(held_out),
        transformed.score_samples(held_out * scales + offsets),
        atol=2e-4,
        rtol=2e-4,
    )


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
    extraction_contract = {"mode": "legacy", "kind": "graph", "tau": 0.1}
    index_digest = hashlib.sha256(b"test-index").hexdigest()
    sample_digest = hashlib.sha256(b"test-samples").hexdigest()

    save_feature_artifact(
        feature_path,
        values=values,
        schema=schema,
        config={"kind": "graph"},
        extraction_contract=extraction_contract,
        index_sha256=index_digest,
        ordered_sample_sha256=sample_digest,
    )
    feature_artifact = load_feature_artifact(feature_path)
    detector = RobustDiagonalDetector().fit(feature_artifact["values"])
    save_detector_artifact(
        detector_path,
        detector=detector,
        schema_sha256=schema.sha256,
        schema_id=schema.schema_id,
        reference_assumption="clean-reference",
        extraction_contract=feature_artifact["extraction_contract"],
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
    assert detector_artifact["extraction_contract_sha256"] == contract_sha256(
        extraction_contract
    )

    tampered = dict(feature_artifact)
    tampered["schema_sha256"] = "0" * 64
    torch.save(tampered, feature_path)
    with pytest.raises(ValueError, match="schema hash"):
        load_feature_artifact(feature_path)

    with pytest.raises(ValueError, match="kind.*schema"):
        save_feature_artifact(
            feature_path,
            values=values,
            schema=schema,
            config={"kind": "cache"},
            extraction_contract=extraction_contract,
            index_sha256=index_digest,
            ordered_sample_sha256=sample_digest,
        )

    with pytest.raises(ValueError, match="non-empty"):
        save_feature_artifact(
            feature_path,
            values=torch.zeros((0, schema.dimension)),
            schema=schema,
            config={"kind": "graph"},
            extraction_contract=extraction_contract,
            index_sha256=index_digest,
            ordered_sample_sha256=sample_digest,
        )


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
            extraction_contract={"mode": "legacy", "kind": "graph"},
        )

    with pytest.raises(ValueError, match="clean-reference"):
        save_detector_artifact(
            tmp_path / "detector.pt",
            detector=ShrinkageMahalanobisDetector().fit(_feature_matrix()),
            schema_sha256=schema.sha256,
            schema_id=schema.schema_id,
            reference_assumption="mostly-normal",
            extraction_contract={"mode": "legacy", "kind": "graph"},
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
                "--allow-legacy-artifacts",
            ]
        )
        == 0
    )
    artifact = torch.load(features, map_location="cpu", weights_only=True)
    assert artifact["values"].shape == (4, 64)
    assert "y_token" not in repr(artifact)
    assert "sample_0.pt" not in repr(artifact)
    assert len(artifact["index_sha256"]) == 64
    assert len(artifact["ordered_sample_sha256"]) == 64

    assert (
        main(["inspect", "--features", str(features), "--output", str(summary_path)])
        == 0
    )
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
                "--label-semantics",
                "hallucination",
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

    tampered_index = tmp_path / "tampered.index.jsonl"
    index_lines = index_path.read_text(encoding="utf-8").splitlines()
    tampered_index.write_text("\n".join(reversed(index_lines)) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="index digest"):
        main(
            [
                "score",
                "--detector",
                str(calibrated_path),
                "--features",
                str(features),
                "--index",
                str(tampered_index),
                "--output",
                str(tmp_path / "tampered.scores.jsonl"),
            ]
        )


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
                "--allow-legacy-artifacts",
            ]
        )


def test_cli_accepts_a_validated_formal_manifest_and_binds_its_contract(tmp_path):
    graph_dir = tmp_path / "formal"
    _write_formal_graph_directory(graph_dir)
    feature_path = tmp_path / "formal.features.pt"
    index_path = tmp_path / "formal.index.jsonl"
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
                str(feature_path),
                "--index-output",
                str(index_path),
            ]
        )
        == 0
    )
    artifact = load_feature_artifact(feature_path)
    assert artifact["extraction_contract"]["mode"] == "formal-validated"
    assert artifact["extraction_contract"]["observer_contract"]["tau"] == 0.10
    assert artifact["extraction_contract"]["observer_contract"]["generator_model"]
    assert artifact["extraction_contract"]["observer_contract"]["task_type"] == "QA"
    assert artifact["extraction_contract"]["observer_contract"]["torch_version"]


def test_formal_cache_recomputes_fingerprint_and_checks_content_inventory(tmp_path):
    cache_dir = tmp_path / "formal-cache"
    _write_formal_cache_directory(cache_dir)

    def extract(stem: str):
        return main(
            [
                "extract",
                "--input-dir",
                str(cache_dir),
                "--kind",
                "cache",
                "--schema",
                "cache_enriched_v1",
                "--tau",
                "0.10",
                "--output",
                str(tmp_path / f"{stem}.features.pt"),
                "--index-output",
                str(tmp_path / f"{stem}.index.jsonl"),
            ]
        )

    assert extract("valid") == 0
    cache_path = cache_dir / "attention_formal.pt"
    cache = torch.load(cache_path, map_location="cpu", weights_only=True)
    cache["response_values"][0] = 0.25
    torch.save(cache, cache_path)
    with pytest.raises(ValueError, match="manifest inventory"):
        extract("tampered")

    spoofed_dir = tmp_path / "spoofed-cache"
    _write_formal_cache_directory(spoofed_dir)
    spoofed_path = spoofed_dir / "attention_formal.pt"
    spoofed = torch.load(spoofed_path, map_location="cpu", weights_only=True)
    spoofed["attention_cache_fingerprint"] = "a" * 64
    torch.save(spoofed, spoofed_path)
    manifest_path = spoofed_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["attention_cache_fingerprint"] = "a" * 64
    manifest["cache_files_sha256"][spoofed_path.name] = hashlib.sha256(
        spoofed_path.read_bytes()
    ).hexdigest()
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="fingerprint"):
        main(
            [
                "extract",
                "--input-dir",
                str(spoofed_dir),
                "--kind",
                "cache",
                "--schema",
                "cache_enriched_v1",
                "--tau",
                "0.10",
                "--output",
                str(tmp_path / "spoofed.features.pt"),
                "--index-output",
                str(tmp_path / "spoofed.index.jsonl"),
            ]
        )


def test_split_integrity_rejects_generator_contract_mismatch(tmp_path):
    fit_dir = tmp_path / "fit-formal"
    calibration_dir = tmp_path / "calibration-formal"
    test_dir = tmp_path / "test-formal"
    _write_formal_graph_directory(
        fit_dir,
        response_id="fit-response",
        source_id="fit-source",
    )
    _write_formal_graph_directory(
        calibration_dir,
        response_id="calibration-response",
        source_id="calibration-source",
        generator_model="different-generator",
    )
    _write_formal_graph_directory(
        test_dir,
        response_id="test-response",
        source_id="test-source",
    )

    with pytest.raises(ValueError, match="contract differs"):
        main(
            [
                "check-splits",
                "--fit-dir",
                str(fit_dir),
                "--calibration-dir",
                str(calibration_dir),
                "--test-dir",
                str(test_dir),
                "--kind",
                "graph",
                "--output",
                str(tmp_path / "split-integrity.json"),
            ]
        )


def test_cross_split_contract_mismatch_is_rejected(tmp_path):
    first_dir = tmp_path / "first"
    second_dir = tmp_path / "second"
    first_dir.mkdir()
    second_dir.mkdir()
    first = _small_graph()
    second = _small_graph(0.01)
    second["tau"] = 0.20
    torch.save(first, first_dir / "first.pt")
    torch.save(second, second_dir / "second.pt")

    def extract(directory, stem):
        feature_path = tmp_path / f"{stem}.features.pt"
        index_path = tmp_path / f"{stem}.index.jsonl"
        main(
            [
                "extract",
                "--input-dir",
                str(directory),
                "--kind",
                "graph",
                "--schema",
                "graph_depth6_v1",
                "--output",
                str(feature_path),
                "--index-output",
                str(index_path),
                "--allow-legacy-artifacts",
            ]
        )
        return feature_path

    first_features = extract(first_dir, "first")
    second_features = extract(second_dir, "second")
    detector_path = tmp_path / "detector.pt"
    main(
        [
            "fit",
            "--features",
            str(first_features),
            "--detector",
            "robust-diagonal",
            "--reference-assumption",
            "clean-reference",
            "--output",
            str(detector_path),
        ]
    )
    with pytest.raises(ValueError, match="extraction contract"):
        main(
            [
                "calibrate",
                "--detector",
                str(detector_path),
                "--features",
                str(second_features),
                "--output",
                str(tmp_path / "calibrated.pt"),
            ]
        )


def test_split_integrity_checks_ids_content_and_real_paths(tmp_path):
    split_dirs = {}
    for split_index, split_name in enumerate(("fit", "calibration", "test")):
        directory = tmp_path / split_name
        directory.mkdir()
        graph = _small_graph(0.01 * split_index)
        graph["response_id"] = f"response-{split_name}"
        graph["source_id"] = f"source-{split_name}"
        torch.save(graph, directory / f"{split_name}.pt")
        split_dirs[split_name] = directory
    report_path = tmp_path / "split_integrity.json"

    assert (
        main(
            [
                "check-splits",
                "--fit-dir",
                str(split_dirs["fit"]),
                "--calibration-dir",
                str(split_dirs["calibration"]),
                "--test-dir",
                str(split_dirs["test"]),
                "--kind",
                "graph",
                "--output",
                str(report_path),
                "--allow-legacy-artifacts",
            ]
        )
        == 0
    )
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["status"] == "pass"
    assert report["overlap_counts"] == {
        "calibration_test": 0,
        "fit_calibration": 0,
        "fit_test": 0,
    }

    duplicate = _small_graph(0.04)
    duplicate["response_id"] = "new-response"
    duplicate["source_id"] = "source-fit"
    torch.save(duplicate, split_dirs["test"] / "duplicate-group.pt")
    with pytest.raises(ValueError, match="group overlap"):
        main(
            [
                "check-splits",
                "--fit-dir",
                str(split_dirs["fit"]),
                "--calibration-dir",
                str(split_dirs["calibration"]),
                "--test-dir",
                str(split_dirs["test"]),
                "--kind",
                "graph",
                "--output",
                str(report_path),
                "--allow-legacy-artifacts",
            ]
        )

    with pytest.raises(ValueError, match="distinct resolved directories"):
        main(
            [
                "check-splits",
                "--fit-dir",
                str(split_dirs["fit"]),
                "--calibration-dir",
                str(split_dirs["fit"] / "."),
                "--test-dir",
                str(split_dirs["calibration"]),
                "--kind",
                "graph",
                "--output",
                str(report_path),
                "--allow-legacy-artifacts",
            ]
        )


def test_split_integrity_rejects_same_feature_content_with_rewritten_ids(tmp_path):
    split_dirs = {}
    for split_name in ("fit", "calibration", "test"):
        directory = tmp_path / f"semantic-{split_name}"
        directory.mkdir()
        graph = _small_graph()
        graph["response_id"] = f"rewritten-response-{split_name}"
        graph["source_id"] = f"rewritten-source-{split_name}"
        graph["split"] = split_name
        torch.save(graph, directory / f"{split_name}.pt")
        split_dirs[split_name] = directory

    with pytest.raises(ValueError, match="semantic content overlap"):
        main(
            [
                "check-splits",
                "--fit-dir",
                str(split_dirs["fit"]),
                "--calibration-dir",
                str(split_dirs["calibration"]),
                "--test-dir",
                str(split_dirs["test"]),
                "--kind",
                "graph",
                "--output",
                str(tmp_path / "semantic-overlap.json"),
                "--allow-legacy-artifacts",
            ]
        )


def test_split_report_is_bound_to_the_features_extracted_after_the_check(tmp_path):
    split_dirs = {}
    feature_paths = {}
    for split_index, split_name in enumerate(("fit", "calibration", "test")):
        directory = tmp_path / f"bound-{split_name}"
        directory.mkdir()
        graph = _small_graph(0.01 * split_index)
        graph["response_id"] = f"bound-response-{split_name}"
        graph["source_id"] = f"bound-source-{split_name}"
        torch.save(graph, directory / f"{split_name}.pt")
        split_dirs[split_name] = directory

    report_path = tmp_path / "pre-extraction-integrity.json"
    assert (
        main(
            [
                "check-splits",
                "--fit-dir",
                str(split_dirs["fit"]),
                "--calibration-dir",
                str(split_dirs["calibration"]),
                "--test-dir",
                str(split_dirs["test"]),
                "--kind",
                "graph",
                "--output",
                str(report_path),
                "--allow-legacy-artifacts",
            ]
        )
        == 0
    )
    for split_name, directory in split_dirs.items():
        feature_path = tmp_path / f"{split_name}.bound.features.pt"
        feature_paths[split_name] = feature_path
        main(
            [
                "extract",
                "--input-dir",
                str(directory),
                "--kind",
                "graph",
                "--schema",
                "graph_depth6_v1",
                "--output",
                str(feature_path),
                "--index-output",
                str(tmp_path / f"{split_name}.bound.index.jsonl"),
                "--allow-legacy-artifacts",
            ]
        )

    binding_path = tmp_path / "split-feature-binding.json"
    verify_args = [
        "verify-split-features",
        "--split-report",
        str(report_path),
        "--fit-features",
        str(feature_paths["fit"]),
        "--calibration-features",
        str(feature_paths["calibration"]),
        "--test-features",
        str(feature_paths["test"]),
        "--output",
        str(binding_path),
    ]
    assert main(verify_args) == 0
    assert json.loads(binding_path.read_text(encoding="utf-8"))["status"] == "pass"

    changed = _small_graph(0.07)
    changed["response_id"] = "bound-response-fit"
    changed["source_id"] = "bound-source-fit"
    torch.save(changed, split_dirs["fit"] / "fit.pt")
    main(
        [
            "extract",
            "--input-dir",
            str(split_dirs["fit"]),
            "--kind",
            "graph",
            "--schema",
            "graph_depth6_v1",
            "--output",
            str(feature_paths["fit"]),
            "--index-output",
            str(tmp_path / "fit.changed.index.jsonl"),
            "--allow-legacy-artifacts",
        ]
    )
    with pytest.raises(ValueError, match="pre-extraction split report"):
        main(verify_args)


def test_full_feature_audit_shell_script_is_strict_and_label_isolated():
    project_root = Path(__file__).resolve().parents[1]
    script = project_root / "run_unsupervised_feature_audit.sh"
    contents = script.read_text(encoding="utf-8")

    assert "set -euo pipefail" in contents
    assert "REFERENCE_ASSUMPTION" in contents
    assert "pwd -P" in contents
    assert " check-splits" in contents
    assert " verify-split-features" in contents
    assert " materialize-reference-splits" in contents
    assert "TRAIN_INPUT_DIR" in contents
    assert "mktemp" in contents
    for command in ("extract", "inspect", "fit", "calibrate", "score"):
        assert f" {command}" in contents
    assert "y_token" not in contents
    assert "response_label" not in contents

    bash = shutil.which("bash")
    if bash:
        subprocess.run([bash, "-n", str(script)], check=True)


def test_full_shell_run_materializes_formal_train_and_finishes(tmp_path):
    project_root = Path(__file__).resolve().parents[1]
    script = project_root / "run_unsupervised_feature_audit.sh"
    bash = shutil.which("bash")
    if bash is None and os.name == "nt":
        candidate = Path("C:/Program Files/Git/bin/bash.exe")
        bash = str(candidate) if candidate.is_file() else None
    if bash is None:
        pytest.skip("bash is unavailable")

    train_dir = tmp_path / "formal-train"
    test_dir = tmp_path / "formal-test"
    _write_formal_graph_directory(
        train_dir,
        response_id="train-response-0",
        source_id="train-source-0",
        split="train",
    )
    base = torch.load(
        train_dir / "formal.pt",
        map_location="cpu",
        weights_only=True,
    )
    for index in range(1, 4):
        graph = dict(base)
        graph["x"] = torch.as_tensor(base["x"]).clone() + 0.01 * index
        graph["token_ids"] = torch.as_tensor(base["token_ids"]).clone()
        graph["token_ids"][-1] += index
        graph["response_id"] = f"train-response-{index}"
        graph["source_id"] = f"train-source-{index}"
        torch.save(graph, train_dir / f"formal_{index}.pt")
    _refresh_formal_graph_inventory(train_dir)

    _write_formal_graph_directory(
        test_dir,
        response_id="test-response",
        source_id="test-source",
        split="test",
    )
    test_graph_path = test_dir / "formal.pt"
    test_graph = torch.load(
        test_graph_path,
        map_location="cpu",
        weights_only=True,
    )
    test_graph["x"] = torch.as_tensor(test_graph["x"]).clone() + 0.08
    test_graph["token_ids"] = torch.as_tensor(test_graph["token_ids"]).clone()
    test_graph["token_ids"][-1] += 8
    torch.save(test_graph, test_graph_path)
    _refresh_formal_graph_inventory(test_dir)

    def bash_path(path: Path) -> str:
        if os.name != "nt":
            return str(path)
        result = subprocess.run(
            [bash, "-lc", 'cygpath -u "$1"', "_", str(path)],
            check=True,
            capture_output=True,
            text=True,
        )
        return result.stdout.strip()

    output_dir = tmp_path / "feature-audit-output"
    environment = os.environ.copy()
    environment.update(
        {
            "PYTHON_BIN": bash_path(Path(sys.executable)),
            "TRAIN_INPUT_DIR": bash_path(train_dir),
            "TEST_INPUT_DIR": bash_path(test_dir),
            "OUTPUT_DIR": bash_path(output_dir),
            "REFERENCE_ASSUMPTION": "mostly-normal",
            "INPUT_KIND": "graph",
            "FEATURE_SCHEMA": "graph_depth6_v1",
            "CALIBRATION_FRACTION": "0.25",
            "REFERENCE_SPLIT_SEED": "19",
        }
    )
    completed = subprocess.run(
        [bash, bash_path(script)],
        cwd=project_root,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr
    assert (output_dir / "reference_split_materialization.json").is_file()
    assert (output_dir / "split_integrity.json").is_file()
    assert (output_dir / "detector.calibrated.pt").is_file()
    assert (output_dir / "test.scores.jsonl").is_file()


def test_partial_cache_pilot_shell_accepts_an_in_progress_manifest(tmp_path):
    project_root = Path(__file__).resolve().parents[1]
    script = project_root / "run_partial_attention_feature_pilot.sh"
    bash = shutil.which("bash")
    if bash is None and os.name == "nt":
        candidate = Path("C:/Program Files/Git/bin/bash.exe")
        bash = str(candidate) if candidate.is_file() else None
    if bash is None:
        pytest.skip("bash is unavailable")

    def bash_path(path: Path) -> str:
        if os.name != "nt":
            return str(path)
        result = subprocess.run(
            [bash, "-lc", 'cygpath -u "$1"', "_", str(path)],
            check=True,
            capture_output=True,
            text=True,
        )
        return result.stdout.strip()

    cache_dir = tmp_path / "in-progress-cache"
    _write_formal_cache_directory(cache_dir)
    hallucinated_path = cache_dir / "attention_formal.pt"
    correct = torch.load(
        hallucinated_path,
        map_location="cpu",
        weights_only=True,
    )
    correct["source_id"] = "cache-source-correct"
    correct["response_id"] = "cache-response-correct"
    correct["y_token"] = torch.zeros_like(correct["y_token"])
    correct["token_ids"] = torch.as_tensor(correct["token_ids"]).clone()
    correct["token_ids"][-1] += 1
    correct["attention_diagonal"] = torch.as_tensor(
        correct["attention_diagonal"]
    ).clone()
    correct["attention_diagonal"][..., 2:] -= 0.05
    torch.save(correct, cache_dir / "attention_correct.pt")

    manifest_path = cache_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["state"] = "in_progress"
    manifest["saved"] = 2
    manifest.pop("cache_files")
    manifest.pop("cache_file_names")
    manifest.pop("cache_files_sha256")
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    output_dir = tmp_path / "partial-pilot-output"
    environment = os.environ.copy()
    environment.update(
        {
            "PYTHON_BIN": bash_path(Path(sys.executable)),
            "ATTENTION_CACHE_DIR": bash_path(cache_dir),
            "OUTPUT_DIR": bash_path(output_dir),
            "ATTENTION_TAU": "0.05",
        }
    )
    completed = subprocess.run(
        [bash, bash_path(script)],
        cwd=project_root,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr
    metadata = json.loads(
        (output_dir / "snapshot_metadata.json").read_text(encoding="utf-8")
    )
    assert metadata["source_manifest_state"] == "in_progress"
    assert metadata["snapshot_files"] == 2
    artifact = torch.load(
        output_dir / "partial.features.pt",
        map_location="cpu",
        weights_only=True,
    )
    assert artifact["values"].shape == (2, 94)
    comparison = json.loads(
        (output_dir / "partial.feature_comparison.json").read_text(
            encoding="utf-8"
        )
    )
    assert comparison["negative_count"] == 1
    assert comparison["positive_count"] == 1
    assert (output_dir / "ranked_features.tsv").is_file()
    assert (output_dir / "ranked_nonboundary_features.tsv").is_file()


def test_partial_cache_pilot_shell_documents_its_exploratory_contract():
    project_root = Path(__file__).resolve().parents[1]
    script = project_root / "run_partial_attention_feature_pilot.sh"
    contents = script.read_text(encoding="utf-8")

    assert "set -euo pipefail" in contents
    assert "ATTENTION_CACHE_DIR" in contents
    assert "--allow-legacy-artifacts" in contents
    assert "source_manifest_state" in contents
    assert "state must be 'complete'" not in contents
    assert "mostly-normal" not in contents
    assert " fit " not in contents
    assert " calibrate " not in contents
    assert " score " not in contents

    bash = shutil.which("bash")
    if bash:
        subprocess.run([bash, "-n", str(script)], check=True)


def test_directional_partial_pilot_shell_is_source_split_and_label_isolated():
    project_root = Path(__file__).resolve().parents[1]
    script = project_root / "run_partial_directional_unsupervised_pilot.sh"
    contents = script.read_text(encoding="utf-8")

    assert "set -euo pipefail" in contents
    assert "PILOT_DIR" in contents
    assert "frozen_input" in contents
    assert "materialize-exploratory-splits" in contents
    assert "check-splits" in contents
    assert "verify-split-features" in contents
    assert "directional-robust-ensemble" in contents
    assert "ragtruth-attention-pattern-v1" in contents
    assert "--allow-legacy-artifacts" in contents
    for command in (" fit ", " calibrate ", " score ", " compare-scores "):
        assert command in contents
    assert contents.index(" score ") < contents.index(" compare-scores ")
    assert "y_token" not in contents
    assert "response_label" not in contents

    bash = shutil.which("bash")
    if bash:
        subprocess.run([bash, "-n", str(script)], check=True)


def test_directional_partial_pilot_shell_runs_end_to_end(tmp_path):
    project_root = Path(__file__).resolve().parents[1]
    script = project_root / "run_partial_directional_unsupervised_pilot.sh"
    bash = shutil.which("bash")
    if bash is None and os.name == "nt":
        candidate = Path("C:/Program Files/Git/bin/bash.exe")
        bash = str(candidate) if candidate.is_file() else None
    if bash is None:
        pytest.skip("bash is unavailable")

    def bash_path(path: Path) -> str:
        if os.name != "nt":
            return str(path)
        result = subprocess.run(
            [bash, "-lc", 'cygpath -u "$1"', "_", str(path)],
            check=True,
            capture_output=True,
            text=True,
        )
        return result.stdout.strip()

    pilot_dir = tmp_path / "partial-pilot"
    snapshot = pilot_dir / "frozen_input"
    pilot_dir.mkdir()
    _write_formal_cache_directory(snapshot)
    base_path = snapshot / "attention_formal.pt"
    base = torch.load(base_path, map_location="cpu", weights_only=True)
    base_path.unlink()
    for source_index in range(6):
        for label in (0, 1):
            index = 2 * source_index + label
            cache = dict(base)
            cache["source_id"] = f"source-{source_index}"
            cache["response_id"] = f"response-{index}"
            cache["token_ids"] = torch.as_tensor(base["token_ids"]).clone()
            cache["token_ids"][-1] += index
            cache["attention_diagonal"] = torch.as_tensor(
                base["attention_diagonal"]
            ).clone()
            cache["attention_diagonal"][..., 2:] += 0.005 * index
            cache["y_token"] = torch.zeros_like(base["y_token"])
            cache["y_token"][-1] = label
            torch.save(cache, snapshot / f"attention_{index:03d}.pt")

    partial_features = pilot_dir / "partial.features.pt"
    partial_index = pilot_dir / "partial.features.index.jsonl"
    assert (
        main(
            [
                "extract",
                "--input-dir",
                str(snapshot),
                "--kind",
                "cache",
                "--schema",
                "cache_enriched_v1",
                "--tau",
                "0.05",
                "--output",
                str(partial_features),
                "--index-output",
                str(partial_index),
                "--allow-legacy-artifacts",
            ]
        )
        == 0
    )

    output_dir = tmp_path / "directional-output"
    environment = os.environ.copy()
    environment.update(
        {
            "PYTHON_BIN": bash_path(Path(sys.executable)),
            "PILOT_DIR": bash_path(pilot_dir),
            "OUTPUT_DIR": bash_path(output_dir),
            "REFERENCE_SPLIT_SEED": "23",
        }
    )
    completed = subprocess.run(
        [bash, bash_path(script)],
        cwd=project_root,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr
    report = json.loads(
        (output_dir / "test.score_comparison.json").read_text(encoding="utf-8")
    )
    assert report["negative_count"] == report["positive_count"]
    assert set(report["components"]) == {
        "attention_dispersion",
        "grounding_balance",
        "concentration_locality",
    }
    assert (output_dir / "split_integrity.json").is_file()
    assert (output_dir / "detector.calibrated.pt").is_file()
