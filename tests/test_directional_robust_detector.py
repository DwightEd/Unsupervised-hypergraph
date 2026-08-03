from __future__ import annotations

import hashlib
import inspect
import json

import pytest
import torch

from unsupervised_feature_learning.artifacts import (
    load_detector_artifact,
    save_feature_artifact,
)
from unsupervised_feature_learning.cli import main
from unsupervised_feature_learning.detectors import (
    DirectionalRobustEnsembleDetector,
    detector_from_state,
)
from unsupervised_feature_learning.recipes import (
    RAGTRUTH_ATTENTION_PATTERN_V1,
    build_directional_detector,
)
from unsupervised_feature_learning.schemas import get_feature_schema


def _detector() -> DirectionalRobustEnsembleDetector:
    return DirectionalRobustEnsembleDetector(
        feature_indices=torch.tensor([0, 1, 2, 3]),
        directions=torch.tensor([-1.0, -1.0, 1.0, 1.0]),
        group_ids=torch.tensor([0, 0, 1, 1]),
        feature_names=("low-a", "low-b", "high-a", "high-b"),
        group_names=("dispersion", "grounding"),
        recipe_id="test-recipe-v1",
        eps=1e-5,
    )


def test_directional_detector_scores_only_the_declared_one_sided_pattern() -> None:
    reference = torch.tensor(
        [
            [-0.2, -0.1, -0.2, -0.1],
            [0.0, 0.1, 0.0, 0.1],
            [0.2, 0.3, 0.2, 0.3],
        ]
    )
    detector = _detector().fit(reference)

    opposite_pattern = torch.tensor([[1.0, 1.0, -1.0, -1.0]])
    declared_pattern = torch.tensor([[-1.0, -1.0, 1.0, 1.0]])
    scores = detector.score_samples(torch.cat([opposite_pattern, declared_pattern]))

    assert scores[0].item() == pytest.approx(0.0)
    assert scores[1].item() > 1.0
    components = detector.score_components(declared_pattern)
    assert tuple(components) == ("dispersion", "grounding")
    assert all(value.shape == (1,) for value in components.values())


def test_directional_detector_balances_groups_not_feature_counts() -> None:
    reference = torch.tensor(
        [
            [-1.0, -1.0, -1.0, -1.0],
            [0.0, 0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0, 1.0],
        ]
    )
    detector = DirectionalRobustEnsembleDetector(
        feature_indices=torch.tensor([0, 1, 2, 3]),
        directions=torch.ones(4),
        group_ids=torch.tensor([0, 0, 0, 1]),
        feature_names=("a", "b", "c", "d"),
        group_names=("many", "one"),
        recipe_id="group-balance-v1",
    ).fit(reference)

    components = detector.score_components(torch.tensor([[2.0, 2.0, 2.0, 2.0]]))
    assert components["many"].item() == pytest.approx(
        components["one"].item(), rel=1e-6
    )
    assert detector.score_samples(torch.tensor([[2.0, 2.0, 2.0, 2.0]])).item() == (
        pytest.approx(components["many"].item(), rel=1e-6)
    )


def test_directional_detector_round_trips_without_a_label_argument() -> None:
    reference = torch.tensor(
        [
            [-0.2, -0.1, -0.2, -0.1],
            [0.0, 0.1, 0.0, 0.1],
            [0.2, 0.3, 0.2, 0.3],
        ]
    )
    detector = _detector().fit(reference)
    restored = detector_from_state(detector.detector_type, detector.state_dict())
    held_out = torch.tensor([[-0.5, -0.4, 0.5, 0.4]])

    assert "y" not in inspect.signature(detector.fit).parameters
    assert torch.equal(
        detector.score_samples(held_out), restored.score_samples(held_out)
    )
    with pytest.raises(TypeError):
        detector.fit(reference, torch.tensor([0, 1, 0]))

    invalid_state = detector.state_dict()
    invalid_state["feature_names"] = [1, "1", "high-a", "high-b"]
    with pytest.raises(ValueError, match="feature_names"):
        detector_from_state(detector.detector_type, invalid_state)

    invalid_state = detector.state_dict()
    invalid_state["input_dimension"] = 4.5
    with pytest.raises(ValueError, match="input dimension"):
        detector_from_state(detector.detector_type, invalid_state)


def test_ragtruth_recipe_is_cache_bound_group_balanced_and_excludes_counts() -> None:
    schema = get_feature_schema("cache_enriched_v1", tau=0.01)
    detector = build_directional_detector(
        schema,
        recipe_id=RAGTRUTH_ATTENTION_PATTERN_V1,
    )

    assert detector.group_names == (
        "attention_dispersion",
        "grounding_balance",
        "concentration_locality",
    )
    assert torch.bincount(detector.group_ids).tolist() == [4, 4, 4]
    assert not any(name.startswith("boundary.") for name in detector.feature_names)
    assert "topology.log1p_hyperedges" not in detector.feature_names
    assert "topology.incidences_per_hyperedge" not in detector.feature_names
    detector.fit(
        torch.stack(
            [
                torch.zeros(schema.dimension),
                torch.ones(schema.dimension),
            ]
        )
    )
    assert "label" not in repr(detector.state_dict()).lower()

    graph_schema = get_feature_schema("graph_depth6_v1")
    with pytest.raises(ValueError, match="cache_enriched_v1"):
        build_directional_detector(
            graph_schema,
            recipe_id=RAGTRUTH_ATTENTION_PATTERN_V1,
        )


def test_cli_fits_and_scores_directional_recipe_with_components(tmp_path) -> None:
    schema = get_feature_schema("cache_enriched_v1", tau=0.01)
    base = torch.linspace(0.1, 1.0, schema.dimension)
    values = torch.stack([base + 0.01 * index for index in range(5)])
    features = tmp_path / "features.pt"
    detector_path = tmp_path / "detector.pt"
    scores_path = tmp_path / "scores.jsonl"
    save_feature_artifact(
        features,
        values=values,
        schema=schema,
        config={"kind": "cache", "tau": 0.01},
        extraction_contract={"mode": "legacy-explicit", "kind": "cache"},
        index_sha256=hashlib.sha256(b"index").hexdigest(),
        ordered_sample_sha256=hashlib.sha256(b"samples").hexdigest(),
    )

    assert (
        main(
            [
                "fit",
                "--features",
                str(features),
                "--detector",
                "directional-robust-ensemble",
                "--directional-recipe",
                RAGTRUTH_ATTENTION_PATTERN_V1,
                "--reference-assumption",
                "mostly-normal",
                "--output",
                str(detector_path),
            ]
        )
        == 0
    )
    artifact = load_detector_artifact(detector_path)
    assert artifact["detector_type"] == "directional-robust-ensemble"
    assert artifact["state"]["recipe_id"] == RAGTRUTH_ATTENTION_PATTERN_V1

    assert (
        main(
            [
                "score",
                "--detector",
                str(detector_path),
                "--features",
                str(features),
                "--output",
                str(scores_path),
            ]
        )
        == 0
    )
    rows = [
        json.loads(line)
        for line in scores_path.read_text(encoding="utf-8").splitlines()
    ]
    assert len(rows) == 5
    assert set(rows[0]["anomaly_components"]) == {
        "attention_dispersion",
        "grounding_balance",
        "concentration_locality",
    }
    assert all(row["anomaly_score"] >= 0.0 for row in rows)


def test_compare_scores_is_posthoc_and_reports_component_auc_and_ap(tmp_path) -> None:
    raw_dir = tmp_path / "held-out"
    raw_dir.mkdir()
    score_rows = []
    index_rows = []
    ordered_samples = []
    labels_and_scores = ((0, 0.1), (0, 0.2), (1, 0.8), (1, 0.9))
    for index, (label, score) in enumerate(labels_and_scores):
        path = raw_dir / f"sample_{index}.pt"
        torch.save(
            {
                "response_label": label,
                "source_id": f"source-{index}",
                "response_id": f"response-{index}",
            },
            path,
        )
        score_rows.append(
            {
                "row": index,
                "relative_path": path.name,
                "anomaly_score": score,
                "anomaly_components": {
                    "grounding_balance": score,
                    "attention_dispersion": 1.0 - score,
                },
            }
        )
        index_rows.append({"row": index, "relative_path": path.name})
        ordered_samples.append(
            {
                "relative_path": path.name,
                "file_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        )
    index_payload = "".join(
        json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n"
        for row in index_rows
    ).encode("utf-8")
    index_path = tmp_path / "features.index.jsonl"
    index_path.write_bytes(index_payload)
    schema = get_feature_schema("graph_depth6_v1")
    features_path = tmp_path / "features.pt"
    ordered_sample_digest = hashlib.sha256(
        json.dumps(
            ordered_samples,
            ensure_ascii=True,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    save_feature_artifact(
        features_path,
        values=torch.zeros((4, schema.dimension)),
        schema=schema,
        config={"kind": "graph"},
        extraction_contract={"mode": "legacy-explicit", "kind": "graph"},
        index_sha256=hashlib.sha256(index_payload).hexdigest(),
        ordered_sample_sha256=ordered_sample_digest,
    )
    scores_path = tmp_path / "scores.jsonl"
    scores_path.write_text(
        "".join(json.dumps(row) + "\n" for row in score_rows),
        encoding="utf-8",
    )
    output = tmp_path / "score-comparison.json"

    assert (
        main(
            [
                "compare-scores",
                "--scores",
                str(scores_path),
                "--features",
                str(features_path),
                "--index",
                str(index_path),
                "--input-dir",
                str(raw_dir),
                "--label-semantics",
                "hallucination",
                "--output",
                str(output),
            ]
        )
        == 0
    )
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["label_use"] == "evaluation_only"
    assert report["overall"]["auroc"] == pytest.approx(1.0)
    assert report["overall"]["average_precision"] == pytest.approx(1.0)
    assert report["components"]["grounding_balance"]["auroc"] == pytest.approx(
        1.0
    )
    assert report["components"]["attention_dispersion"]["auroc"] == pytest.approx(
        0.0
    )

    torch.save({"response_label": 0}, raw_dir / "sample_0.pt")
    with pytest.raises(ValueError, match="content does not match"):
        main(
            [
                "compare-scores",
                "--scores",
                str(scores_path),
                "--features",
                str(features_path),
                "--index",
                str(index_path),
                "--input-dir",
                str(raw_dir),
                "--label-semantics",
                "hallucination",
                "--output",
                str(output),
            ]
        )
