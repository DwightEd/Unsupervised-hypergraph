import subprocess
import sys
import random
from pathlib import Path

import pytest
import torch
from torch import nn

from train_unsupervised_hypergraph import (
    build_prediction,
    estimate_reference_distribution,
    fit_model,
    fit_normalization_stats,
    load_graph,
    normalize_graph,
    require_compatible_extraction_manifests,
    split_files,
)
from unsupervised_hypergraph import (
    HyperCHARMEmbeddingAdapter,
    compute_unsupervised_objective,
)


class _Layer(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.linear = nn.Linear(hidden_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, hidden, _graph):
        return self.norm(hidden + torch.relu(self.linear(hidden)))


class _Model(nn.Module):
    def __init__(self, node_dim=4, hidden_dim=8):
        super().__init__()
        self.in_proj = nn.Linear(node_dim, hidden_dim)
        self.layers = nn.ModuleList([_Layer(hidden_dim)])
        self.pred = nn.Sequential(nn.Linear(hidden_dim, 1))
        self.forward_calls = 0

    def forward(self, graph):
        self.forward_calls += 1
        hidden = torch.relu(self.in_proj(graph.x))
        for layer in self.layers:
            hidden = layer(hidden, graph)
        return self.pred(hidden).flatten()


def _graph(*, labels=True):
    value = {
        "x": torch.tensor(
            [
                [0.1, 0.2, 0.3, 0.4],
                [0.2, 0.3, 0.4, 0.5],
                [0.8, 0.7, 0.6, 0.5],
                [0.9, 0.8, 0.7, 0.6],
            ]
        ),
        "he_incidence_index": torch.tensor(
            [[0, 1, 2, 1, 2, 3], [0, 0, 0, 1, 1, 1]],
            dtype=torch.long,
        ),
        "he_attr": torch.tensor([[0.2, 0.4, 0.0], [0.3, 0.5, 1.0]]),
        "he_mark": torch.tensor([[1.0, 0.0], [0.0, 1.0]]),
        "he_member_counts": torch.tensor([3.0, 3.0]),
        "response_idx": 2,
    }
    if labels:
        value["y_token"] = torch.tensor([0.0, 0.0, 1.0, 0.0])
        value["response_label"] = 1
        value["quality"] = "bad"
    return value


def _save_graphs(tmp_path: Path, count: int) -> list[Path]:
    paths = []
    for index in range(count):
        graph = _graph()
        graph["x"] = graph["x"] + index * 0.01
        path = tmp_path / f"sample_{index}.pt"
        torch.save(graph, path)
        paths.append(path)
    return paths


def test_production_pipeline_does_not_import_torch_geometric():
    project_dir = Path(__file__).resolve().parents[1]
    probe = r"""
import importlib.abc
import sys


class RejectTorchGeometric(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "torch_geometric" or fullname.startswith("torch_geometric."):
            raise AssertionError(
                f"formal production path imported forbidden dependency: {fullname}"
            )
        return None


sys.meta_path.insert(0, RejectTorchGeometric())

import get_response_attention
import validate_ragtruth_hypergraphs
import train_unsupervised_hypergraph
import evaluate_unsupervised_predictions
import torch

model = train_unsupervised_hypergraph.build_original_hypercharm(
    node_dim=4,
    hyperedge_dim=3,
    hidden_dim=8,
    num_layers=1,
    dropout=0.0,
    residual_mp=True,
)
graph = type("Graph", (), {})()
graph.x = torch.randn(4, 4)
graph.he_index = torch.tensor(
    [[0, 1, 2, 1, 2, 3], [0, 0, 0, 1, 1, 1]],
    dtype=torch.long,
)
graph.he_attr = torch.randn(2, 3)
graph.he_mark = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
graph.he_count = torch.tensor([3.0, 3.0])

logits = model(graph)
assert logits.shape == (4,)
assert torch.isfinite(logits).all()
"""
    completed = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=project_dir,
        text=True,
        capture_output=True,
        check=False,
    )

    assert completed.returncode == 0, (
        f"stdout:\n{completed.stdout}\nstderr:\n{completed.stderr}"
    )


def test_global_normalization_stays_finite_and_removes_labels(tmp_path):
    path = tmp_path / "sample.pt"
    graph = _graph()
    graph["x"] = torch.ones(4, 4)
    graph["he_attr"] = torch.ones(2, 3)
    torch.save(graph, path)
    stats = fit_normalization_stats([path])

    normalized = normalize_graph(graph, stats)

    assert torch.isfinite(normalized["x"]).all()
    assert torch.isfinite(normalized["he_attr"]).all()
    assert "y_token" not in normalized
    assert "response_label" not in normalized
    assert "quality" not in normalized


def test_three_way_split_is_deterministic_and_label_free():
    files = [Path(f"sample_{index}.pt") for index in range(10)]

    split_a = split_files(
        files,
        val_ratio=0.2,
        calibration_ratio=0.2,
        seed=17,
    )
    split_b = split_files(
        files,
        val_ratio=0.2,
        calibration_ratio=0.2,
        seed=17,
    )

    assert split_a == split_b
    fit, validation, calibration = split_a
    assert len(fit) == 6
    assert len(validation) == 2
    assert len(calibration) == 2
    assert not (set(fit) & set(validation))
    assert not (set(fit) & set(calibration))
    assert not (set(validation) & set(calibration))


def test_train_test_extraction_specs_must_match_except_for_split():
    shared = {
        "builder_schema": "schema",
        "model_files_sha256": {"model.safetensors": "a" * 64},
        "dataset_files_sha256": {"response.jsonl": "b" * 64},
        "tau": 0.01,
        "num_hidden_layers": 32,
        "num_attention_heads": 32,
    }
    train_manifest = {"extraction_spec": {**shared, "split": "train"}}
    test_manifest = {"extraction_spec": {**shared, "split": "test"}}

    require_compatible_extraction_manifests(
        train_manifest,
        test_manifest,
    )

    test_manifest["extraction_spec"]["tau"] = 0.05
    with pytest.raises(RuntimeError, match="tau"):
        require_compatible_extraction_manifests(
            train_manifest,
            test_manifest,
        )


def test_prediction_keeps_response_decision_separate_from_token_decisions(tmp_path):
    paths = _save_graphs(tmp_path, 2)
    stats = fit_normalization_stats(paths)
    model = _Model()
    adapter = HyperCHARMEmbeddingAdapter(model)
    reference = estimate_reference_distribution(
        adapter,
        paths,
        stats,
        max_tokens=100,
        seed=4,
        epsilon=1e-2,
    )
    graph = load_graph(paths[0], stats)

    prediction = build_prediction(
        adapter,
        graph,
        reference,
        sample_name="sample.pt",
        node_threshold=-1.0,
        response_threshold=1e12,
        response_mode="max",
        top_k=3,
        min_segment_length=2,
    )

    assert prediction["sample"] == "sample.pt"
    assert prediction["anomalous_node_indices"] == [2, 3]
    assert prediction["segments"][0]["start"] == 2
    assert prediction["segments"][0]["end"] == 3
    assert len(prediction["hyperedge_scores"]) == 2
    assert prediction["has_anomalous_node"] is True
    assert prediction["is_anomalous_response"] is False
    adapter.close()


def test_fit_model_runs_one_label_free_training_epoch(tmp_path):
    paths = _save_graphs(tmp_path, 3)
    fit_files, val_files, _ = split_files(
        paths,
        val_ratio=1 / 3,
        calibration_ratio=0.0,
        seed=3,
    )
    stats = fit_normalization_stats(fit_files)
    model = _Model()
    for parameter in model.pred.parameters():
        parameter.requires_grad_(False)
    adapter = HyperCHARMEmbeddingAdapter(model)
    reference = estimate_reference_distribution(
        adapter,
        fit_files,
        stats,
        max_tokens=100,
        seed=3,
        epsilon=1e-2,
    )
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=1e-3,
    )

    history = fit_model(
        adapter,
        fit_files,
        val_files,
        stats,
        reference,
        optimizer,
        epochs=1,
        patience=1,
        contamination=0.1,
        corruption_ratio=0.5,
        feature_noise_scale=0.1,
        incidence_swap_ratio=0.5,
        ranking_margin=1.0,
        variance_floor=0.1,
        seed=13,
    )

    assert len(history) == 1
    assert history[0]["train_loss"] >= 0.0
    assert history[0]["val_loss"] >= 0.0
    assert history[0]["train_ranking"] >= 0.0
    adapter.close()


def test_fit_model_batches_forwards_and_weights_history_by_graph(tmp_path):
    paths = _save_graphs(tmp_path, 3)
    stats = fit_normalization_stats(paths)
    torch.manual_seed(29)
    model = _Model()
    for parameter in model.pred.parameters():
        parameter.requires_grad_(False)
    adapter = HyperCHARMEmbeddingAdapter(model)
    reference = estimate_reference_distribution(
        adapter,
        paths,
        stats,
        max_tokens=100,
        seed=5,
        epsilon=1e-2,
    )
    seed = 17
    ordered = list(paths)
    random.Random(seed).shuffle(ordered)
    expected_components = {
        name: []
        for name in ("total", "core", "ranking", "consistency", "variance")
    }
    adapter.train()
    with torch.no_grad():
        for index, path in enumerate(ordered):
            loss = compute_unsupervised_objective(
                adapter,
                load_graph(path, stats),
                reference,
                contamination=0.1,
                corruption_ratio=0.5,
                feature_noise_scale=0.1,
                incidence_swap_ratio=0.5,
                ranking_margin=1.0,
                variance_floor=0.1,
                generator=torch.Generator().manual_seed(
                    seed + 100_000 + index
                ),
            )
            for name in expected_components:
                expected_components[name].append(float(getattr(loss, name)))

    model.forward_calls = 0
    optimizer = torch.optim.SGD(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=0.0,
    )
    history = fit_model(
        adapter,
        paths,
        [],
        stats,
        reference,
        optimizer,
        epochs=1,
        patience=1,
        contamination=0.1,
        corruption_ratio=0.5,
        feature_noise_scale=0.1,
        incidence_swap_ratio=0.5,
        ranking_margin=1.0,
        variance_floor=0.1,
        seed=seed,
        batch_size=3,
        max_batch_incidences=12,
    )

    # Three six-incidence graphs are greedily grouped as [2, 1], and each
    # disjoint batch requires one clean plus one corrupted forward.
    assert model.forward_calls == 4
    assert history[0]["train_loss"] == pytest.approx(
        sum(expected_components["total"]) / 3,
        rel=1e-6,
        abs=1e-6,
    )
    for name in ("core", "ranking", "consistency", "variance"):
        assert history[0][f"train_{name}"] == pytest.approx(
            sum(expected_components[name]) / 3,
            rel=1e-6,
            abs=1e-6,
        )
    adapter.close()


def test_training_cli_exposes_disjoint_batch_controls():
    project_dir = Path(__file__).resolve().parents[1]
    completed = subprocess.run(
        [sys.executable, "train_unsupervised_hypergraph.py", "--help"],
        cwd=project_dir,
        text=True,
        capture_output=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    assert "--batch-size" in completed.stdout
    assert "--max-batch-incidences" in completed.stdout
