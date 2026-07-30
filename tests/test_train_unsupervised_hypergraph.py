from pathlib import Path

import torch

from train_unsupervised_hypergraph import (
    build_prediction,
    fit_model,
    normalize_graph,
    split_files,
)
from unsupervised_hypergraph import UnsupervisedHypergraphDetector


def test_normalization_stays_finite_for_constant_features():
    graph = {
        "x": torch.ones(3, 4),
        "he_attr": torch.ones(1, 3),
        "y_token": torch.tensor([0.0, 1.0, 0.0]),
    }

    normalized = normalize_graph(graph)

    assert torch.isfinite(normalized["x"]).all()
    assert torch.isfinite(normalized["he_attr"]).all()
    assert torch.equal(normalized["y_token"], graph["y_token"])


def test_random_split_is_deterministic_and_label_free():
    files = [Path(f"sample_{index}.pt") for index in range(10)]

    train_a, val_a = split_files(files, val_ratio=0.2, seed=17)
    train_b, val_b = split_files(files, val_ratio=0.2, seed=17)

    assert train_a == train_b
    assert val_a == val_b
    assert len(train_a) == 8
    assert len(val_a) == 2
    assert set(train_a).isdisjoint(val_a)


def test_prediction_contains_all_supported_anomaly_granularities():
    graph = {
        "x": torch.randn(4, 4),
        "he_incidence_index": torch.tensor(
            [[0, 1, 2, 1, 2, 3], [0, 0, 0, 1, 1, 1]],
            dtype=torch.long,
        ),
        "he_attr": torch.randn(2, 3),
        "he_mark": torch.tensor([[1.0, 0.0], [0.0, 1.0]]),
        "he_member_counts": torch.tensor([3.0, 3.0]),
        "response_idx": 2,
    }
    model = UnsupervisedHypergraphDetector(
        node_dim=4,
        hyperedge_attr_dim=3,
        hyperedge_mark_dim=2,
        hidden_dim=8,
        num_layers=1,
    )

    prediction = build_prediction(
        model,
        graph,
        sample_name="sample.pt",
        node_threshold=-1.0,
        response_threshold=-1.0,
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
    assert prediction["is_anomalous_response"] is True


def test_fit_model_runs_one_label_free_training_epoch(tmp_path):
    graph = {
        "x": torch.randn(4, 4),
        "he_incidence_index": torch.tensor(
            [[0, 1, 2, 1, 2, 3], [0, 0, 0, 1, 1, 1]],
            dtype=torch.long,
        ),
        "he_attr": torch.rand(2, 3),
        "he_mark": torch.tensor([[1.0, 0.0], [0.0, 1.0]]),
        "he_member_counts": torch.tensor([3.0, 3.0]),
        "response_idx": 2,
        "y_token": torch.tensor([0.0, 0.0, 1.0, 1.0]),
    }
    first = tmp_path / "first.pt"
    second = tmp_path / "second.pt"
    torch.save(graph, first)
    torch.save(graph, second)
    model = UnsupervisedHypergraphDetector(
        node_dim=4,
        hyperedge_attr_dim=3,
        hyperedge_mark_dim=2,
        hidden_dim=8,
        num_layers=1,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    history = fit_model(
        model,
        [first],
        [second],
        optimizer,
        epochs=1,
        patience=1,
        node_mask_ratio=0.5,
        hyperedge_mask_ratio=0.5,
        seed=13,
    )

    assert len(history) == 1
    assert history[0]["train_loss"] >= 0.0
    assert history[0]["val_loss"] >= 0.0
