import json
from pathlib import Path

import pytest
import torch

from hypergraph_ssl.model import WeightedHypergraphEncoder
from hypergraph_ssl.store import PreparedGraphStore
from hypergraph_ssl.training import TrainingConfig, fit_encoder, seed_everything


def _graph(index: int, incidences: int = 6) -> dict:
    base_incidence = torch.tensor(
        [[0, 1, 2, 1, 2, 3], [0, 0, 0, 1, 1, 1]],
        dtype=torch.long,
    )
    return {
        "schema": "attention-hypergraph-ssl-v1",
        "source_id": f"s{index}",
        "response_id": f"r{index}",
        "tau": 0.01,
        "cache_floor": 0.01,
        "num_layers": 1,
        "num_heads": 2,
        "response_idx": 2,
        "node_attention": torch.tensor(
            [[0.1, 0.2], [0.2, 0.3], [0.3, 0.4], [0.4, 0.5]]
        )
        + index * 0.01,
        "incidence_index": base_incidence[:, :incidences],
        "incidence_weight": torch.tensor([0.2, 0.1, 0.3, 0.15, 0.25, 0.4])[
            :incidences
        ],
        "edge_layer": torch.tensor([0, 0]),
        "edge_head": torch.tensor([0, 1]),
        "edge_center": torch.tensor([2, 3]),
        "token_self_reliance": torch.tensor([0.0, 0.6]),
        "response_self_reliance": 0.3 + index * 0.01,
    }


def _prepared_store(tmp_path: Path) -> PreparedGraphStore:
    graph_dir = tmp_path / "graphs"
    graph_dir.mkdir()
    partitions = ["train", "train", "validation", "test"]
    rows = []
    for index, partition in enumerate(partitions):
        path = graph_dir / f"g{index}.pt"
        torch.save(_graph(index), path)
        rows.append(
            {
                "response_id": f"r{index}",
                "source_id": f"s{index}",
                "partition": partition,
                "graph_path": f"graphs/g{index}.pt",
                "nodes": 4,
                "hyperedges": 2,
                "incidences": 6,
            }
        )
    (tmp_path / "index.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows),
        encoding="utf-8",
    )
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            {
                "schema": "attention-hypergraph-ssl-prepared-v1",
                "status": "complete",
                "num_layers": 1,
                "num_heads": 2,
                "tau": 0.01,
            }
        ),
        encoding="utf-8",
    )
    return PreparedGraphStore(tmp_path)


def test_store_exposes_only_requested_label_free_partition(tmp_path):
    store = _prepared_store(tmp_path)

    assert [row.response_id for row in store.rows("train")] == ["r0", "r1"]
    loaded = store.load(store.rows("test")[0])

    assert loaded["response_id"] == "r3"
    assert "y_token" not in loaded
    assert "response_label" not in loaded


def test_store_batches_by_graph_count_and_incidence_budget(tmp_path):
    store = _prepared_store(tmp_path)

    batches = list(
        store.iter_batches(
            "train",
            batch_size=8,
            max_batch_incidences=6,
            shuffle=False,
            seed=1,
        )
    )

    assert [[graph["response_id"] for graph in batch] for batch in batches] == [
        ["r0"],
        ["r1"],
    ]


def test_store_rejects_graph_layout_that_disagrees_with_manifest(tmp_path):
    store = _prepared_store(tmp_path)
    row = store.rows("train")[0]
    graph_path = tmp_path / row.graph_path
    graph = torch.load(graph_path, weights_only=True)
    graph["num_heads"] = 1
    torch.save(graph, graph_path)

    with pytest.raises(ValueError, match="layout disagrees"):
        store.load(row)


def test_fit_encoder_runs_label_free_epoch_and_restores_best_state(tmp_path):
    torch.manual_seed(5)
    store = _prepared_store(tmp_path)
    model = WeightedHypergraphEncoder(
        node_input_dim=2,
        attention_layers=1,
        attention_heads=2,
        hidden_dim=16,
        embedding_dim=8,
        message_passing_steps=1,
        dropout=0.0,
    )
    before = {name: value.detach().clone() for name, value in model.state_dict().items()}
    observed_epochs = []

    result = fit_encoder(
        model,
        store,
        device=torch.device("cpu"),
        config=TrainingConfig(
            epochs=1,
            patience=1,
            batch_size=2,
            max_batch_incidences=20,
            learning_rate=1e-3,
            mask_probability=0.5,
            consistency_weight=0.1,
            variance_weight=0.1,
            seed=7,
        ),
        on_epoch=observed_epochs.append,
    )

    assert len(result.history) == 1
    assert result.history[0]["train_total"] >= 0
    assert result.history[0]["validation_total"] >= 0
    assert result.best_epoch == 1
    assert observed_epochs == result.history
    assert any(
        not torch.equal(before[name], value)
        for name, value in model.state_dict().items()
    )


def test_singleton_microbatches_activate_queue_noncollapse_and_report_diagnostics(
    tmp_path,
):
    torch.manual_seed(23)
    store = _prepared_store(tmp_path)
    model = WeightedHypergraphEncoder(
        node_input_dim=2,
        attention_layers=1,
        attention_heads=2,
        hidden_dim=16,
        embedding_dim=8,
        message_passing_steps=1,
        dropout=0.0,
    )

    result = fit_encoder(
        model,
        store,
        device=torch.device("cpu"),
        config=TrainingConfig(
            epochs=1,
            patience=1,
            batch_size=4,
            max_batch_incidences=6,
            learning_rate=1e-3,
            mask_probability=0.5,
            consistency_weight=0.1,
            variance_weight=0.1,
            covariance_weight=0.1,
            variance_queue_size=8,
            seed=29,
        ),
    )

    metrics = result.history[0]
    assert metrics["train_singleton_batch_fraction"] == 1.0
    assert metrics["train_effective_batch_size"] == 1.0
    assert metrics["train_optimizer_steps"] == 2
    assert metrics["train_queue_reference_mean"] > 0
    assert metrics["train_variance"] > 0
    assert metrics["train_covariance"] > 0
    assert result.parameter_update_l2 > 0
    assert result.optimizer_steps == 2


def test_seed_is_applied_before_model_initialization():
    seed_everything(19, torch.device("cpu"))
    first = WeightedHypergraphEncoder(
        node_input_dim=2,
        attention_layers=1,
        attention_heads=2,
        hidden_dim=8,
        embedding_dim=4,
        message_passing_steps=1,
        dropout=0.0,
    )
    seed_everything(19, torch.device("cpu"))
    second = WeightedHypergraphEncoder(
        node_input_dim=2,
        attention_layers=1,
        attention_heads=2,
        hidden_dim=8,
        embedding_dim=4,
        message_passing_steps=1,
        dropout=0.0,
    )

    assert all(
        torch.equal(first.state_dict()[name], second.state_dict()[name])
        for name in first.state_dict()
    )
