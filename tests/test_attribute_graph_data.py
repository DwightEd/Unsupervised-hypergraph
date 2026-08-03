from __future__ import annotations

import torch

from attribute_graph.data import (
    FORBIDDEN_GRAPH_KEYS,
    NODE_ATTRIBUTE_NAMES,
    build_label_free_attribute_graph,
)
from attribute_graph.features import assemble_node_features
from attribute_graph.store import PreparedAttributeGraphStore, prepare_partial_cache


def attention_cache() -> dict:
    return {
        "source_id": "source-1",
        "response_id": "response-1",
        "task_type": "QA",
        "generator_model": "generator",
        "cache_dtype": "torch.float32",
        "token_ids": torch.tensor([10, 11, 12, 13, 14]),
        "y_token": torch.tensor([0.0, 0.0, 0.0, 1.0, 0.0]),
        "response_idx": 2,
        "num_attention_layers": 1,
        "num_attention_heads": 2,
        "attention_diagonal": torch.tensor(
            [[[0.1, 0.1, 0.1, 0.1, 0.1], [0.1, 0.1, 0.1, 0.1, 0.1]]]
        ),
        "response_row_ptr": torch.tensor([0, 1, 2, 3, 4, 6, 8]),
        "response_column_indices": torch.tensor(
            [0, 2, 3, 1, 0, 2, 2, 3], dtype=torch.int32
        ),
        "response_values": torch.tensor(
            [0.3, 0.4, 0.5, 0.2, 0.1, 0.4, 0.1, 0.5]
        ),
        "attention_floor": 0.05,
    }


def test_builds_response_only_directed_attributed_multigraph():
    graph, labels = build_label_free_attribute_graph(attention_cache(), tau=0.05)

    assert graph["node_attributes"].shape == (3, len(NODE_ATTRIBUTE_NAMES))
    assert graph["edge_index"].tolist() == [[0, 0, 0, 1, 1], [1, 1, 2, 2, 2]]
    assert torch.allclose(
        graph["edge_weight"], torch.tensor([0.4, 0.4, 0.1, 0.5, 0.5])
    )
    assert graph["edge_layer"].tolist() == [0, 0, 0, 0, 0]
    assert graph["edge_head"].tolist() == [0, 1, 1, 0, 1]
    assert graph["edge_lag"].tolist() == [1, 1, 2, 1, 1]
    assert labels["response_token_labels"] == [0, 1, 0]


def test_training_graph_is_label_free_and_node_attributes_follow_priors():
    graph, _ = build_label_free_attribute_graph(attention_cache(), tau=0.05)

    assert not (set(graph) & FORBIDDEN_GRAPH_KEYS)
    attributes = graph["node_attributes"]
    prompt = NODE_ATTRIBUTE_NAMES.index("prompt_attention_mass_mean")
    response = NODE_ATTRIBUTE_NAMES.index("response_attention_mass_mean")
    active = NODE_ATTRIBUTE_NAMES.index("active_edge_fraction")
    members = NODE_ATTRIBUTE_NAMES.index("member_count_mean")
    locality = NODE_ATTRIBUTE_NAMES.index("response_lag_weighted_mean")
    concentration = NODE_ATTRIBUTE_NAMES.index("within_edge_concentration_mean")

    assert torch.allclose(attributes[:, prompt], torch.tensor([0.25, 0.05, 0.0]))
    assert torch.allclose(attributes[:, response], torch.tensor([0.0, 0.4, 0.55]))
    assert torch.allclose(attributes[:, active], torch.ones(3))
    assert torch.allclose(attributes[:, members], torch.tensor([1.0, 1.5, 1.5]))
    assert attributes[1, locality] < attributes[2, locality]
    assert attributes[1, concentration] < attributes[2, concentration]


def test_attribute_graph_features_add_past_and_future_messages():
    graph, _ = build_label_free_attribute_graph(attention_cache(), tau=0.05)
    base = torch.tensor([[1.0, 0.0], [0.0, 2.0], [3.0, 4.0]])

    attention_only = assemble_node_features(graph, base, variant="attention_only")
    attributed = assemble_node_features(graph, base, variant="attribute_graph")

    assert torch.equal(attention_only, base)
    self_part, past_part, future_part = attributed.chunk(3, dim=1)
    assert torch.equal(self_part, base)
    assert torch.allclose(past_part[0], torch.zeros(2))
    assert torch.allclose(past_part[1], base[0])
    assert torch.allclose(past_part[2], (0.1 * base[0] + base[1]) / 1.1)
    assert torch.allclose(future_part[0], (0.8 * base[1] + 0.1 * base[2]) / 0.9)
    assert torch.allclose(future_part[1], base[2])
    assert torch.allclose(future_part[2], torch.zeros(2))


def test_partial_prepare_streams_label_free_graphs_and_separate_labels(tmp_path):
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    for index in range(5):
        cache = attention_cache()
        cache["source_id"] = f"source-{index}"
        cache["response_id"] = f"response-{index}"
        torch.save(cache, cache_dir / f"attention_{index:02d}.pt")

    prepared_dir = tmp_path / "prepared"
    report = prepare_partial_cache(
        cache_dir,
        prepared_dir,
        tau=0.05,
        validation_fraction=0.2,
        test_fraction=0.2,
        seed=7,
    )
    store = PreparedAttributeGraphStore(prepared_dir)

    assert report["sample_counts"] == {"train": 3, "validation": 1, "test": 1}
    assert report["source_overlap"] == {
        "train_validation": 0,
        "train_test": 0,
        "validation_test": 0,
    }
    assert len(list(store.iter_partition("train"))) == 3
    assert "evaluation_labels.jsonl" not in {row.graph_path for row in store.rows}
    for graph in store.iter_partition("train"):
        assert not (set(graph) & FORBIDDEN_GRAPH_KEYS)
