import json
from pathlib import Path

import pytest
import torch

from hypergraph_ssl.data import (
    FORBIDDEN_TRAINING_KEYS,
    build_label_free_graph,
    prepare_partial_cache,
)


def _cache(*, response_id: str = "r0", source_id: str = "s0") -> dict:
    # 1 layer x 2 heads x 2 response tokens = 4 CSR rows.
    # Rows select history as follows:
    # h0,t2 -> prompt 0/1; h0,t3 -> prompt 1 + response 2
    # h1,t2 -> prompt 0;   h1,t3 -> response 2
    diagonal = torch.tensor(
        [[[0.10, 0.20, 0.30, 0.40], [0.11, 0.21, 0.31, 0.41]]],
        dtype=torch.float32,
    )
    return {
        "attention_cache_schema": "ragtruth-response-attention-cache-v1",
        "attention_cache_fingerprint": "f" * 64,
        "cache_dtype": "torch.float32",
        "source_id": source_id,
        "response_id": response_id,
        "split": "train",
        "task_type": "Summary",
        "generator_model": "toy",
        "quality": "good",
        "input_policy": "toy",
        "was_truncated": False,
        "token_ids": torch.tensor([10, 11, 12, 13]),
        "y_token": torch.tensor([0.0, 0.0, 1.0, 0.0]),
        "response_idx": 2,
        "num_attention_layers": 1,
        "num_attention_heads": 2,
        "attention_diagonal": diagonal,
        "response_row_ptr": torch.tensor([0, 2, 4, 5, 6]),
        "response_column_indices": torch.tensor([0, 1, 1, 2, 0, 2]),
        "response_values": torch.tensor(
            [0.20, 0.10, 0.15, 0.25, 0.30, 0.35],
            dtype=torch.float32,
        ),
        "attention_floor": 0.01,
    }


def _write_cache(directory: Path, index: int, source_id: str) -> None:
    torch.save(
        _cache(response_id=f"response-{index}", source_id=source_id),
        directory / f"attention_{index:03d}.pt",
    )


def test_build_label_free_graph_preserves_raw_weighted_hypergraph():
    graph, evaluation = build_label_free_graph(_cache(), tau=0.01)

    assert graph["node_attention"].shape == (4, 2)
    assert graph["incidence_index"].shape == (2, 10)
    assert graph["incidence_weight"].tolist() == pytest.approx(
        [0.20, 0.10, 0.30, 0.15, 0.25, 0.40, 0.30, 0.31, 0.35, 0.41]
    )
    assert graph["edge_layer"].tolist() == [0, 0, 0, 0]
    assert graph["edge_head"].tolist() == [0, 0, 1, 1]
    assert graph["edge_center"].tolist() == [2, 3, 2, 3]
    assert graph["token_self_reliance"].tolist() == pytest.approx([0.0, 0.8])
    assert graph["response_self_reliance"] == pytest.approx(0.6 / 1.35)
    assert evaluation["response_label"] == 1
    assert evaluation["response_token_labels"] == [1, 0]
    assert not (set(graph) & FORBIDDEN_TRAINING_KEYS)


def test_build_label_free_graph_rejects_tau_below_cache_floor():
    with pytest.raises(ValueError, match="below cached attention floor"):
        build_label_free_graph(_cache(), tau=0.005)


def test_prepared_node_attention_preserves_compact_cache_dtype():
    cache = _cache()
    cache["attention_diagonal"] = cache["attention_diagonal"].to(torch.float16)
    cache["response_values"] = cache["response_values"].to(torch.float16)
    cache["cache_dtype"] = "torch.float16"

    graph, _ = build_label_free_graph(cache, tau=0.01)

    assert graph["node_attention"].dtype == torch.float16


def test_prepare_partial_cache_separates_labels_and_source_groups(tmp_path):
    cache_dir = tmp_path / "cache"
    output_dir = tmp_path / "prepared"
    cache_dir.mkdir()
    for index in range(15):
        _write_cache(cache_dir, index, source_id=f"source-{index // 3}")

    progress = []
    report = prepare_partial_cache(
        cache_dir,
        output_dir,
        tau=0.01,
        validation_fraction=0.2,
        test_fraction=0.2,
        seed=17,
        on_sample=lambda current, total: progress.append((current, total)),
    )

    assert report["sample_counts"] == {"train": 9, "validation": 3, "test": 3}
    assert progress[-1] == (15, 15)
    index_rows = [
        json.loads(line)
        for line in (output_dir / "index.jsonl").read_text().splitlines()
    ]
    label_rows = [
        json.loads(line)
        for line in (output_dir / "evaluation_labels.jsonl").read_text().splitlines()
    ]
    assert len(index_rows) == len(label_rows) == 15
    source_partitions: dict[str, set[str]] = {}
    for row in index_rows:
        source_partitions.setdefault(row["source_id"], set()).add(row["partition"])
        graph = torch.load(output_dir / row["graph_path"], weights_only=True)
        assert not (set(graph) & FORBIDDEN_TRAINING_KEYS)
    assert all(len(partitions) == 1 for partitions in source_partitions.values())
    assert "response_label" not in index_rows[0]
    assert "response_token_labels" not in index_rows[0]
    assert "response_label" in label_rows[0]
    assert report["source_overlap"] == {
        "train_validation": 0,
        "train_test": 0,
        "validation_test": 0,
    }
