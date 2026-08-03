import json
from pathlib import Path

import torch

from hypergraph_ssl.artifacts import load_encoder_checkpoint, save_encoder_checkpoint
from hypergraph_ssl.embedding import extract_embedding_set
from hypergraph_ssl.model import WeightedHypergraphEncoder
from hypergraph_ssl.pipeline import fit_mixture_bundle, score_embedding_set
from hypergraph_ssl.store import PreparedGraphStore
from hypergraph_ssl.training import TrainingConfig, TrainingResult


def _graph(index: int) -> dict:
    offset = 0.0 if index < 3 else 0.2
    return {
        "schema": "attention-hypergraph-ssl-v1",
        "source_id": f"s{index}",
        "response_id": f"r{index}",
        "tau": 0.01,
        "cache_floor": 0.01,
        "num_layers": 1,
        "num_heads": 2,
        "response_idx": 2,
        "node_attention": torch.tensor([[0.1, 0.2], [0.2, 0.3], [0.3, 0.4], [0.4, 0.5]])
        + offset,
        "incidence_index": torch.tensor(
            [[0, 1, 2, 1, 2, 3], [0, 0, 0, 1, 1, 1]],
            dtype=torch.long,
        ),
        "incidence_weight": torch.tensor([0.2, 0.1, 0.3, 0.15, 0.25, 0.4]),
        "edge_layer": torch.tensor([0, 0]),
        "edge_head": torch.tensor([0, 1]),
        "edge_center": torch.tensor([2, 3]),
        "token_self_reliance": torch.tensor([0.1, 0.2]) + (0.6 if index >= 3 else 0),
        "response_self_reliance": 0.15 if index < 3 else 0.85,
    }


def _store(tmp_path: Path) -> PreparedGraphStore:
    tmp_path.mkdir()
    graph_dir = tmp_path / "graphs"
    graph_dir.mkdir()
    partitions = ["train"] * 6 + ["validation"] * 2 + ["test"] * 2
    rows = []
    for index, partition in enumerate(partitions):
        graph = _graph(index)
        path = graph_dir / f"g{index}.pt"
        torch.save(graph, path)
        rows.append(
            {
                "response_id": graph["response_id"],
                "source_id": graph["source_id"],
                "partition": partition,
                "graph_path": f"graphs/{path.name}",
                "nodes": 4,
                "hyperedges": 2,
                "incidences": 6,
            }
        )
    (tmp_path / "index.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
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


def _model() -> WeightedHypergraphEncoder:
    return WeightedHypergraphEncoder(
        node_input_dim=2,
        attention_layers=1,
        attention_heads=2,
        hidden_dim=12,
        embedding_dim=4,
        message_passing_steps=1,
        dropout=0.0,
    )


def test_checkpoint_round_trip_preserves_encoder_outputs(tmp_path):
    torch.manual_seed(7)
    store = _store(tmp_path / "prepared")
    model = _model()
    before = extract_embedding_set(
        model,
        store,
        partition="test",
        device=torch.device("cpu"),
        batch_size=2,
        max_batch_incidences=20,
    )
    checkpoint = tmp_path / "encoder.pt"
    save_encoder_checkpoint(
        checkpoint,
        model,
        TrainingResult(history=[], best_epoch=0, best_validation_loss=0.0),
        TrainingConfig(epochs=1, patience=1),
        prepared_manifest=store.manifest,
    )
    restored, artifact = load_encoder_checkpoint(checkpoint, device=torch.device("cpu"))
    after = extract_embedding_set(
        restored,
        store,
        partition="test",
        device=torch.device("cpu"),
        batch_size=2,
        max_batch_incidences=20,
    )

    assert artifact["schema"] == "hypergraph-ssl-encoder-checkpoint-v2"
    assert torch.equal(before.response, after.response)
    assert torch.equal(before.token, after.token)


def test_embedding_mixture_pipeline_outputs_response_and_token_scores(tmp_path):
    torch.manual_seed(13)
    store = _store(tmp_path / "prepared")
    model = _model()
    train = extract_embedding_set(
        model,
        store,
        partition="train",
        device=torch.device("cpu"),
        batch_size=3,
        max_batch_incidences=30,
    )
    test = extract_embedding_set(
        model,
        store,
        partition="test",
        device=torch.device("cpu"),
        batch_size=2,
        max_batch_incidences=20,
    )

    mixture = fit_mixture_bundle(train, seed=17, n_init=2)
    predictions = score_embedding_set(mixture, test)

    assert len(predictions) == 2
    assert all(len(row["token_scores"]) == 2 for row in predictions)
    assert all(0 <= row["response_score"] <= 1 for row in predictions)
    assert abs(sum(mixture["response"]["weights"]) - 1.0) < 1e-12
    assert mixture["response"]["orientation_margin"] >= 0
    assert mixture["token"]["orientation_margin"] >= 0
