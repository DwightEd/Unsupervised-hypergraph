import pytest
import torch

from train_hypergraph import HyperCharm, HyperCHARM
from train_unsupervised_hypergraph import (
    NormalizationStats,
    build_original_hypercharm,
    freeze_prediction_head,
    load_graph,
)
from evaluate_unsupervised_predictions import _verify_checkpoint_replay
from unsupervised_hypergraph import (
    HyperCHARMEmbeddingAdapter,
    compute_unsupervised_objective,
    prepare_graph,
    robust_reference_distribution,
    score_hypergraph,
)


def _graph():
    return {
        "x": torch.randn(6, 4),
        "he_incidence_index": torch.tensor(
            [[0, 2, 4, 1, 3, 5], [0, 0, 0, 1, 1, 1]],
            dtype=torch.long,
        ),
        "he_attr": torch.rand(2, 3),
        "he_mark": torch.tensor([[1.0, 0.0], [0.0, 1.0]]),
        "he_member_counts": torch.tensor([3.0, 3.0]),
        "response_idx": 2,
    }


def test_torch_native_layer_preserves_original_forward_and_state_schema():
    torch.manual_seed(19)
    layer = HyperCharm(
        node_dim=4,
        hedge_dim=3,
        hidden_dim=5,
        residual=False,
    )
    graph = _graph()
    x = graph["x"]
    incidence = graph["he_incidence_index"]
    hyperedge_attributes = graph["he_attr"]
    hyperedge_marks = graph["he_mark"]
    member_counts = graph["he_member_counts"]
    node_ids, hyperedge_ids = incidence

    node_to_edge = layer.node2edge(
        torch.cat([x[node_ids], hyperedge_marks[hyperedge_ids]], dim=-1)
    )
    aggregated_edges = torch.zeros(2, 5)
    aggregated_edges.index_add_(0, hyperedge_ids, node_to_edge)
    aggregated_edges = aggregated_edges / (member_counts.unsqueeze(-1) + 1e-6)
    incidence_messages = torch.relu(
        layer.edge2node(
            torch.cat(
                [
                    hyperedge_attributes[hyperedge_ids],
                    aggregated_edges[hyperedge_ids],
                ],
                dim=-1,
            )
        )
    )
    expected = torch.zeros_like(x)
    expected.index_add_(0, node_ids, incidence_messages)
    node_degrees = (
        torch.bincount(node_ids, minlength=x.size(0))
        .float()
        .unsqueeze(-1)
    )
    expected = layer.ln_out(expected / (node_degrees + 1e-6))

    actual = layer(
        x,
        incidence,
        hyperedge_attributes,
        hyperedge_marks,
        member_counts,
    )

    torch.testing.assert_close(actual, expected)
    layer.residual = True
    torch.testing.assert_close(
        layer(
            x,
            incidence,
            hyperedge_attributes,
            hyperedge_marks,
            member_counts,
        ),
        x + expected,
    )

    model = HyperCHARM(
        4,
        3,
        {
            "hidden_dim": 8,
            "gnn_layers": 1,
            "residual_mp": True,
            "dropout": 0.25,
        },
    )
    expected_shapes = {
        "in_proj.weight": (8, 4),
        "in_proj.bias": (8,),
        "layers.0.node2edge.0.weight": (8, 10),
        "layers.0.node2edge.0.bias": (8,),
        "layers.0.node2edge.1.weight": (8,),
        "layers.0.node2edge.1.bias": (8,),
        "layers.0.node2edge.3.weight": (8, 8),
        "layers.0.node2edge.3.bias": (8,),
        "layers.0.edge2node.0.weight": (8, 11),
        "layers.0.edge2node.0.bias": (8,),
        "layers.0.edge2node.1.weight": (8,),
        "layers.0.edge2node.1.bias": (8,),
        "layers.0.edge2node.3.weight": (8, 8),
        "layers.0.edge2node.3.bias": (8,),
        "layers.0.ln_out.weight": (8,),
        "layers.0.ln_out.bias": (8,),
        "pred.0.weight": (8, 8),
        "pred.0.bias": (8,),
        "pred.1.weight": (8,),
        "pred.1.bias": (8,),
        "pred.4.weight": (1, 8),
        "pred.4.bias": (1,),
    }
    assert {
        name: tuple(value.shape)
        for name, value in model.state_dict().items()
    } == expected_shapes


def test_unsupervised_path_reuses_original_model_and_only_replaces_objective():
    torch.manual_seed(3)
    model = build_original_hypercharm(
        4,
        3,
        hidden_dim=8,
        num_layers=1,
        dropout=0.25,
        residual_mp=True,
    )
    assert type(model) is HyperCHARM
    original_state_keys = set(model.state_dict())
    freeze_prediction_head(model)
    adapter = HyperCHARMEmbeddingAdapter(model)
    data = prepare_graph(adapter, _graph())
    model.eval()

    logits_before = model(data).detach().clone()
    with torch.no_grad():
        embeddings = adapter(data)
    logits_after = model(data).detach().clone()
    reference = robust_reference_distribution(
        embeddings[data.response_idx :],
        epsilon=1e-2,
    )
    losses = compute_unsupervised_objective(
        adapter,
        data,
        reference,
        corruption_ratio=0.5,
        generator=torch.Generator().manual_seed(5),
    )
    losses.total.backward()

    assert set(model.state_dict()) == original_state_keys
    assert torch.equal(logits_before, logits_after)
    assert any(
        parameter.grad is not None
        for name, parameter in model.named_parameters()
        if not name.startswith("pred.")
    )
    assert all(parameter.grad is None for parameter in model.pred.parameters())
    adapter.close()


def test_checkpoint_replay_reconstructs_original_hypercharm_scores(tmp_path):
    torch.manual_seed(11)
    graph_path = tmp_path / "sample.pt"
    torch.save(_graph(), graph_path)
    normalization = NormalizationStats(
        node_mean=torch.zeros(4),
        node_scale=torch.ones(4),
        hyperedge_mean=torch.zeros(3),
        hyperedge_scale=torch.ones(3),
    )
    model = build_original_hypercharm(
        4,
        3,
        hidden_dim=8,
        num_layers=1,
        dropout=0.25,
        residual_mp=True,
    )
    freeze_prediction_head(model)
    adapter = HyperCHARMEmbeddingAdapter(model)
    normalized_graph = load_graph(graph_path, normalization)
    data = prepare_graph(adapter, normalized_graph)
    model.eval()
    with torch.no_grad():
        embeddings = adapter(data)
    reference = robust_reference_distribution(
        embeddings[data.response_idx :],
        epsilon=1e-2,
    )
    scores = score_hypergraph(
        adapter,
        normalized_graph,
        reference,
        response_mode="topk_mean",
        top_k=3,
    )
    adapter.close()

    config = {
        "normalization": normalization.as_dict(),
        "model_class": "train_hypergraph.HyperCHARM",
        "device": "cpu",
        "node_dim": 4,
        "hyperedge_attr_dim": 3,
        "hidden_dim": 8,
        "num_layers": 1,
        "dropout": 0.25,
        "residual_mp": True,
        "response_mode": "topk_mean",
        "top_k": 3,
    }
    checkpoint_path = tmp_path / "model.pt"
    torch.save(
        {
            "model_state": model.state_dict(),
            "reference_center": reference.center,
            "reference_scale": reference.scale,
            "normalization": {
                "node_mean": normalization.node_mean,
                "node_scale": normalization.node_scale,
                "hyperedge_mean": normalization.hyperedge_mean,
                "hyperedge_scale": normalization.hyperedge_scale,
            },
            "config": config,
        },
        checkpoint_path,
    )
    predictions = {
        graph_path.name: {
            "node_scores": scores.node.tolist(),
            "hyperedge_scores": scores.hyperedge.tolist(),
            "response_score": scores.response,
        }
    }

    report, replayed = _verify_checkpoint_replay(
        checkpoint_path=checkpoint_path,
        config=config,
        graph_paths={graph_path.name: graph_path},
        predictions=predictions,
    )

    assert report["status"] == "pass"
    assert report["metrics_score_source"] == "checkpoint_replay"
    assert report["samples_replayed"] == 1
    assert replayed[graph_path.name]["node_scores"] == pytest.approx(
        predictions[graph_path.name]["node_scores"],
    )
