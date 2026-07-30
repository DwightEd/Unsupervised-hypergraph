import copy

import torch

from unsupervised_hypergraph import (
    HypergraphOutput,
    UnsupervisedHypergraphDetector,
    compute_unsupervised_objective,
    score_hypergraph,
)


def _toy_hypergraph():
    return {
        "x": torch.tensor(
            [
                [1.0, 0.0, 0.2, 0.1],
                [0.8, 0.1, 0.3, 0.2],
                [0.1, 0.9, 0.2, 0.4],
                [0.0, 1.0, 0.1, 0.5],
            ]
        ),
        "he_incidence_index": torch.tensor(
            [
                [0, 1, 2, 1, 2, 3],
                [0, 0, 0, 1, 1, 1],
            ],
            dtype=torch.long,
        ),
        "he_attr": torch.tensor(
            [
                [0.5, 0.9, 0.0],
                [0.4, 0.8, 0.5],
            ]
        ),
        "he_mark": torch.tensor(
            [
                [1.0, 0.0],
                [0.0, 1.0],
            ]
        ),
        "he_member_counts": torch.tensor([3.0, 3.0]),
        "response_idx": 2,
    }


def test_detector_reconstructs_existing_hypergraph_shapes():
    graph = _toy_hypergraph()
    model = UnsupervisedHypergraphDetector(
        node_dim=4,
        hyperedge_attr_dim=3,
        hyperedge_mark_dim=2,
        hidden_dim=8,
        num_layers=2,
    )

    output = model(
        graph["x"],
        graph["he_incidence_index"],
        graph["he_attr"],
        graph["he_member_counts"],
        graph["he_mark"],
    )

    assert output.node_embedding.shape == (4, 8)
    assert output.hyperedge_embedding.shape == (2, 8)
    assert output.node_reconstruction.shape == (4, 4)
    assert output.hyperedge_reconstruction.shape == (2, 3)
    assert output.node_context.shape == (4, 8)
    assert output.node_has_context.tolist() == [True, True, True, True]
    assert torch.isfinite(output.node_reconstruction).all()


def test_detector_handles_a_graph_without_hyperedges():
    model = UnsupervisedHypergraphDetector(
        node_dim=4,
        hyperedge_attr_dim=3,
        hidden_dim=8,
        num_layers=1,
    )
    x = torch.randn(3, 4)

    output = model(
        x,
        torch.zeros((2, 0), dtype=torch.long),
        torch.zeros((0, 3)),
        torch.zeros((0,)),
    )

    assert output.node_embedding.shape == (3, 8)
    assert output.hyperedge_embedding.shape == (0, 8)
    assert output.node_has_context.tolist() == [False, False, False]
    assert torch.isfinite(output.node_reconstruction).all()


def test_unsupervised_objective_backpropagates_without_labels():
    graph = _toy_hypergraph()
    graph["y_token"] = torch.tensor([0.0, 0.0, 1.0, 1.0])
    model = UnsupervisedHypergraphDetector(
        node_dim=4,
        hyperedge_attr_dim=3,
        hyperedge_mark_dim=2,
        hidden_dim=8,
        num_layers=1,
    )

    losses = compute_unsupervised_objective(
        model,
        graph,
        node_mask_ratio=0.5,
        hyperedge_mask_ratio=0.5,
        generator=torch.Generator().manual_seed(7),
    )
    losses.total.backward()

    assert torch.isfinite(losses.total)
    assert losses.node_reconstruction.item() >= 0.0
    assert losses.hyperedge_reconstruction.item() >= 0.0
    assert losses.incidence_reconstruction.item() >= 0.0
    assert losses.contrastive.item() >= 0.0
    assert any(parameter.grad is not None for parameter in model.parameters())


def test_changing_hallucination_labels_does_not_change_unsupervised_loss():
    graph_a = _toy_hypergraph()
    graph_b = copy.deepcopy(graph_a)
    graph_a["y_token"] = torch.zeros(4)
    graph_b["y_token"] = torch.ones(4)
    model = UnsupervisedHypergraphDetector(
        node_dim=4,
        hyperedge_attr_dim=3,
        hyperedge_mark_dim=2,
        hidden_dim=8,
        num_layers=1,
    )

    loss_a = compute_unsupervised_objective(
        model,
        graph_a,
        generator=torch.Generator().manual_seed(11),
    )
    loss_b = compute_unsupervised_objective(
        model,
        graph_b,
        generator=torch.Generator().manual_seed(11),
    )

    assert torch.allclose(loss_a.total, loss_b.total)


def test_scoring_returns_node_hyperedge_and_response_anomalies():
    graph = _toy_hypergraph()
    model = UnsupervisedHypergraphDetector(
        node_dim=4,
        hyperedge_attr_dim=3,
        hyperedge_mark_dim=2,
        hidden_dim=8,
        num_layers=1,
    )

    scores = score_hypergraph(model, graph, response_mode="max")

    assert scores.node.shape == (4,)
    assert scores.hyperedge.shape == (2,)
    assert torch.isfinite(scores.node).all()
    assert torch.isfinite(scores.hyperedge).all()
    assert scores.response == scores.node[2:].max().item()


def test_reconstruction_scoring_masks_the_target_instead_of_copying_it():
    class CopyInputDetector(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.anchor = torch.nn.Parameter(torch.zeros(()))

        def forward(self, x, incidence, edge_attr, counts, edge_mark=None):
            del incidence, counts, edge_mark
            hidden = x.new_zeros((x.size(0), 2)) + self.anchor
            return HypergraphOutput(
                node_embedding=hidden,
                hyperedge_embedding=x.new_zeros((edge_attr.size(0), 2)),
                node_reconstruction=x,
                hyperedge_reconstruction=edge_attr,
                node_context=hidden,
                node_has_context=torch.zeros(
                    x.size(0),
                    dtype=torch.bool,
                    device=x.device,
                ),
            )

    graph = {
        "x": torch.ones(3, 2),
        "he_incidence_index": torch.zeros((2, 0), dtype=torch.long),
        "he_attr": torch.zeros((0, 1)),
        "he_member_counts": torch.zeros((0,)),
        "response_idx": 0,
    }

    scores = score_hypergraph(
        CopyInputDetector(),
        graph,
        response_mode="max",
        reconstruction_folds=2,
    )

    assert torch.all(scores.node_reconstruction > 0)
