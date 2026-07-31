import copy

import torch
from torch import nn

from unsupervised_hypergraph import (
    DisjointHypergraphBatch,
    HyperCHARMEmbeddingAdapter,
    collate_hypergraphs,
    corrupt_hypergraph,
    corrupt_hypergraphs,
    compute_batched_unsupervised_objective,
    compute_unsupervised_objective,
    one_class_distance,
    prepare_graph,
    robust_reference_distribution,
    score_hypergraph,
)


class _ToyHypergraphLayer(nn.Module):
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.update = nn.Linear(hidden_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, hidden, graph):
        if graph.he_index.numel() == 0:
            return self.norm(hidden)
        nodes, edges = graph.he_index
        edge_hidden = hidden.new_zeros((graph.he_attr.size(0), hidden.size(1)))
        edge_hidden.index_add_(0, edges, hidden[nodes])
        edge_hidden /= graph.he_count.clamp_min(1).unsqueeze(-1)
        incoming = torch.zeros_like(hidden)
        incoming.index_add_(0, nodes, edge_hidden[edges])
        degree = torch.bincount(nodes, minlength=hidden.size(0)).clamp_min(1)
        incoming /= degree.to(hidden.dtype).unsqueeze(-1)
        return self.norm(hidden + torch.relu(self.update(incoming)))


class _ToyHyperCHARM(nn.Module):
    """Same public forward contract and ``layers`` attribute as HyperCHARM."""

    def __init__(self, node_dim=4, hidden_dim=8):
        super().__init__()
        self.in_proj = nn.Linear(node_dim, hidden_dim)
        self.layers = nn.ModuleList([_ToyHypergraphLayer(hidden_dim)])
        self.pred = nn.Sequential(nn.Linear(hidden_dim, 1))
        self.forward_calls = 0

    def forward(self, graph):
        self.forward_calls += 1
        hidden = torch.relu(self.in_proj(graph.x))
        for layer in self.layers:
            hidden = layer(hidden, graph)
        return self.pred(hidden).view(-1)


def _toy_hypergraph():
    return {
        "x": torch.tensor(
            [
                [1.0, 0.0, 0.2, 0.1],
                [0.8, 0.1, 0.3, 0.2],
                [0.1, 0.9, 0.2, 0.4],
                [0.0, 1.0, 0.1, 0.5],
                [0.2, 0.8, 0.4, 0.3],
                [0.3, 0.7, 0.5, 0.2],
            ]
        ),
        "he_incidence_index": torch.tensor(
            [
                [0, 2, 4, 1, 3, 5],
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


def _adapter_and_reference():
    torch.manual_seed(4)
    model = _ToyHyperCHARM()
    adapter = HyperCHARMEmbeddingAdapter(model)
    data = prepare_graph(adapter, _toy_hypergraph())
    with torch.no_grad():
        embeddings = adapter(data)[data.response_idx :]
    reference = robust_reference_distribution(embeddings, epsilon=1e-2)
    return model, adapter, reference


def test_adapter_observes_embeddings_without_changing_original_forward():
    model, adapter, _ = _adapter_and_reference()
    data = prepare_graph(adapter, _toy_hypergraph())
    model.eval()

    logits_before = model(data)
    embeddings = adapter(data)
    logits_after = model(data)

    assert embeddings.shape == (6, 8)
    assert torch.equal(logits_before, logits_after)
    adapter.close()


def test_robust_reference_and_distance_are_finite():
    embeddings = torch.tensor(
        [[0.0, 1.0], [0.1, 1.0], [0.2, 1.0], [100.0, 1.0]]
    )
    reference = robust_reference_distribution(embeddings, epsilon=1e-2)
    distances = one_class_distance(embeddings, reference)

    assert reference.center[0] < 1.0
    assert torch.all(reference.scale >= 1e-2)
    assert torch.isfinite(distances).all()
    assert distances[-1] > distances[0]


def test_corruption_preserves_incidence_degrees_and_valid_indices():
    model, adapter, _ = _adapter_and_reference()
    graph = prepare_graph(adapter, _toy_hypergraph())
    corrupted, mask, influence_mask = corrupt_hypergraph(
        graph,
        corruption_ratio=1.0,
        incidence_swap_ratio=1.0,
        generator=torch.Generator().manual_seed(8),
    )

    original_node_degree = torch.bincount(
        graph.he_index[0],
        minlength=graph.x.size(0),
    )
    corrupted_node_degree = torch.bincount(
        corrupted.he_index[0],
        minlength=graph.x.size(0),
    )
    original_edge_degree = torch.bincount(
        graph.he_index[1],
        minlength=graph.he_attr.size(0),
    )
    corrupted_edge_degree = torch.bincount(
        corrupted.he_index[1],
        minlength=graph.he_attr.size(0),
    )

    assert torch.equal(original_node_degree, corrupted_node_degree)
    assert torch.equal(original_edge_degree, corrupted_edge_degree)
    assert mask[: graph.response_idx].sum() == 0
    assert mask[graph.response_idx :].all()
    assert influence_mask[: graph.response_idx].sum() == 0
    assert influence_mask[graph.response_idx :].all()
    assert corrupted.he_index[0].max() < graph.x.size(0)
    assert corrupted.he_index[1].max() < graph.he_attr.size(0)
    corrupted_pairs = set(map(tuple, corrupted.he_index.t().tolist()))
    for edge_id in range(graph.he_attr.size(0)):
        members = graph.he_index[0][graph.he_index[1] == edge_id]
        original_center = int(members.max())
        assert (original_center, edge_id) in corrupted_pairs
    adapter.close()


def test_consistency_excludes_every_response_member_of_an_affected_edge():
    _, adapter, _ = _adapter_and_reference()
    graph = prepare_graph(adapter, _toy_hypergraph())
    _, corruption_mask, influence_mask = corrupt_hypergraph(
        graph,
        corruption_ratio=0.25,
        incidence_swap_ratio=0.0,
        generator=torch.Generator().manual_seed(2),
    )

    changed_nodes = torch.nonzero(corruption_mask, as_tuple=False).flatten()
    assert changed_nodes.numel() == 1
    for node in changed_nodes.tolist():
        incident_edges = graph.he_index[1][graph.he_index[0] == node]
        member_positions = torch.isin(graph.he_index[1], incident_edges)
        affected_members = graph.he_index[0][member_positions]
        affected_response_members = affected_members[
            affected_members >= graph.response_idx
        ]
        assert influence_mask[affected_response_members].all()
    adapter.close()


def test_unsupervised_objective_backpropagates_without_labels():
    model, adapter, reference = _adapter_and_reference()
    graph = _toy_hypergraph()
    graph["y_token"] = torch.tensor([0.0, 0.0, 1.0, 1.0, 0.0, 1.0])

    losses = compute_unsupervised_objective(
        adapter,
        graph,
        reference,
        corruption_ratio=0.5,
        generator=torch.Generator().manual_seed(7),
    )
    losses.total.backward()

    assert torch.isfinite(losses.total)
    assert losses.core.item() >= 0.0
    assert losses.ranking.item() >= 0.0
    assert losses.consistency.item() >= 0.0
    assert losses.variance.item() >= 0.0
    assert any(
        parameter.grad is not None
        for parameter in model.parameters()
        if parameter.requires_grad
    )
    adapter.close()


def test_noop_single_token_corruption_does_not_push_a_clean_node_outward():
    torch.manual_seed(9)
    model = _ToyHyperCHARM()
    adapter = HyperCHARMEmbeddingAdapter(model)
    graph = {
        "x": torch.ones(1, 4),
        "he_incidence_index": torch.zeros((2, 0), dtype=torch.long),
        "he_attr": torch.zeros((0, 3)),
        "he_mark": torch.zeros((0, 2)),
        "he_member_counts": torch.zeros(0),
        "response_idx": 0,
    }
    data = prepare_graph(adapter, graph)
    with torch.no_grad():
        embeddings = adapter(data)
    reference = robust_reference_distribution(embeddings, epsilon=1e-2)

    losses = compute_unsupervised_objective(
        adapter,
        graph,
        reference,
        feature_noise_scale=0.0,
        incidence_swap_ratio=0.0,
        generator=torch.Generator().manual_seed(3),
    )

    assert losses.ranking.item() == 0.0
    assert losses.corrupted_distance.numel() == 0
    adapter.close()


def test_changing_labels_does_not_change_loss_or_scores():
    _, adapter, reference = _adapter_and_reference()
    graph_a = _toy_hypergraph()
    graph_b = copy.deepcopy(graph_a)
    graph_a["y_token"] = torch.zeros(6)
    graph_a["response_label"] = 0
    graph_b["y_token"] = torch.ones(6)
    graph_b["response_label"] = 1

    loss_a = compute_unsupervised_objective(
        adapter,
        graph_a,
        reference,
        generator=torch.Generator().manual_seed(11),
    )
    loss_b = compute_unsupervised_objective(
        adapter,
        graph_b,
        reference,
        generator=torch.Generator().manual_seed(11),
    )
    score_a = score_hypergraph(adapter, graph_a, reference)
    score_b = score_hypergraph(adapter, graph_b, reference)

    assert torch.equal(loss_a.total, loss_b.total)
    assert torch.equal(score_a.node, score_b.node)
    assert score_a.response == score_b.response
    adapter.close()


def test_scoring_returns_node_hyperedge_and_response_anomalies():
    _, adapter, reference = _adapter_and_reference()
    graph = _toy_hypergraph()
    scores = score_hypergraph(
        adapter,
        graph,
        reference,
        response_mode="max",
    )

    assert scores.node.shape == (6,)
    assert scores.hyperedge.shape == (2,)
    assert torch.isfinite(scores.node).all()
    assert torch.isfinite(scores.hyperedge).all()
    assert scores.response == scores.node[2:].max().item()
    adapter.close()


def test_disjoint_collate_offsets_indices_and_preserves_independent_embeddings():
    torch.manual_seed(21)
    model = _ToyHyperCHARM()
    adapter = HyperCHARMEmbeddingAdapter(model)
    first = _toy_hypergraph()
    second = copy.deepcopy(first)
    second["x"] = second["x"] + 10.0
    second["response_idx"] = 3

    batch = collate_hypergraphs(adapter, [first, second])

    assert isinstance(batch, DisjointHypergraphBatch)
    assert batch.node_ptr.tolist() == [0, 6, 12]
    assert batch.edge_ptr.tolist() == [0, 2, 4]
    assert batch.response_starts.tolist() == [2, 9]
    assert torch.equal(
        batch.he_index[:, : first["he_incidence_index"].size(1)],
        first["he_incidence_index"],
    )
    expected_second_incidence = second["he_incidence_index"].clone()
    expected_second_incidence[0] += 6
    expected_second_incidence[1] += 2
    assert torch.equal(
        batch.he_index[:, first["he_incidence_index"].size(1) :],
        expected_second_incidence,
    )
    assert torch.equal(
        batch.node_graph[batch.he_index[0]],
        batch.edge_graph[batch.he_index[1]],
    )

    adapter.eval()
    with torch.no_grad():
        batched_embeddings = adapter(batch)
        first_embeddings = adapter(prepare_graph(adapter, first))
        second_embeddings = adapter(prepare_graph(adapter, second))
    assert torch.allclose(
        batched_embeddings,
        torch.cat([first_embeddings, second_embeddings]),
        atol=1e-6,
        rtol=1e-6,
    )
    adapter.close()


def test_batched_corruption_never_uses_cross_graph_donors_or_swaps():
    torch.manual_seed(23)
    model = _ToyHyperCHARM()
    adapter = HyperCHARMEmbeddingAdapter(model)
    first = prepare_graph(adapter, _toy_hypergraph())
    second_raw = copy.deepcopy(_toy_hypergraph())
    second_raw["x"] = second_raw["x"] + 100.0
    second = prepare_graph(adapter, second_raw)

    corrupted, masks, influence_masks = corrupt_hypergraphs(
        [first, second],
        corruption_ratio=1.0,
        feature_noise_scale=0.0,
        incidence_swap_ratio=1.0,
        generators=[
            torch.Generator().manual_seed(31),
            torch.Generator().manual_seed(37),
        ],
    )

    assert len(corrupted) == len(masks) == len(influence_masks) == 2
    assert corrupted[0].x.max() < 50.0
    assert corrupted[1].x.min() > 50.0
    for original, changed, mask, influence in zip(
        (first, second),
        corrupted,
        masks,
        influence_masks,
    ):
        assert changed.he_index[0].max() < original.x.size(0)
        assert changed.he_index[1].max() < original.he_attr.size(0)
        assert not mask[: original.response_idx].any()
        assert not influence[: original.response_idx].any()

    batch = collate_hypergraphs(adapter, corrupted)
    assert torch.equal(
        batch.node_graph[batch.he_index[0]],
        batch.edge_graph[batch.he_index[1]],
    )
    adapter.close()


def test_batched_objective_is_graph_mean_and_uses_two_forwards():
    model, adapter, reference = _adapter_and_reference()
    first = _toy_hypergraph()
    second = copy.deepcopy(first)
    second["x"] = second["x"] + 2.0
    second["response_idx"] = 4
    common = {
        "contamination": 0.25,
        "corruption_ratio": 0.5,
        "feature_noise_scale": 0.1,
        "incidence_swap_ratio": 0.5,
        "ranking_margin": 0.7,
        "variance_floor": 0.2,
    }
    adapter.eval()
    model.forward_calls = 0

    batched = compute_batched_unsupervised_objective(
        adapter,
        [first, second],
        reference,
        generators=[
            torch.Generator().manual_seed(41),
            torch.Generator().manual_seed(43),
        ],
        **common,
    )

    assert model.forward_calls == 2
    model.forward_calls = 0
    individual = [
        compute_unsupervised_objective(
            adapter,
            graph,
            reference,
            generator=torch.Generator().manual_seed(seed),
            **common,
        )
        for graph, seed in ((first, 41), (second, 43))
    ]
    assert model.forward_calls == 4
    for name in ("total", "core", "ranking", "consistency", "variance"):
        expected = torch.stack([getattr(loss, name) for loss in individual]).mean()
        assert torch.allclose(
            getattr(batched, name),
            expected,
            atol=1e-6,
            rtol=1e-6,
        )
    assert batched.clean_distance.numel() == 6

    singleton = compute_batched_unsupervised_objective(
        adapter,
        [first],
        reference,
        generators=[torch.Generator().manual_seed(47)],
        **common,
    )
    scalar = compute_unsupervised_objective(
        adapter,
        first,
        reference,
        generator=torch.Generator().manual_seed(47),
        **common,
    )
    for name in ("total", "core", "ranking", "consistency", "variance"):
        assert torch.equal(getattr(singleton, name), getattr(scalar, name))
    adapter.close()
