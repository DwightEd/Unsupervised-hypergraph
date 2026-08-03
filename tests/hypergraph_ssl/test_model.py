import copy

import pytest
import torch

from hypergraph_ssl.batch import collate_graphs
from hypergraph_ssl.model import WeightedHypergraphEncoder
from hypergraph_ssl.objective import mask_incidence_weights, self_supervised_loss


def _graph(response_id: str = "r0") -> dict:
    return {
        "schema": "attention-hypergraph-ssl-v1",
        "source_id": "source",
        "response_id": response_id,
        "tau": 0.01,
        "cache_floor": 0.01,
        "num_layers": 1,
        "num_heads": 2,
        "response_idx": 2,
        "node_attention": torch.tensor(
            [[0.1, 0.2], [0.2, 0.3], [0.3, 0.4], [0.4, 0.5]]
        ),
        "incidence_index": torch.tensor(
            [[0, 1, 2, 1, 2, 3], [0, 0, 0, 1, 1, 1]],
            dtype=torch.long,
        ),
        "incidence_weight": torch.tensor([0.2, 0.1, 0.3, 0.15, 0.25, 0.4]),
        "edge_layer": torch.tensor([0, 0]),
        "edge_head": torch.tensor([0, 1]),
        "edge_center": torch.tensor([2, 3]),
        "token_self_reliance": torch.tensor([0.0, 0.625]),
        "response_self_reliance": 0.4,
    }


def test_collate_offsets_disjoint_graphs_and_preserves_response_boundaries():
    second = copy.deepcopy(_graph("r1"))
    second["response_idx"] = 1
    second["token_self_reliance"] = torch.tensor([0.2, 0.4, 0.6])

    batch = collate_graphs([_graph(), second])

    assert batch.response_ids == ("r0", "r1")
    assert batch.node_ptr.tolist() == [0, 4, 8]
    assert batch.edge_ptr.tolist() == [0, 2, 4]
    assert batch.response_mask.tolist() == [
        False,
        False,
        True,
        True,
        False,
        True,
        True,
        True,
    ]
    assert batch.incidence_index[:, 6:].tolist() == [
        [4, 5, 6, 5, 6, 7],
        [2, 2, 2, 3, 3, 3],
    ]
    assert batch.token_self_reliance.tolist() == pytest.approx(
        [0.0, 0.625, 0.2, 0.4, 0.6]
    )


def test_encoder_outputs_graph_and_response_token_embeddings():
    torch.manual_seed(7)
    batch = collate_graphs([_graph(), _graph("r1")])
    model = WeightedHypergraphEncoder(
        node_input_dim=2,
        attention_layers=1,
        attention_heads=2,
        hidden_dim=16,
        embedding_dim=8,
        message_passing_steps=2,
        dropout=0.0,
    )

    encoded = model.encode(batch)
    prediction = model.reconstruct_incidence(batch, encoded)

    assert encoded.graph.shape == (2, 8)
    assert encoded.response_token.shape == (4, 8)
    assert encoded.hyperedge.shape == (4, 16)
    assert prediction.shape == batch.incidence_weight.shape
    assert torch.isfinite(encoded.graph).all()
    assert bool(((prediction >= 0.0) & (prediction <= 1.0)).all())


def test_masked_only_reconstruction_matches_full_decoder_subset():
    torch.manual_seed(9)
    batch = collate_graphs([_graph(), _graph("r1")])
    model = WeightedHypergraphEncoder(
        node_input_dim=2,
        attention_layers=1,
        attention_heads=2,
        hidden_dim=16,
        embedding_dim=8,
        message_passing_steps=1,
        dropout=0.0,
    )
    encoded = model.encode(batch)
    selected = torch.tensor(
        [True, False, True, False, False, True] * 2,
        dtype=torch.bool,
    )

    full = model.reconstruct_incidence(batch, encoded)
    masked_only = model.reconstruct_incidence(batch, encoded, selected=selected)

    assert torch.equal(masked_only, full[selected])


def test_chunked_incidence_aggregation_matches_single_chunk_encoding():
    torch.manual_seed(10)
    batch = collate_graphs([_graph(), _graph("r1")])
    unchunked = WeightedHypergraphEncoder(
        node_input_dim=2,
        attention_layers=1,
        attention_heads=2,
        hidden_dim=16,
        embedding_dim=8,
        message_passing_steps=2,
        dropout=0.0,
        aggregation_chunk_size=100,
    )
    chunked = WeightedHypergraphEncoder(
        node_input_dim=2,
        attention_layers=1,
        attention_heads=2,
        hidden_dim=16,
        embedding_dim=8,
        message_passing_steps=2,
        dropout=0.0,
        aggregation_chunk_size=2,
    )
    chunked.load_state_dict(unchunked.state_dict())
    unchunked.eval()
    chunked.eval()

    expected = unchunked.encode(batch)
    observed = chunked.encode(batch)

    assert torch.allclose(observed.node, expected.node, atol=1e-6)
    assert torch.allclose(observed.hyperedge, expected.hyperedge, atol=1e-6)
    assert torch.allclose(observed.graph, expected.graph, atol=1e-6)


def test_zero_message_passing_is_a_true_structure_deletion_ablation():
    original = _graph()
    rewired = copy.deepcopy(original)
    rewired["incidence_index"] = original["incidence_index"].clone()
    rewired["incidence_index"][0] = torch.tensor([1, 2, 3, 0, 1, 2])
    model = WeightedHypergraphEncoder(
        node_input_dim=2,
        attention_layers=1,
        attention_heads=2,
        hidden_dim=12,
        embedding_dim=6,
        message_passing_steps=0,
        dropout=0.0,
    )
    model.eval()

    first = model.encode(collate_graphs([original])).graph
    second = model.encode(collate_graphs([rewired])).graph

    assert torch.equal(first, second)


def test_hierarchical_graph_pooling_uses_prompt_context_without_message_passing():
    original = _graph()
    changed_prompt = copy.deepcopy(original)
    changed_prompt["node_attention"][:2] += 3.0
    model = WeightedHypergraphEncoder(
        node_input_dim=2,
        attention_layers=1,
        attention_heads=2,
        hidden_dim=12,
        embedding_dim=6,
        message_passing_steps=0,
        dropout=0.0,
    )
    model.eval()

    first = model.encode(collate_graphs([original]))
    second = model.encode(collate_graphs([changed_prompt]))

    assert not torch.equal(first.graph, second.graph)
    assert not torch.equal(first.response_token, second.response_token)


def test_hierarchical_graph_pooling_uses_hyperedge_context_without_message_passing():
    original = _graph()
    changed_edges = copy.deepcopy(original)
    changed_edges["edge_head"] = torch.tensor([1, 1])
    model = WeightedHypergraphEncoder(
        node_input_dim=2,
        attention_layers=1,
        attention_heads=2,
        hidden_dim=12,
        embedding_dim=6,
        message_passing_steps=0,
        dropout=0.0,
    )
    model.eval()

    first = model.encode(collate_graphs([original])).graph
    second = model.encode(collate_graphs([changed_edges])).graph

    assert not torch.equal(first, second)


def test_masked_reconstruction_backpropagates_without_labels():
    torch.manual_seed(11)
    batch = collate_graphs([_graph(), _graph("r1")])
    model = WeightedHypergraphEncoder(
        node_input_dim=2,
        attention_layers=1,
        attention_heads=2,
        hidden_dim=16,
        embedding_dim=8,
        message_passing_steps=1,
        dropout=0.0,
    )

    loss = self_supervised_loss(
        model,
        batch,
        mask_probability=0.5,
        consistency_weight=0.1,
        variance_weight=0.1,
        generator=torch.Generator().manual_seed(13),
    )
    loss.total.backward()

    assert torch.isfinite(loss.total)
    assert loss.reconstruction > 0
    assert any(
        parameter.grad is not None and bool((parameter.grad != 0).any())
        for parameter in model.parameters()
    )


def test_single_graph_uses_reference_embeddings_for_noncollapse():
    torch.manual_seed(17)
    batch = collate_graphs([_graph()])
    model = WeightedHypergraphEncoder(
        node_input_dim=2,
        attention_layers=1,
        attention_heads=2,
        hidden_dim=16,
        embedding_dim=8,
        message_passing_steps=1,
        dropout=0.0,
    )
    reference = torch.randn(4, 8)

    loss = self_supervised_loss(
        model,
        batch,
        mask_probability=0.5,
        consistency_weight=0.1,
        variance_weight=0.1,
        covariance_weight=0.1,
        reference_embeddings=reference,
        generator=torch.Generator().manual_seed(19),
    )

    assert loss.variance > 0
    assert loss.covariance > 0
    assert loss.queue_embeddings.shape == (1, 8)


def test_local_global_objective_trains_token_projection_with_queue_negatives():
    torch.manual_seed(31)
    batch = collate_graphs([_graph()])
    model = WeightedHypergraphEncoder(
        node_input_dim=2,
        attention_layers=1,
        attention_heads=2,
        hidden_dim=16,
        embedding_dim=8,
        message_passing_steps=1,
        dropout=0.0,
    )

    loss = self_supervised_loss(
        model,
        batch,
        mask_probability=0.5,
        consistency_weight=0.1,
        variance_weight=0.1,
        covariance_weight=0.1,
        local_global_weight=0.2,
        local_global_temperature=0.2,
        reference_embeddings=torch.randn(4, 8),
        generator=torch.Generator().manual_seed(37),
    )
    loss.total.backward()

    token_gradients = [
        parameter.grad
        for parameter in model.token_projection.parameters()
        if parameter.grad is not None
    ]
    assert loss.local_global > 0
    assert token_gradients
    assert any(bool((gradient != 0).any()) for gradient in token_gradients)


def test_mask_probability_one_hides_every_incidence_weight():
    weights = torch.tensor([0.1, 0.2, 0.3])
    masked, selected = mask_incidence_weights(
        weights,
        probability=1.0,
        generator=torch.Generator().manual_seed(3),
    )

    assert selected.tolist() == [True, True, True]
    assert masked.tolist() == [0.0, 0.0, 0.0]
