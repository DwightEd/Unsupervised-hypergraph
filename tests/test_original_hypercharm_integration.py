import os

import pytest
import torch

if os.environ.get("RUN_HYPERCHARM_INTEGRATION") != "1":
    pytest.skip(
        "set RUN_HYPERCHARM_INTEGRATION=1 for the optional PyG integration test",
        allow_module_level=True,
    )

pytest.importorskip("torch_geometric")

from train_hypergraph import HyperCHARM
from train_unsupervised_hypergraph import (
    build_original_hypercharm,
    freeze_prediction_head,
)
from unsupervised_hypergraph import (
    HyperCHARMEmbeddingAdapter,
    compute_unsupervised_objective,
    prepare_graph,
    robust_reference_distribution,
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
