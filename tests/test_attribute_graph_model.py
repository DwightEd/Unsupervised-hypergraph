from __future__ import annotations

import torch

from attribute_graph.data import build_label_free_attribute_graph
from attribute_graph.model import (
    NODE_PRIOR_DIRECTION,
    FeatureNormalizer,
    fit_mixture_bundle_streaming,
    node_prior_anchor,
    pool_response_score,
    score_graph,
)
from tests.test_attribute_graph_data import attention_cache


def test_normalization_and_prior_anchor_use_only_six_registered_attributes():
    values = torch.tensor(
        [
            [0.8, 0.1, 1.0, 4.0, 0.8, 0.2],
            [0.2, 0.7, 0.3, 1.0, 0.2, 0.9],
        ]
    )
    normalizer = FeatureNormalizer.fit(values)
    normalized = normalizer.transform(values)
    anchors = node_prior_anchor(normalized)

    assert torch.allclose(
        normalized.mean(dim=0),
        torch.zeros(6, dtype=normalized.dtype),
        atol=1e-6,
    )
    assert NODE_PRIOR_DIRECTION.tolist() == [-1.0, 1.0, -1.0, -1.0, -1.0, 1.0]
    assert anchors[1] > anchors[0]


def test_response_pool_is_length_normalized_soft_max():
    repeated = pool_response_score(torch.tensor([0.7, 0.7, 0.7]), temperature=0.1)
    mixed = pool_response_score(torch.tensor([0.1, 0.9]), temperature=0.1)

    assert abs(repeated - 0.7) < 1e-6
    assert 0.5 < mixed < 0.9


def test_free_proportion_mixtures_fit_and_score_both_variants():
    graphs = []
    for index in range(4):
        graph, _ = build_label_free_attribute_graph(attention_cache(), tau=0.05)
        jitter = index * 0.01
        graph["node_attributes"] = torch.tensor(
            [
                [0.9 - jitter, 0.1, 1.0, 4.0, 0.8, 0.2],
                [0.8 - jitter, 0.2, 0.9, 3.5, 0.7, 0.3],
                [0.1, 0.9 - jitter, 0.2, 1.0, 0.2, 0.9],
            ]
        )
        graph["response_id"] = f"response-{index}"
        graphs.append(graph)

    bundle = fit_mixture_bundle_streaming(
        lambda: iter(graphs),
        seed=11,
        n_init=2,
        reg_covar=1e-4,
        response_temperature=0.1,
    )

    for variant, model in bundle.variants.items():
        token_scores, response_score = score_graph(bundle, graphs[0], variant=variant)
        assert token_scores.shape == (3,)
        assert 0.0 <= token_scores.min() <= token_scores.max() <= 1.0
        assert 0.0 <= response_score <= 1.0
        assert abs(model.weights.sum() - 1.0) < 1e-8
    attention_scores, _ = score_graph(bundle, graphs[0], variant="attention_only")
    assert attention_scores[2] > attention_scores[0]
