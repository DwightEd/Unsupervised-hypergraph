import numpy as np

from hypergraph_ssl.evaluation import evaluate_predictions
from hypergraph_ssl.mixture import (
    fit_oriented_diagonal_gmm,
    score_oriented_diagonal_gmm,
    scores_to_segments,
)


def test_oriented_mixture_learns_majority_hallucination_like_component():
    rng = np.random.default_rng(3)
    grounded = rng.normal(loc=-2.0, scale=0.15, size=(30, 4))
    self_reliant = rng.normal(loc=2.0, scale=0.15, size=(70, 4))
    embeddings = np.concatenate([grounded, self_reliant], axis=0)
    anchors = np.concatenate([np.full(30, 0.1), np.full(70, 0.9)])

    model = fit_oriented_diagonal_gmm(
        embeddings,
        anchors,
        seed=11,
        n_init=5,
    )
    scores = score_oriented_diagonal_gmm(model, embeddings)

    assert model.weights[model.hallucination_component] > 0.5
    assert scores[:30].mean() < 0.05
    assert scores[30:].mean() > 0.95
    assert model.component_anchor[model.hallucination_component] > 0.8


def test_contiguous_segments_do_not_assume_a_rare_positive_state():
    segments = scores_to_segments([0.8, 0.7, 0.2, 0.9, 0.95], threshold=0.5)

    assert segments == [
        {"start": 0, "end": 1, "mean_score": 0.75},
        {"start": 3, "end": 4, "mean_score": 0.925},
    ]


def test_evaluation_keeps_response_and_token_metrics_separate():
    predictions = [
        {
            "response_id": "r0",
            "response_score": 0.1,
            "token_scores": [0.2, 0.3],
        },
        {
            "response_id": "r1",
            "response_score": 0.9,
            "token_scores": [0.1, 0.8, 0.9],
        },
    ]
    labels = [
        {
            "response_id": "r0",
            "response_label": 0,
            "response_token_labels": [0, 0],
        },
        {
            "response_id": "r1",
            "response_label": 1,
            "response_token_labels": [0, 1, 1],
        },
    ]

    report = evaluate_predictions(predictions, labels)

    assert report["response"]["auroc"] == 1.0
    assert report["response"]["average_precision"] == 1.0
    assert report["token"]["auroc"] == 1.0
    assert report["token"]["positive_count"] == 2
    assert report["response"]["positive_count"] == 1
    assert report["response"]["orientation_free_auroc"] == 1.0
    assert report["response"]["average_precision_random_baseline"] == 0.5


def test_evaluation_reports_label_permutation_invariant_ranking_quality():
    predictions = [
        {"response_id": "r0", "response_score": 0.9, "token_scores": [0.9]},
        {"response_id": "r1", "response_score": 0.1, "token_scores": [0.1]},
    ]
    labels = [
        {"response_id": "r0", "response_label": 0, "response_token_labels": [0]},
        {"response_id": "r1", "response_label": 1, "response_token_labels": [1]},
    ]

    report = evaluate_predictions(predictions, labels)

    assert report["response"]["auroc"] == 0.0
    assert report["response"]["orientation_free_auroc"] == 1.0
    assert report["token"]["orientation_free_auroc"] == 1.0
