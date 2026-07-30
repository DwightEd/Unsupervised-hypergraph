import math

import pytest

from hypergraph_anomaly_scoring import (
    aggregate_response_score,
    contiguous_anomaly_segments,
    quantile_threshold,
    robust_threshold,
)


def test_max_response_score_ignores_prompt_nodes():
    scores = [99.0, 50.0, 0.2, 0.7, 0.4]

    result = aggregate_response_score(
        scores,
        response_idx=2,
        mode="max",
    )

    assert result == pytest.approx(0.7)


def test_topk_mean_is_stable_when_response_has_fewer_than_k_nodes():
    scores = [0.1, 0.6, 0.2]

    result = aggregate_response_score(
        scores,
        response_idx=1,
        mode="topk_mean",
        top_k=5,
    )

    assert result == pytest.approx(0.4)


def test_contiguous_segments_require_the_configured_minimum_length():
    scores = [0.1, 0.8, 0.9, 0.2, 0.95, 0.1]

    segments = contiguous_anomaly_segments(
        scores,
        response_idx=1,
        threshold=0.7,
        min_length=2,
    )

    assert segments == [
        {
            "start": 1,
            "end": 2,
            "length": 2,
            "max_score": pytest.approx(0.9),
            "mean_score": pytest.approx(0.85),
        }
    ]


def test_robust_threshold_resists_a_single_extreme_outlier():
    threshold = robust_threshold(
        [0.10, 0.11, 0.09, 0.10, 100.0],
        mad_scale=3.0,
    )

    assert math.isfinite(threshold)
    assert 0.10 < threshold < 1.0


def test_robust_threshold_handles_zero_mad_without_following_the_outlier():
    threshold = robust_threshold(
        [0.10, 0.10, 0.10, 100.0],
        mad_scale=3.0,
    )

    assert 0.10 < threshold < 1.0


def test_quantile_threshold_interpolates_without_labels():
    threshold = quantile_threshold(
        [0.0, 1.0, 2.0, 3.0],
        quantile=0.75,
    )

    assert threshold == pytest.approx(2.25)


def test_empty_response_is_rejected():
    with pytest.raises(ValueError, match="response"):
        aggregate_response_score([0.1, 0.2], response_idx=2)
