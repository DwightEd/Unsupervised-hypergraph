import json

import pytest

from hypergraph_ssl.summary import summarize_experiment


def _evaluation(response_auc: float, token_auc: float) -> dict:
    return {
        "artifact_type": "hypergraph_ssl_posthoc_evaluation_v1",
        "response": {
            "samples": 20,
            "positive_count": 10,
            "positive_fraction": 0.5,
            "auroc": response_auc,
            "orientation_free_auroc": max(response_auc, 1 - response_auc),
            "average_precision": 0.7,
            "average_precision_random_baseline": 0.5,
            "average_precision_lift": 0.2,
            "f1_at_0_5": 0.6,
            "ari": 0.1,
            "nmi": 0.2,
        },
        "token": {
            "samples": 100,
            "positive_count": 10,
            "positive_fraction": 0.1,
            "auroc": token_auc,
            "orientation_free_auroc": max(token_auc, 1 - token_auc),
            "average_precision": 0.2,
            "average_precision_random_baseline": 0.1,
            "average_precision_lift": 0.1,
            "f1_at_0_5": 0.15,
            "ari": 0.01,
            "nmi": 0.02,
        },
    }


def test_summary_groups_seeds_by_variant_and_computes_sample_std(tmp_path):
    for variant, seed, response_auc, token_auc in (
        ("main", 42, 0.6, 0.4),
        ("main", 43, 0.8, 0.6),
        ("no_message_passing", 42, 0.5, 0.5),
    ):
        run_dir = tmp_path / variant / f"seed_{seed}"
        run_dir.mkdir(parents=True)
        (run_dir / "test.evaluation.json").write_text(
            json.dumps(_evaluation(response_auc, token_auc)),
            encoding="utf-8",
        )
        (run_dir / "mixture.json").write_text(
            json.dumps(
                {
                    "response": {"orientation_margin": 0.03},
                    "token": {"orientation_margin": 0.04},
                }
            ),
            encoding="utf-8",
        )

    report = summarize_experiment(tmp_path)

    assert report["schema"] == "hypergraph-ssl-full-summary-v1"
    assert report["variants"]["main"]["seeds"] == [42, 43]
    response = report["variants"]["main"]["response"]
    assert response["auroc"]["mean"] == pytest.approx(0.7)
    assert response["auroc"]["std"] == pytest.approx(2**0.5 / 10)
    assert report["variants"]["no_message_passing"]["runs"] == 1
