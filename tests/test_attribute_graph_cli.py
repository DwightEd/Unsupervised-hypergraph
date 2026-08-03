from __future__ import annotations

import json

import torch

from attribute_graph.cli import main as attribute_graph_main
from tests.test_attribute_graph_data import attention_cache


def test_cli_runs_prepare_fit_score_and_late_evaluation(tmp_path):
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    for index in range(10):
        cache = attention_cache()
        cache["source_id"] = f"source-{index}"
        cache["response_id"] = f"response-{index}"
        cache["response_values"] = cache["response_values"].clone()
        cache["response_values"][0] = 0.1 + 0.01 * index
        cache["y_token"] = torch.tensor(
            [0.0, 0.0, 0.0, float(index % 2), 0.0]
        )
        torch.save(cache, cache_dir / f"attention_{index:02d}.pt")

    prepared = tmp_path / "prepared"
    model = tmp_path / "model.json"
    attribute_graph_main(
        [
            "prepare",
            "--input-dir",
            str(cache_dir),
            "--output-dir",
            str(prepared),
            "--tau",
            "0.05",
            "--seed",
            "17",
        ]
    )
    attribute_graph_main(
        [
            "fit",
            "--prepared-dir",
            str(prepared),
            "--output",
            str(model),
            "--n-init",
            "2",
        ]
    )

    for variant in ("attention_only", "attribute_graph"):
        predictions = tmp_path / f"{variant}.jsonl"
        evaluation = tmp_path / f"{variant}.evaluation.json"
        attribute_graph_main(
            [
                "score",
                "--prepared-dir",
                str(prepared),
                "--model",
                str(model),
                "--variant",
                variant,
                "--partition",
                "test",
                "--output",
                str(predictions),
            ]
        )
        attribute_graph_main(
            [
                "evaluate",
                "--predictions",
                str(predictions),
                "--evaluation-labels",
                str(prepared / "evaluation_labels.jsonl"),
                "--output",
                str(evaluation),
            ]
        )
        report = json.loads(evaluation.read_text(encoding="utf-8"))
        assert report["variant"] == variant
        assert report["response"]["samples"] == 2
        assert report["token"]["samples"] == 6
