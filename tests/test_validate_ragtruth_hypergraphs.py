import argparse
import json
import sys
from types import SimpleNamespace

import pytest

import build_ragtruth_hypergraphs as builder
import validate_ragtruth_hypergraphs as validator


def _write_manifest(path, payload):
    path.write_text(
        json.dumps(payload),
        encoding="utf-8",
    )


def test_directory_validator_rejects_wrong_manifest_fingerprint(tmp_path):
    dataset_dir = tmp_path / "dataset"
    model_path = tmp_path / "model"
    graph_dir = tmp_path / "graphs"
    dataset_dir.mkdir()
    model_path.mkdir()
    graph_dir.mkdir()
    (dataset_dir / "source_info.jsonl").write_text("", encoding="utf-8")
    (dataset_dir / "response.jsonl").write_text("", encoding="utf-8")
    _write_manifest(
        graph_dir / "manifest.json",
        {
            "state": "complete",
            "complete_no_truncation": True,
            "output_dir": str(graph_dir.resolve()),
            "extraction_spec": {"split": "train"},
            "extraction_fingerprint": "not-the-spec-fingerprint",
        },
    )
    args = argparse.Namespace(
        dataset_dir=dataset_dir,
        model_path=model_path,
        graph_dir=graph_dir,
        split="train",
        generator_model="llama-2-7b-chat",
        task_type="all",
        output=None,
    )

    with pytest.raises(
        builder.ArtifactValidationError,
        match="fingerprint is invalid",
    ):
        validator.validate_directory(args)


def test_directory_validator_rejects_zero_graph_inventory(
    tmp_path,
    monkeypatch,
):
    dataset_dir = tmp_path / "dataset"
    model_path = tmp_path / "model"
    graph_dir = tmp_path / "graphs"
    dataset_dir.mkdir()
    model_path.mkdir()
    graph_dir.mkdir()
    (dataset_dir / "source_info.jsonl").write_text("", encoding="utf-8")
    (dataset_dir / "response.jsonl").write_text("", encoding="utf-8")
    spec = {
        "builder_schema": builder.BUILDER_SCHEMA,
        "input_policy": builder.INPUT_POLICY,
        "construction_policy": builder.CONSTRUCTION_POLICY,
        "quality_policy": builder.QUALITY_POLICY,
        "label_policy": builder.LABEL_POLICY,
        "truncation": False,
        "all_layers": True,
        "all_heads": True,
        "head_aggregation": "none",
        "top_k": None,
        "split": "train",
        "generator_model": "llama-2-7b-chat",
        "task_type": "all",
        "dataset_dir": str(dataset_dir.resolve()),
        "model_path": str(model_path.resolve()),
        "attn_implementation": "eager",
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "tokenizer_class": "types.SimpleNamespace",
    }
    fingerprint = builder._fingerprint(spec)
    _write_manifest(
        graph_dir / "manifest.json",
        {
            "state": "complete",
            "complete_no_truncation": True,
            "output_dir": str(graph_dir.resolve()),
            "extraction_spec": spec,
            "extraction_fingerprint": fingerprint,
            "matched_samples": 1,
            "raw_source_records": 0,
            "raw_response_records": 0,
            "graph_files": 0,
            "saved": 1,
            "resumed_valid": 0,
        },
    )

    class FakeAutoTokenizer:
        @classmethod
        def from_pretrained(cls, *args, **kwargs):
            del args, kwargs
            return SimpleNamespace(is_fast=True)

    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(AutoTokenizer=FakeAutoTokenizer),
    )
    monkeypatch.setattr(
        validator,
        "_verify_hashes",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(
        builder,
        "load_ragtruth_samples",
        lambda *args, **kwargs: [
            {
                "id": "r1",
                "source_id": "s1",
                "model": "llama-2-7b-chat",
                "split": "train",
                "task_type": "QA",
                "quality": "good",
                "prompt": "question",
                "response": "answer",
                "labels": [],
            }
        ],
    )
    args = argparse.Namespace(
        dataset_dir=dataset_dir,
        model_path=model_path,
        graph_dir=graph_dir,
        split="train",
        generator_model="llama-2-7b-chat",
        task_type="all",
        output=None,
    )

    with pytest.raises(
        builder.ArtifactValidationError,
        match=r"inventory mismatch.*missing=.*hypergraph_r1\.pt",
    ):
        validator.validate_directory(args)
