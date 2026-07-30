"""Fail-closed validation for full-context RAGTruth hypergraph artifacts."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
from pathlib import Path
from typing import Any

import torch

import build_ragtruth_hypergraphs as builder


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Verify exact sample coverage, extraction provenance, full-context "
            "token ids, and original all-layer/all-head tensor structure."
        )
    )
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--graph-dir", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "test"), required=True)
    parser.add_argument("--generator-model", default="llama-2-7b-chat")
    parser.add_argument(
        "--task-type",
        choices=("all", "QA", "Summary", "Data2txt"),
        default="all",
    )
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def _load_manifest(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"missing extraction manifest: {path}")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise TypeError(f"{path} is not a JSON object")
    return manifest


def _verify_hashes(spec: dict[str, Any], dataset_dir: Path, model_path: Path) -> None:
    expected_dataset_hashes = spec.get("dataset_files_sha256", {})
    for name in ("source_info.jsonl", "response.jsonl"):
        actual = builder._sha256_file(dataset_dir / name)
        if expected_dataset_hashes.get(name) != actual:
            raise builder.ArtifactValidationError(
                f"dataset hash mismatch for {name}"
            )

    expected_model_hashes = spec.get("model_files_sha256", {})
    actual_model_files = {
        path.name for path in model_path.iterdir() if path.is_file()
    }
    if set(expected_model_hashes) != actual_model_files:
        raise builder.ArtifactValidationError(
            "observer model/tokenizer root-file inventory changed"
        )
    for name, expected in expected_model_hashes.items():
        path = model_path / name
        if not path.is_file() or builder._sha256_file(path) != expected:
            raise builder.ArtifactValidationError(
                f"observer/tokenizer hash mismatch for {name}"
            )
    if spec.get("builder_sha256") != builder._sha256_file(
        Path(builder.__file__)
    ):
        raise builder.ArtifactValidationError(
            "builder source hash differs from the extraction manifest"
        )
    if spec.get("git_commit") != builder._git_revision(
        Path(builder.__file__).resolve().parent
    ):
        raise builder.ArtifactValidationError(
            "Git commit differs from the extraction manifest"
        )
    if spec.get("transformers_version") != importlib.metadata.version(
        "transformers"
    ):
        raise builder.ArtifactValidationError(
            "Transformers version differs from the extraction manifest"
        )
    if spec.get("tokenizers_version") != importlib.metadata.version(
        "tokenizers"
    ):
        raise builder.ArtifactValidationError(
            "tokenizers version differs from the extraction manifest"
        )


def validate_directory(args: argparse.Namespace) -> dict[str, Any]:
    dataset_dir = args.dataset_dir.resolve()
    model_path = args.model_path.resolve()
    graph_dir = args.graph_dir.resolve()
    manifest = _load_manifest(graph_dir / "manifest.json")
    if manifest.get("state") != "complete":
        raise builder.ArtifactValidationError(
            f"manifest state is {manifest.get('state')!r}, not 'complete'"
        )
    if not bool(manifest.get("complete_no_truncation")):
        raise builder.ArtifactValidationError(
            "manifest does not certify complete no-truncation extraction"
        )
    if Path(str(manifest.get("output_dir", ""))).resolve() != graph_dir:
        raise builder.ArtifactValidationError("manifest output_dir mismatch")

    spec = manifest.get("extraction_spec")
    if not isinstance(spec, dict):
        raise builder.ArtifactValidationError("manifest has no extraction spec")
    fingerprint = str(manifest.get("extraction_fingerprint", ""))
    if not fingerprint or builder._fingerprint(spec) != fingerprint:
        raise builder.ArtifactValidationError("manifest fingerprint is invalid")
    required_spec = {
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
        "split": args.split,
        "generator_model": args.generator_model,
        "task_type": args.task_type,
        "dataset_dir": str(dataset_dir),
        "model_path": str(model_path),
        "attn_implementation": "eager",
    }
    for key, expected in required_spec.items():
        if spec.get(key) != expected:
            raise builder.ArtifactValidationError(
                f"manifest spec {key}={spec.get(key)!r}, expected {expected!r}"
            )
    _verify_hashes(spec, dataset_dir, model_path)

    try:
        from transformers import AutoTokenizer
    except ImportError as error:
        raise RuntimeError("transformers is required for token audit") from error
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        use_fast=True,
        local_files_only=True,
    )
    if not getattr(tokenizer, "is_fast", False):
        raise RuntimeError("the observer model must provide a fast tokenizer")
    tokenizer_class = (
        f"{tokenizer.__class__.__module__}.{tokenizer.__class__.__qualname__}"
    )
    if spec.get("tokenizer_class") != tokenizer_class:
        raise builder.ArtifactValidationError(
            "tokenizer class differs from the extraction manifest"
        )

    samples = builder.load_ragtruth_samples(
        dataset_dir,
        split=args.split,
        generator_model=args.generator_model,
        task_type=args.task_type,
    )
    if not samples:
        raise builder.ArtifactValidationError("no expected RAGTruth samples")
    if int(manifest.get("raw_source_records", -1)) != len(
        builder._read_jsonl(dataset_dir / "source_info.jsonl")
    ):
        raise builder.ArtifactValidationError(
            "manifest raw source-record count is wrong"
        )
    if int(manifest.get("raw_response_records", -1)) != len(
        builder._read_jsonl(dataset_dir / "response.jsonl")
    ):
        raise builder.ArtifactValidationError(
            "manifest raw response-record count is wrong"
        )
    expected_paths = {
        f"hypergraph_{builder._safe_sample_name(sample['id'])}.pt": sample
        for sample in samples
    }
    if len(expected_paths) != len(samples):
        raise builder.ArtifactValidationError(
            "response ids collide after filename sanitization"
        )
    actual_paths = {path.name: path for path in graph_dir.glob("*.pt")}
    if actual_paths.keys() != expected_paths.keys():
        missing = sorted(expected_paths.keys() - actual_paths.keys())
        unexpected = sorted(actual_paths.keys() - expected_paths.keys())
        raise builder.ArtifactValidationError(
            f"graph inventory mismatch; missing={missing}, unexpected={unexpected}"
        )
    if int(manifest.get("matched_samples", -1)) != len(samples):
        raise builder.ArtifactValidationError("manifest matched-sample count is wrong")
    if manifest.get("response_ids") != [str(sample["id"]) for sample in samples]:
        raise builder.ArtifactValidationError(
            "manifest response-id inventory differs from the dataset"
        )
    if manifest.get("expected_files") != list(expected_paths):
        raise builder.ArtifactValidationError(
            "manifest expected-file inventory differs from the dataset"
        )
    if int(manifest.get("graph_files", -1)) != len(actual_paths):
        raise builder.ArtifactValidationError("manifest graph-file count is wrong")
    if int(manifest.get("saved", 0)) + int(
        manifest.get("resumed_valid", 0)
    ) != len(samples):
        raise builder.ArtifactValidationError(
            "manifest saved/resumed counts are incomplete"
        )
    stored_file_hashes = manifest.get("graph_files_sha256")
    if not isinstance(stored_file_hashes, dict):
        raise builder.ArtifactValidationError(
            "manifest has no graph-file hash inventory"
        )
    actual_file_hashes = {
        name: builder._sha256_file(path)
        for name, path in sorted(actual_paths.items())
    }
    if stored_file_hashes != actual_file_hashes:
        raise builder.ArtifactValidationError(
            "graph-file hashes differ from the extraction manifest"
        )

    expected_layers = int(spec["num_hidden_layers"])
    expected_heads = int(spec["num_attention_heads"])
    total_nodes = 0
    total_edges = 0
    total_incidences = 0
    min_tokens: int | None = None
    max_tokens = 0
    for name in sorted(expected_paths):
        sample = expected_paths[name]
        graph = torch.load(
            actual_paths[name],
            map_location="cpu",
            weights_only=True,
        )
        if not isinstance(graph, dict):
            raise builder.ArtifactValidationError(f"{name} is not a dictionary")
        token_ids, response_idx, y_token = builder.tokenize_ragtruth_sample(
            tokenizer,
            sample,
        )
        builder.validate_graph_artifact(
            graph,
            expected_fingerprint=fingerprint,
            expected_response_id=str(sample["id"]),
            expected_layers=expected_layers,
            expected_heads=expected_heads,
            expected_token_ids=token_ids,
            expected_y_token=y_token,
            expected_response_idx=response_idx,
            expected_source_id=str(sample["source_id"]),
            expected_split=args.split,
            expected_task_type=str(sample["task_type"]),
            expected_generator_model=args.generator_model,
            expected_tau=float(spec["tau"]),
        )
        if int(graph["response_idx"]) != response_idx:
            raise builder.ArtifactValidationError(
                f"{name}: response_idx differs from fresh tokenization"
            )
        num_tokens = int(token_ids.numel())
        num_edges = int(torch.as_tensor(graph["he_attr"]).size(0))
        num_incidences = int(
            torch.as_tensor(graph["he_incidence_index"]).size(1)
        )
        total_nodes += num_tokens
        total_edges += num_edges
        total_incidences += num_incidences
        min_tokens = num_tokens if min_tokens is None else min(min_tokens, num_tokens)
        max_tokens = max(max_tokens, num_tokens)

    return {
        "status": "pass",
        "graph_dir": str(graph_dir),
        "split": args.split,
        "extraction_fingerprint": fingerprint,
        "git_commit": spec["git_commit"],
        "transformers_version": spec["transformers_version"],
        "tokenizers_version": spec["tokenizers_version"],
        "manifest_sha256": builder._sha256_file(graph_dir / "manifest.json"),
        "graph_inventory_fingerprint": builder._fingerprint(
            actual_file_hashes
        ),
        "graph_files": len(actual_paths),
        "matched_samples": len(samples),
        "raw_source_records": int(manifest["raw_source_records"]),
        "raw_response_records": int(manifest["raw_response_records"]),
        "response_ids": [str(sample["id"]) for sample in samples],
        "invalid": 0,
        "truncated": 0,
        "input_policy": builder.INPUT_POLICY,
        "construction_policy": builder.CONSTRUCTION_POLICY,
        "quality_policy": builder.QUALITY_POLICY,
        "label_policy": builder.LABEL_POLICY,
        "num_attention_layers": expected_layers,
        "num_attention_heads": expected_heads,
        "node_feature_dim": expected_layers * expected_heads,
        "total_nodes": total_nodes,
        "total_hyperedges": total_edges,
        "total_incidences": total_incidences,
        "min_input_tokens": min_tokens,
        "max_input_tokens": max_tokens,
    }


def main() -> None:
    args = _parse_args()
    output_path = args.output or args.graph_dir / "validation_report.json"
    try:
        report = validate_directory(args)
    except BaseException as error:
        report = {
            "status": "fail",
            "graph_dir": str(args.graph_dir.resolve()),
            "split": args.split,
            "error": f"{type(error).__name__}: {error}",
        }
        output_path.parent.mkdir(parents=True, exist_ok=True)
        builder._atomic_json_dump(report, output_path)
        raise
    output_path.parent.mkdir(parents=True, exist_ok=True)
    builder._atomic_json_dump(report, output_path)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
