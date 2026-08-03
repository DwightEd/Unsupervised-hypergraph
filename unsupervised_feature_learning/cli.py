"""Command-line feature audit and one-class scoring pipeline."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import uuid
from pathlib import Path
from typing import Any

import torch

from .artifacts import (
    detector_from_artifact,
    load_detector_artifact,
    load_feature_artifact,
    require_matching_schema,
    save_detector_artifact,
    save_feature_artifact,
)
from .detectors import (
    DirectionalRobustEnsembleDetector,
    QuantileCalibrator,
    RobustDiagonalDetector,
    ShrinkageMahalanobisDetector,
)
from .features import ResponseFeatureExtractor
from .recipes import RAGTRUTH_ATTENTION_PATTERN_V1, build_directional_detector
from .schemas import get_feature_schema
from .splits import materialize_exploratory_splits, materialize_reference_splits
from .views import AttentionCacheView, HypergraphView

_GRAPH_FILE_CONTRACT_FIELDS = (
    "builder_schema",
    "input_policy",
    "construction_policy",
    "quality_policy",
    "label_policy",
    "was_truncated",
    "tau",
)
_CACHE_FILE_CONTRACT_FIELDS = (
    "attention_cache_schema",
    "input_policy",
    "was_truncated",
    "attention_floor",
    "cache_dtype",
)
_GRAPH_MANIFEST_CONTRACT_FIELDS = (
    "builder_schema",
    "builder_sha256",
    "input_policy",
    "construction_policy",
    "quality_policy",
    "label_policy",
    "system_prompt",
    "tokenization_policy",
    "truncation",
    "all_layers",
    "all_heads",
    "head_aggregation",
    "top_k",
    "tau_rule",
    "tau",
    "attention_source",
    "attention_cache_dtype",
    "attention_cache_floor",
    "model_files_sha256",
    "model_class",
    "tokenizer_class",
    "transformers_version",
    "tokenizers_version",
    "num_hidden_layers",
    "num_attention_heads",
    "max_position_embeddings",
    "dtype",
    "attn_implementation",
    "generator_model",
    "task_type",
    "torch_version",
)
_CACHE_MANIFEST_CONTRACT_FIELDS = (
    "attention_cache_schema",
    "cache_dtype",
    "attention_floor",
    "input_policy",
    "quality_policy",
    "label_policy",
    "system_prompt",
    "tokenization_policy",
    "truncation",
    "all_layers",
    "all_heads",
    "model_files_sha256",
    "model_class",
    "tokenizer_class",
    "transformers_version",
    "tokenizers_version",
    "num_hidden_layers",
    "num_attention_heads",
    "max_position_embeddings",
    "dtype",
    "attn_implementation",
    "generator_model",
    "task_type",
    "torch_version",
)


def _json_value(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            raise ValueError("contract metadata must be scalar")
        return _json_value(value.item())
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("contract metadata must be finite")
        return value
    raise ValueError(f"unsupported contract metadata type: {type(value).__name__}")


def _canonical_json_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            str(key): _canonical_json_value(item)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    if isinstance(value, (list, tuple)):
        return [_canonical_json_value(item) for item in value]
    return _json_value(value)


def _file_contract(
    raw: dict[str, Any],
    kind: str,
    *,
    allow_legacy: bool,
) -> dict[str, Any]:
    fields = (
        _GRAPH_FILE_CONTRACT_FIELDS if kind == "graph" else _CACHE_FILE_CONTRACT_FIELDS
    )
    missing = [name for name in fields if name not in raw]
    fingerprint_field = (
        "extraction_fingerprint" if kind == "graph" else "attention_cache_fingerprint"
    )
    if not allow_legacy and fingerprint_field not in raw:
        missing.append(fingerprint_field)
    if missing and not allow_legacy:
        raise ValueError(
            "formal artifact is missing extraction contract fields: "
            + ", ".join(missing)
        )
    values = {
        name: _canonical_json_value(raw[name]) if name in raw else "<missing>"
        for name in fields
    }
    if not allow_legacy:
        values["source_fingerprint"] = _canonical_json_value(raw[fingerprint_field])
    if not allow_legacy and bool(values["was_truncated"]):
        raise ValueError("formal extraction contract forbids truncated artifacts")
    return values


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return value


def _manifest_contract(input_dir: Path, kind: str) -> dict[str, Any]:
    manifest_path = input_dir / "manifest.json"
    if not manifest_path.is_file():
        raise ValueError(
            f"formal extraction requires {manifest_path}; use "
            "--allow-legacy-artifacts only for explicit legacy/synthetic audits"
        )
    manifest = _load_json(manifest_path)
    if manifest.get("state") != "complete":
        raise ValueError("formal extraction manifest state must be 'complete'")
    if kind == "graph":
        spec_name = "extraction_spec"
        fields = _GRAPH_MANIFEST_CONTRACT_FIELDS
        validation_path = input_dir / "validation_report.json"
        if not validation_path.is_file():
            raise ValueError("formal graph extraction requires validation_report.json")
        validation = _load_json(validation_path)
        if validation.get("status") != "pass":
            raise ValueError("formal graph validation report did not pass")
        expected_manifest_hash = validation.get("manifest_sha256")
        if expected_manifest_hash != _sha256_file(manifest_path):
            raise ValueError("validation report does not bind the current manifest")
    else:
        spec_name = "attention_cache_spec"
        fields = _CACHE_MANIFEST_CONTRACT_FIELDS
    spec = manifest.get(spec_name)
    if not isinstance(spec, dict):
        raise ValueError(f"formal manifest has no {spec_name} dictionary")
    fingerprint_field = (
        "extraction_fingerprint" if kind == "graph" else "attention_cache_fingerprint"
    )
    if manifest.get(fingerprint_field) != _builder_fingerprint(spec):
        raise ValueError("formal manifest fingerprint does not match its full spec")
    missing = [name for name in fields if name not in spec]
    if missing:
        raise ValueError(
            "formal manifest is missing compatibility fields: " + ", ".join(missing)
        )
    return {name: _canonical_json_value(spec[name]) for name in fields}


def _directory_contract(
    input_dir: Path,
    kind: str,
    file_contract: dict[str, Any],
    *,
    allow_legacy: bool,
) -> dict[str, Any]:
    if allow_legacy:
        return {
            "mode": "legacy-explicit",
            "kind": kind,
            "file_contract": file_contract,
        }
    manifest = _load_json(input_dir / "manifest.json")
    manifest_fingerprint_field = (
        "extraction_fingerprint" if kind == "graph" else "attention_cache_fingerprint"
    )
    if file_contract.get("source_fingerprint") != manifest.get(
        manifest_fingerprint_field
    ):
        raise ValueError("artifact fingerprint does not match its formal manifest")
    normalized_file_contract = dict(file_contract)
    normalized_file_contract.pop("source_fingerprint")
    observer_contract = _manifest_contract(input_dir, kind)
    for field in set(normalized_file_contract) & set(observer_contract):
        if normalized_file_contract[field] != observer_contract[field]:
            raise ValueError(
                f"artifact {field} does not match its formal manifest spec"
            )
    if bool(normalized_file_contract["was_truncated"]) != bool(
        observer_contract["truncation"]
    ):
        raise ValueError("artifact truncation flag does not match its manifest spec")
    return {
        "mode": "formal-validated",
        "kind": kind,
        "file_contract": normalized_file_contract,
        "observer_contract": observer_contract,
    }


def _validate_directory_inventory(
    input_dir: Path,
    kind: str,
    ordered_samples: list[dict[str, str]],
    *,
    allow_legacy: bool,
):
    if allow_legacy:
        return
    manifest = _load_json(input_dir / "manifest.json")
    actual_hashes = {
        row["relative_path"]: row["file_sha256"] for row in ordered_samples
    }
    if kind == "graph":
        stored_hashes = manifest.get("graph_files_sha256")
        if stored_hashes != actual_hashes:
            raise ValueError("graph files differ from the formal manifest inventory")
    else:
        stored_hashes = manifest.get("cache_files_sha256")
        if stored_hashes != actual_hashes:
            raise ValueError("cache files differ from the formal manifest inventory")
        if manifest.get("cache_file_names") != sorted(actual_hashes):
            raise ValueError("cache files differ from the formal manifest inventory")
        if int(manifest.get("cache_files", -1)) != len(actual_hashes):
            raise ValueError("cache file count differs from the formal manifest")


def _safe_graph_load(path: Path) -> dict[str, Any]:
    raw = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(raw, dict):
        raise TypeError(f"{path} does not contain a tensor dictionary")
    return raw


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_json(value: Any) -> str:
    payload = json.dumps(
        value,
        ensure_ascii=True,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _builder_fingerprint(value: dict[str, Any]) -> str:
    """Match build_ragtruth_hypergraphs._fingerprint exactly."""

    payload = json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _update_semantic_tensor_digest(
    digest: Any,
    name: str,
    value: Any,
):
    tensor = torch.as_tensor(value).detach().cpu().contiguous()
    if tensor.is_floating_point():
        tensor = tensor.to(torch.float32)
        semantic_dtype = "float32"
    else:
        tensor = tensor.to(torch.int64)
        semantic_dtype = "int64"
    header = json.dumps(
        {
            "name": name,
            "dtype": semantic_dtype,
            "shape": list(tensor.shape),
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    digest.update(len(header).to_bytes(8, "big"))
    digest.update(header)
    digest.update(tensor.numpy().tobytes(order="C"))


def _semantic_content_sha256(raw: dict[str, Any], kind: str) -> str:
    """Hash only model-observed sample content, excluding IDs and labels."""

    digest = hashlib.sha256()
    digest.update(f"response-semantic-content-v1\0{kind}\0".encode("ascii"))
    if "token_ids" in raw:
        _update_semantic_tensor_digest(digest, "token_ids", raw["token_ids"])
    else:
        digest.update(b"token_ids:<missing>")
    if kind == "graph":
        view = HypergraphView.from_object(raw)
        _update_semantic_tensor_digest(digest, "x", view.x)
        _update_semantic_tensor_digest(digest, "incidence", view.incidence)
        _update_semantic_tensor_digest(digest, "edge_attr", view.edge_attr)
        _update_semantic_tensor_digest(digest, "edge_mark", view.edge_mark)
        _update_semantic_tensor_digest(digest, "member_counts", view.member_counts)
        layout = (
            None
            if view.layout is None
            else {"layers": view.layout.layers, "heads": view.layout.heads}
        )
        scalar_contract = {"response_idx": view.response_idx, "layout": layout}
    else:
        view = AttentionCacheView.from_object(raw)
        _update_semantic_tensor_digest(digest, "diagonal", view.diagonal)
        _update_semantic_tensor_digest(digest, "row_ptr", view.row_ptr)
        _update_semantic_tensor_digest(digest, "columns", view.columns)
        _update_semantic_tensor_digest(digest, "values", view.values)
        scalar_contract = {
            "response_idx": view.response_idx,
            "layers": view.layout.layers,
            "heads": view.layout.heads,
            "attention_floor_hex": float(view.attention_floor).hex(),
        }
    digest.update(
        json.dumps(
            scalar_contract,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("ascii")
    )
    return digest.hexdigest()


def _atomic_write(path: Path, payload: bytes):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_bytes(payload)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _write_json(path: Path, value: Any):
    payload = (
        json.dumps(
            value,
            ensure_ascii=False,
            allow_nan=False,
            indent=2,
            sort_keys=True,
        )
        + "\n"
    ).encode("utf-8")
    _atomic_write(path, payload)


def _jsonl_payload(rows: list[dict[str, Any]]) -> bytes:
    return "".join(
        json.dumps(
            row,
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        + "\n"
        for row in rows
    ).encode("utf-8")


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> str:
    payload = _jsonl_payload(rows)
    _atomic_write(path, payload)
    return hashlib.sha256(payload).hexdigest()


def _read_index(
    path: Path,
    expected_rows: int,
    *,
    expected_sha256: str,
) -> list[dict[str, Any]]:
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != expected_sha256:
        raise ValueError("feature index digest does not match its feature artifact")
    records = [
        json.loads(line)
        for line in payload.decode("utf-8").splitlines()
        if line.strip()
    ]
    if len(records) != expected_rows:
        raise ValueError("feature index row count does not match feature values")
    for row_index, record in enumerate(records):
        if set(record) != {"row", "relative_path"} or record["row"] != row_index:
            raise ValueError("feature index has an invalid row contract")
    return records


def _extract(args: argparse.Namespace) -> int:
    input_dir = Path(args.input_dir).resolve()
    output = Path(args.output).resolve()
    index_output = Path(args.index_output).resolve()
    files = sorted(
        path
        for path in input_dir.rglob("*.pt")
        if path.resolve() not in {output, index_output}
    )
    if not files:
        raise ValueError(f"no .pt files found under {input_dir}")
    extractor = ResponseFeatureExtractor(args.schema, tau=args.tau)
    vectors = []
    index_rows = []
    ordered_samples = []
    expected_file_contract = None
    for row, path in enumerate(files):
        raw = _safe_graph_load(path)
        file_contract = _file_contract(
            raw,
            args.kind,
            allow_legacy=args.allow_legacy_artifacts,
        )
        if expected_file_contract is None:
            expected_file_contract = file_contract
        elif file_contract != expected_file_contract:
            raise ValueError(
                f"mixed extraction contracts: {path} differs from the first input"
            )
        vectors.append(extractor.transform_one(raw, kind=args.kind).values)
        relative_path = path.relative_to(input_dir).as_posix()
        index_rows.append({"row": row, "relative_path": relative_path})
        ordered_samples.append(
            {"relative_path": relative_path, "file_sha256": _sha256_file(path)}
        )
    assert expected_file_contract is not None
    _validate_directory_inventory(
        input_dir,
        args.kind,
        ordered_samples,
        allow_legacy=args.allow_legacy_artifacts,
    )
    extraction_contract = _directory_contract(
        input_dir,
        args.kind,
        expected_file_contract,
        allow_legacy=args.allow_legacy_artifacts,
    )
    values = torch.stack(vectors)
    config: dict[str, Any] = {"kind": args.kind}
    if args.tau is not None:
        config["tau"] = float(args.tau)
    index_payload = _jsonl_payload(index_rows)
    index_sha256 = hashlib.sha256(index_payload).hexdigest()
    save_feature_artifact(
        output,
        values=values,
        schema=extractor.schema,
        config=config,
        extraction_contract=extraction_contract,
        index_sha256=index_sha256,
        ordered_sample_sha256=_sha256_json(ordered_samples),
    )
    _atomic_write(index_output, index_payload)
    print(
        json.dumps(
            {
                "state": "complete",
                "samples": len(files),
                "dimension": extractor.schema.dimension,
                "schema_id": extractor.schema.schema_id,
                "output": str(output),
                "index_output": str(index_output),
            },
            sort_keys=True,
        )
    )
    return 0


def _inspect(args: argparse.Namespace) -> int:
    artifact = load_feature_artifact(args.features)
    values = artifact["values"].to(torch.float64)
    rows = []
    for index, name in enumerate(artifact["feature_names"]):
        column = values[:, index]
        quantiles = torch.quantile(
            column,
            torch.tensor([0.10, 0.50, 0.90], dtype=torch.float64),
        )
        rows.append(
            {
                "name": name,
                "mean": float(column.mean()),
                "std": float(column.std(unbiased=False)),
                "q10": float(quantiles[0]),
                "q50": float(quantiles[1]),
                "q90": float(quantiles[2]),
                "zero_fraction": float((column == 0).to(torch.float64).mean()),
            }
        )
    summary = {
        "artifact_type": "feature_summary_v1",
        "schema_id": artifact["schema_id"],
        "schema_sha256": artifact["schema_sha256"],
        "rows": int(values.size(0)),
        "dimensions": int(values.size(1)),
        "constant_dimensions": sum(row["std"] == 0.0 for row in rows),
        "features": rows,
    }
    _write_json(Path(args.output), summary)
    return 0


def _binary_auc(values: torch.Tensor, labels: torch.Tensor) -> float:
    """Mann-Whitney AUROC with average ranks for tied feature values."""

    order = torch.argsort(values, stable=True)
    sorted_values = values[order]
    ranks = torch.arange(1, values.numel() + 1, dtype=torch.float64)
    start = 0
    while start < sorted_values.numel():
        end = start + 1
        while end < sorted_values.numel() and bool(
            sorted_values[end] == sorted_values[start]
        ):
            end += 1
        ranks[start:end] = ranks[start:end].mean()
        start = end
    original_ranks = torch.empty_like(ranks)
    original_ranks[order] = ranks
    positive_count = int(labels.sum())
    negative_count = labels.numel() - positive_count
    rank_sum = original_ranks[labels].sum()
    auc = (rank_sum - positive_count * (positive_count + 1) / 2) / (
        positive_count * negative_count
    )
    return float(auc)


def _average_precision(values: torch.Tensor, labels: torch.Tensor) -> float:
    """Average precision with tied scores evaluated at distinct thresholds."""

    order = torch.argsort(values, descending=True, stable=True)
    sorted_values = values[order]
    sorted_labels = labels[order].to(torch.float64)
    true_positives = sorted_labels.cumsum(dim=0)
    positions = torch.arange(1, values.numel() + 1, dtype=torch.float64)
    threshold_ends = torch.ones(values.numel(), dtype=torch.bool)
    if values.numel() > 1:
        threshold_ends[:-1] = sorted_values[:-1] != sorted_values[1:]
    precision = true_positives[threshold_ends] / positions[threshold_ends]
    recall = true_positives[threshold_ends] / labels.sum()
    previous_recall = torch.cat(
        [torch.zeros(1, dtype=torch.float64), recall[:-1]]
    )
    return float(((recall - previous_recall) * precision).sum())


def _score_metrics(values: torch.Tensor, labels: torch.Tensor) -> dict[str, float]:
    return {
        "auroc": _binary_auc(values, labels),
        "average_precision": _average_precision(values, labels),
    }


def _evaluation_response_label(raw: dict[str, Any], raw_path: Path) -> bool:
    if "response_label" in raw:
        label = _json_value(raw["response_label"])
        if label not in (0, 1, False, True):
            raise ValueError("response_label must be binary for post-hoc evaluation")
        return bool(label)
    if "y_token" in raw and "response_idx" in raw:
        labels = torch.as_tensor(raw["y_token"]).detach().cpu().flatten()
        response_idx = int(_json_value(raw["response_idx"]))
        if labels.numel() <= response_idx or not torch.isfinite(labels).all():
            raise ValueError("y_token cannot derive a response-level audit label")
        if bool(((labels != 0) & (labels != 1)).any()):
            raise ValueError("y_token must be binary for post-hoc evaluation")
        return bool(labels[response_idx:].any())
    raise KeyError(
        f"{raw_path} has neither response_label nor y_token for post-hoc evaluation"
    )


def _compare(args: argparse.Namespace) -> int:
    """Post-hoc label audit kept separate from extraction, fit, and scoring."""

    artifact = load_feature_artifact(args.features)
    values = artifact["values"].to(torch.float64)
    index_rows = _read_index(
        Path(args.index),
        values.size(0),
        expected_sha256=artifact["index_sha256"],
    )
    input_dir = Path(args.input_dir).resolve()
    labels = []
    ordered_samples = []
    for record in index_rows:
        raw_path = (input_dir / record["relative_path"]).resolve()
        if not raw_path.is_relative_to(input_dir):
            raise ValueError("feature index path escapes the declared input directory")
        raw = _safe_graph_load(raw_path)
        labels.append(_evaluation_response_label(raw, raw_path))
        ordered_samples.append(
            {
                "relative_path": record["relative_path"],
                "file_sha256": _sha256_file(raw_path),
            }
        )
    if _sha256_json(ordered_samples) != artifact["ordered_sample_sha256"]:
        raise ValueError("raw sample content does not match the feature artifact")
    label_tensor = torch.tensor(labels, dtype=torch.bool)
    positive_count = int(label_tensor.sum())
    negative_count = label_tensor.numel() - positive_count
    if positive_count == 0 or negative_count == 0:
        raise ValueError("post-hoc comparison requires both response_label classes")

    comparisons = []
    for index, name in enumerate(artifact["feature_names"]):
        column = values[:, index]
        positive = column[label_tensor]
        negative = column[~label_tensor]
        mean_difference = float(positive.mean() - negative.mean())
        if positive_count + negative_count > 2:
            pooled_variance = (
                (positive - positive.mean()).square().sum()
                + (negative - negative.mean()).square().sum()
            ) / (positive_count + negative_count - 2)
        else:
            pooled_variance = torch.tensor(0.0, dtype=torch.float64)
        pooled_scale = float(pooled_variance.clamp_min(0.0).sqrt())
        comparison = {
            "name": name,
            "label_zero_mean": float(negative.mean()),
            "label_one_mean": float(positive.mean()),
            "mean_difference_label_one_minus_zero": mean_difference,
            "median_difference_label_one_minus_zero": float(
                torch.quantile(positive, 0.5) - torch.quantile(negative, 0.5)
            ),
            "standardized_mean_difference": (
                mean_difference / pooled_scale if pooled_scale > 0.0 else None
            ),
            "auc_higher_values_predict_label_one": _binary_auc(column, label_tensor),
        }
        comparisons.append(comparison)
    ranking = sorted(
        comparisons,
        key=lambda row: abs(row["auc_higher_values_predict_label_one"] - 0.5),
        reverse=True,
    )
    report = {
        "artifact_type": "posthoc_feature_comparison_v1",
        "label_use": "evaluation_only",
        "label_field": "response_label_or_response_y_token_any",
        "declared_label_semantics": args.label_semantics,
        "label_zero_semantics": "correct/non-hallucinated",
        "label_one_semantics": (
            "hallucinated"
            if args.label_semantics == "hallucination"
            else "model-response-incorrect"
        ),
        "negative_count": negative_count,
        "positive_count": positive_count,
        "schema_id": artifact["schema_id"],
        "schema_sha256": artifact["schema_sha256"],
        "features": comparisons,
        "ranked_feature_names": [row["name"] for row in ranking],
    }
    _write_json(Path(args.output), report)
    return 0


def _compare_scores(args: argparse.Namespace) -> int:
    """Join labels only after schema-bound score generation has completed."""

    features = load_feature_artifact(args.features)
    index_rows = _read_index(
        Path(args.index),
        features["values"].size(0),
        expected_sha256=features["index_sha256"],
    )
    try:
        score_rows = [
            json.loads(line)
            for line in Path(args.scores).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError("invalid score JSONL") from error
    if len(score_rows) != len(index_rows) or not all(
        isinstance(row, dict) for row in score_rows
    ):
        raise ValueError("score rows do not match the feature index")

    input_dir = Path(args.input_dir).resolve()
    labels = []
    scores = []
    components: dict[str, list[float]] | None = None
    component_mode: bool | None = None
    ordered_samples = []
    for row_index, (score_row, index_row) in enumerate(
        zip(score_rows, index_rows, strict=True)
    ):
        if score_row.get("row") != row_index or score_row.get(
            "relative_path"
        ) != index_row.get("relative_path"):
            raise ValueError("score row order differs from the feature index")
        try:
            score = float(score_row["anomaly_score"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("score row has no numeric anomaly_score") from error
        if not math.isfinite(score):
            raise ValueError("anomaly scores must be finite")
        raw_path = (input_dir / index_row["relative_path"]).resolve()
        if not raw_path.is_relative_to(input_dir):
            raise ValueError("score path escapes the declared input directory")
        raw = _safe_graph_load(raw_path)
        labels.append(_evaluation_response_label(raw, raw_path))
        scores.append(score)
        ordered_samples.append(
            {
                "relative_path": index_row["relative_path"],
                "file_sha256": _sha256_file(raw_path),
            }
        )

        raw_components = score_row.get("anomaly_components")
        has_components = raw_components is not None
        if component_mode is None:
            component_mode = has_components
        elif component_mode != has_components:
            raise ValueError("score rows have inconsistent component fields")
        if raw_components is None:
            continue
        if not isinstance(raw_components, dict) or not raw_components:
            raise ValueError("anomaly_components must be a non-empty dictionary")
        if components is None:
            components = {str(name): [] for name in raw_components}
        if set(raw_components) != set(components):
            raise ValueError("score rows have inconsistent component names")
        for name, values in components.items():
            try:
                value = float(raw_components[name])
            except (TypeError, ValueError) as error:
                raise ValueError("component scores must be numeric") from error
            if not math.isfinite(value):
                raise ValueError("component scores must be finite")
            values.append(value)

    if _sha256_json(ordered_samples) != features["ordered_sample_sha256"]:
        raise ValueError("raw sample content does not match the feature artifact")
    label_tensor = torch.tensor(labels, dtype=torch.bool)
    positive_count = int(label_tensor.sum())
    negative_count = label_tensor.numel() - positive_count
    if positive_count == 0 or negative_count == 0:
        raise ValueError("post-hoc score comparison requires both label classes")
    score_tensor = torch.tensor(scores, dtype=torch.float64)
    component_metrics = {
        name: _score_metrics(torch.tensor(values, dtype=torch.float64), label_tensor)
        for name, values in (components or {}).items()
    }
    report = {
        "artifact_type": "posthoc_score_comparison_v1",
        "label_use": "evaluation_only",
        "declared_label_semantics": args.label_semantics,
        "label_zero_semantics": "correct/non-hallucinated",
        "label_one_semantics": (
            "hallucinated"
            if args.label_semantics == "hallucination"
            else "model-response-incorrect"
        ),
        "negative_count": negative_count,
        "positive_count": positive_count,
        "overall": _score_metrics(score_tensor, label_tensor),
        "components": component_metrics,
        "feature_schema_id": features["schema_id"],
        "feature_schema_sha256": features["schema_sha256"],
    }
    _write_json(Path(args.output), report)
    return 0


def _fit(args: argparse.Namespace) -> int:
    artifact = load_feature_artifact(args.features)
    if args.detector == "robust-diagonal":
        detector = RobustDiagonalDetector(eps=args.eps)
    elif args.detector == "shrinkage-mahalanobis":
        detector = ShrinkageMahalanobisDetector(
            shrinkage=args.shrinkage,
            eps=args.eps,
        )
    else:
        schema = get_feature_schema(
            artifact["schema_id"],
            tau=artifact["config"].get("tau"),
        )
        detector = build_directional_detector(
            schema,
            recipe_id=args.directional_recipe,
            eps=args.eps,
        )
    detector.fit(artifact["values"])
    save_detector_artifact(
        args.output,
        detector=detector,
        schema_sha256=artifact["schema_sha256"],
        schema_id=artifact["schema_id"],
        reference_assumption=args.reference_assumption,
        extraction_contract=artifact["extraction_contract"],
    )
    return 0


def _calibrate(args: argparse.Namespace) -> int:
    detector_artifact = load_detector_artifact(args.detector)
    features = load_feature_artifact(args.features)
    require_matching_schema(features, detector_artifact)
    detector = detector_from_artifact(detector_artifact)
    scores = detector.score_samples(features["values"])
    calibrator = QuantileCalibrator().fit(scores, quantile=args.quantile)
    save_detector_artifact(
        args.output,
        detector=detector,
        schema_sha256=detector_artifact["schema_sha256"],
        schema_id=detector_artifact["schema_id"],
        reference_assumption=detector_artifact["reference_assumption"],
        extraction_contract=detector_artifact["extraction_contract"],
        calibration={
            "quantile": float(calibrator.quantile),
            "threshold": float(calibrator.threshold),
        },
    )
    return 0


def _score(args: argparse.Namespace) -> int:
    detector_artifact = load_detector_artifact(args.detector)
    features = load_feature_artifact(args.features)
    require_matching_schema(features, detector_artifact)
    detector = detector_from_artifact(detector_artifact)
    scores = detector.score_samples(features["values"])
    component_scores = (
        detector.score_components(features["values"])
        if isinstance(detector, DirectionalRobustEnsembleDetector)
        else None
    )
    index_rows = (
        _read_index(
            Path(args.index),
            scores.numel(),
            expected_sha256=features["index_sha256"],
        )
        if args.index is not None
        else [{"row": row} for row in range(scores.numel())]
    )
    calibration = detector_artifact["calibration"]
    rows = []
    for row_index, (row, score) in enumerate(
        zip(index_rows, scores.tolist(), strict=True)
    ):
        result = dict(row)
        result["anomaly_score"] = float(score)
        if component_scores is not None:
            result["anomaly_components"] = {
                name: float(values[row_index])
                for name, values in component_scores.items()
            }
        if calibration is not None:
            result["is_anomaly"] = bool(score > calibration["threshold"])
        rows.append(result)
    _write_jsonl(Path(args.output), rows)
    return 0


def _identifier_digest(namespace: str, value: Any) -> str:
    scalar = _json_value(value)
    return hashlib.sha256(f"{namespace}\0{scalar}".encode("utf-8")).hexdigest()


def _scan_split_directory(
    directory: Path,
    *,
    kind: str,
    allow_legacy: bool,
) -> dict[str, Any]:
    files = sorted(directory.rglob("*.pt"))
    if not files:
        raise ValueError(f"no .pt files found under split directory {directory}")
    sample_ids = set()
    group_ids = set()
    file_hashes = set()
    semantic_content_hashes = set()
    expected_file_contract = None
    ordered_samples = []
    for path in files:
        raw = _safe_graph_load(path)
        file_contract = _file_contract(
            raw,
            kind,
            allow_legacy=allow_legacy,
        )
        if expected_file_contract is None:
            expected_file_contract = file_contract
        elif file_contract != expected_file_contract:
            raise ValueError(f"mixed extraction contracts inside {directory}")
        if "response_id" not in raw or "source_id" not in raw:
            raise ValueError(
                "split integrity requires response_id and source_id sidecar metadata"
            )
        sample_id = _identifier_digest("response_id", raw["response_id"])
        if sample_id in sample_ids:
            raise ValueError(f"duplicate response_id inside {directory}")
        sample_ids.add(sample_id)
        for field in ("source_id", "pair_id", "group_id"):
            if field in raw:
                group_ids.add(_identifier_digest(field, raw[field]))
        file_hash = _sha256_file(path)
        file_hashes.add(file_hash)
        semantic_content_hashes.add(_semantic_content_sha256(raw, kind))
        ordered_samples.append(
            {
                "relative_path": path.relative_to(directory).as_posix(),
                "file_sha256": file_hash,
            }
        )
    assert expected_file_contract is not None
    _validate_directory_inventory(
        directory,
        kind,
        ordered_samples,
        allow_legacy=allow_legacy,
    )
    return {
        "sample_ids": sample_ids,
        "group_ids": group_ids,
        "file_hashes": file_hashes,
        "semantic_content_hashes": semantic_content_hashes,
        "ordered_sample_sha256": _sha256_json(ordered_samples),
        "contract": _directory_contract(
            directory,
            kind,
            expected_file_contract,
            allow_legacy=allow_legacy,
        ),
        "files": len(files),
    }


def _check_splits(args: argparse.Namespace) -> int:
    directories = {
        "fit": Path(args.fit_dir).resolve(),
        "calibration": Path(args.calibration_dir).resolve(),
        "test": Path(args.test_dir).resolve(),
    }
    if len(set(directories.values())) != 3:
        raise ValueError("fit/calibration/test must be distinct resolved directories")
    scans = {
        name: _scan_split_directory(
            directory,
            kind=args.kind,
            allow_legacy=args.allow_legacy_artifacts,
        )
        for name, directory in directories.items()
    }
    first_contract = scans["fit"]["contract"]
    for name in ("calibration", "test"):
        if scans[name]["contract"] != first_contract:
            raise ValueError(f"{name} extraction contract differs from fit")

    overlap_counts = {}
    for left, right in (
        ("fit", "calibration"),
        ("fit", "test"),
        ("calibration", "test"),
    ):
        sample_overlap = scans[left]["sample_ids"] & scans[right]["sample_ids"]
        group_overlap = scans[left]["group_ids"] & scans[right]["group_ids"]
        file_overlap = scans[left]["file_hashes"] & scans[right]["file_hashes"]
        semantic_content_overlap = (
            scans[left]["semantic_content_hashes"]
            & scans[right]["semantic_content_hashes"]
        )
        overlap_counts[f"{left}_{right}"] = len(
            sample_overlap | group_overlap | file_overlap | semantic_content_overlap
        )
        if sample_overlap:
            raise ValueError(f"sample overlap detected between {left} and {right}")
        if group_overlap:
            raise ValueError(f"group overlap detected between {left} and {right}")
        if file_overlap:
            raise ValueError(f"content overlap detected between {left} and {right}")
        if semantic_content_overlap:
            raise ValueError(
                f"semantic content overlap detected between {left} and {right}"
            )
    report = {
        "artifact_type": "split_integrity_v1",
        "status": "pass",
        "kind": args.kind,
        "legacy_mode": bool(args.allow_legacy_artifacts),
        "directories": {name: str(path) for name, path in directories.items()},
        "file_counts": {name: scan["files"] for name, scan in scans.items()},
        "ordered_sample_sha256": {
            name: scan["ordered_sample_sha256"] for name, scan in scans.items()
        },
        "extraction_contract": first_contract,
        "overlap_counts": overlap_counts,
    }
    _write_json(Path(args.output), report)
    return 0


def _verify_split_features(args: argparse.Namespace) -> int:
    """Bind the pre-extraction leakage check to the exact feature inputs."""

    split_report_path = Path(args.split_report).resolve()
    split_report = _load_json(split_report_path)
    if (
        split_report.get("artifact_type") != "split_integrity_v1"
        or split_report.get("status") != "pass"
    ):
        raise ValueError(
            "pre-extraction split report is not a passing integrity report"
        )
    expected_digests = split_report.get("ordered_sample_sha256")
    expected_counts = split_report.get("file_counts")
    expected_contract = split_report.get("extraction_contract")
    if not isinstance(expected_digests, dict) or not isinstance(expected_counts, dict):
        raise ValueError("pre-extraction split report is missing sample bindings")

    feature_paths = {
        "fit": Path(args.fit_features).resolve(),
        "calibration": Path(args.calibration_features).resolve(),
        "test": Path(args.test_features).resolve(),
    }
    feature_records = {}
    expected_schema = None
    for name, path in feature_paths.items():
        artifact = load_feature_artifact(path)
        if artifact["ordered_sample_sha256"] != expected_digests.get(name):
            raise ValueError(
                f"{name} features do not match the pre-extraction split report"
            )
        if artifact["extraction_contract"] != expected_contract:
            raise ValueError(
                f"{name} feature contract differs from the pre-extraction split report"
            )
        if artifact["config"]["kind"] != split_report.get("kind"):
            raise ValueError(f"{name} feature kind differs from the split report")
        if int(artifact["values"].size(0)) != int(expected_counts.get(name, -1)):
            raise ValueError(f"{name} feature row count differs from the split report")
        schema_key = (artifact["schema_id"], artifact["schema_sha256"])
        if expected_schema is None:
            expected_schema = schema_key
        elif schema_key != expected_schema:
            raise ValueError("fit/calibration/test feature schemas do not match")
        feature_records[name] = {
            "path": str(path),
            "file_sha256": _sha256_file(path),
            "ordered_sample_sha256": artifact["ordered_sample_sha256"],
            "rows": int(artifact["values"].size(0)),
        }
    result = {
        "artifact_type": "split_feature_binding_v1",
        "status": "pass",
        "split_integrity_path": str(split_report_path),
        "split_integrity_sha256": _sha256_file(split_report_path),
        "schema_id": expected_schema[0],
        "schema_sha256": expected_schema[1],
        "features": feature_records,
    }
    _write_json(Path(args.output), result)
    return 0


def _materialize_reference_splits(args: argparse.Namespace) -> int:
    result = materialize_reference_splits(
        args.source_dir,
        args.fit_dir,
        args.calibration_dir,
        kind=args.kind,
        calibration_fraction=args.calibration_fraction,
        seed=args.seed,
        file_mode=args.file_mode,
    )
    _write_json(Path(args.output), result)
    return 0


def _materialize_exploratory_splits(args: argparse.Namespace) -> int:
    result = materialize_exploratory_splits(
        args.source_dir,
        args.fit_dir,
        args.calibration_dir,
        args.test_dir,
        calibration_fraction=args.calibration_fraction,
        test_fraction=args.test_fraction,
        seed=args.seed,
        file_mode=args.file_mode,
    )
    _write_json(Path(args.output), result)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Label-isolated attention-hypergraph feature learning"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    extract = subparsers.add_parser("extract", help="extract fixed-width features")
    extract.add_argument("--input-dir", required=True)
    extract.add_argument("--kind", required=True, choices=("graph", "cache"))
    extract.add_argument(
        "--schema",
        required=True,
        choices=("graph_core_v1", "graph_depth6_v1", "cache_enriched_v1"),
    )
    extract.add_argument("--tau", type=float)
    extract.add_argument("--output", required=True)
    extract.add_argument("--index-output", required=True)
    extract.add_argument(
        "--allow-legacy-artifacts",
        action="store_true",
        help="explicitly bypass formal manifest/validation provenance checks",
    )
    extract.set_defaults(handler=_extract)

    inspect = subparsers.add_parser("inspect", help="summarize unlabeled features")
    inspect.add_argument("--features", required=True)
    inspect.add_argument("--output", required=True)
    inspect.set_defaults(handler=_inspect)

    compare = subparsers.add_parser(
        "compare",
        help="post-hoc feature/label comparison; never called by fit or score",
    )
    compare.add_argument("--features", required=True)
    compare.add_argument("--index", required=True)
    compare.add_argument("--input-dir", required=True)
    compare.add_argument(
        "--label-semantics",
        required=True,
        choices=("hallucination", "model-response-incorrect"),
        help="explicit meaning of response_label=1; raw BoolQ polarity is invalid",
    )
    compare.add_argument("--output", required=True)
    compare.set_defaults(handler=_compare)

    compare_scores = subparsers.add_parser(
        "compare-scores",
        help="post-hoc score/label evaluation; never called by fit or score",
    )
    compare_scores.add_argument("--scores", required=True)
    compare_scores.add_argument("--features", required=True)
    compare_scores.add_argument("--index", required=True)
    compare_scores.add_argument("--input-dir", required=True)
    compare_scores.add_argument(
        "--label-semantics",
        required=True,
        choices=("hallucination", "model-response-incorrect"),
    )
    compare_scores.add_argument("--output", required=True)
    compare_scores.set_defaults(handler=_compare_scores)

    fit = subparsers.add_parser("fit", help="fit a one-class reference model")
    fit.add_argument("--features", required=True)
    fit.add_argument(
        "--detector",
        required=True,
        choices=(
            "robust-diagonal",
            "shrinkage-mahalanobis",
            "directional-robust-ensemble",
        ),
    )
    fit.add_argument(
        "--directional-recipe",
        choices=(RAGTRUTH_ATTENTION_PATTERN_V1,),
        default=RAGTRUTH_ATTENTION_PATTERN_V1,
    )
    fit.add_argument("--shrinkage", type=float, default=0.1)
    fit.add_argument("--eps", type=float, default=1e-5)
    fit.add_argument(
        "--reference-assumption",
        required=True,
        choices=("clean-reference", "mostly-normal"),
        help="claim recorded in the artifact; neither choice is prevalence-free",
    )
    fit.add_argument("--output", required=True)
    fit.set_defaults(handler=_fit)

    calibrate = subparsers.add_parser(
        "calibrate", help="fit an unlabeled quantile on a separate reference split"
    )
    calibrate.add_argument("--detector", required=True)
    calibrate.add_argument("--features", required=True)
    calibrate.add_argument("--quantile", type=float, default=0.95)
    calibrate.add_argument("--output", required=True)
    calibrate.set_defaults(handler=_calibrate)

    score = subparsers.add_parser("score", help="score features without reading labels")
    score.add_argument("--detector", required=True)
    score.add_argument("--features", required=True)
    score.add_argument("--index")
    score.add_argument("--output", required=True)
    score.set_defaults(handler=_score)

    check_splits = subparsers.add_parser(
        "check-splits",
        help="verify resolved paths and sample/group/content disjointness",
    )
    check_splits.add_argument("--fit-dir", required=True)
    check_splits.add_argument("--calibration-dir", required=True)
    check_splits.add_argument("--test-dir", required=True)
    check_splits.add_argument("--kind", required=True, choices=("graph", "cache"))
    check_splits.add_argument("--output", required=True)
    check_splits.add_argument("--allow-legacy-artifacts", action="store_true")
    check_splits.set_defaults(handler=_check_splits)

    verify_splits = subparsers.add_parser(
        "verify-split-features",
        help="bind a pre-extraction split check to three feature artifacts",
    )
    verify_splits.add_argument("--split-report", required=True)
    verify_splits.add_argument("--fit-features", required=True)
    verify_splits.add_argument("--calibration-features", required=True)
    verify_splits.add_argument("--test-features", required=True)
    verify_splits.add_argument("--output", required=True)
    verify_splits.set_defaults(handler=_verify_split_features)

    materialize = subparsers.add_parser(
        "materialize-reference-splits",
        help="partition one formal train directory by source_id",
    )
    materialize.add_argument("--source-dir", required=True)
    materialize.add_argument("--fit-dir", required=True)
    materialize.add_argument("--calibration-dir", required=True)
    materialize.add_argument("--kind", required=True, choices=("graph", "cache"))
    materialize.add_argument(
        "--calibration-fraction",
        required=True,
        type=float,
    )
    materialize.add_argument("--seed", required=True, type=int)
    materialize.add_argument(
        "--file-mode",
        choices=("hardlink", "copy"),
        default="hardlink",
    )
    materialize.add_argument("--output", required=True)
    materialize.set_defaults(handler=_materialize_reference_splits)

    exploratory = subparsers.add_parser(
        "materialize-exploratory-splits",
        help="source-group split a frozen incomplete snapshot into three parts",
    )
    exploratory.add_argument("--source-dir", required=True)
    exploratory.add_argument("--fit-dir", required=True)
    exploratory.add_argument("--calibration-dir", required=True)
    exploratory.add_argument("--test-dir", required=True)
    exploratory.add_argument("--calibration-fraction", required=True, type=float)
    exploratory.add_argument("--test-fraction", required=True, type=float)
    exploratory.add_argument("--seed", required=True, type=int)
    exploratory.add_argument(
        "--file-mode",
        choices=("hardlink", "copy"),
        default="hardlink",
    )
    exploratory.add_argument("--output", required=True)
    exploratory.set_defaults(handler=_materialize_exploratory_splits)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "extract":
        if args.kind == "cache" and args.schema != "cache_enriched_v1":
            raise ValueError("cache inputs require --schema cache_enriched_v1")
        if args.kind == "graph" and args.schema == "cache_enriched_v1":
            raise ValueError("cache_enriched_v1 requires --kind cache")
        if args.kind == "cache" and args.tau is None:
            raise ValueError("cache feature extraction requires --tau")
        if args.kind == "graph" and args.tau is not None:
            raise ValueError("graph feature extraction does not accept --tau")
    return int(args.handler(args))


__all__ = ["build_parser", "main"]
