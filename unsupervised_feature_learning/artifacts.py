"""Safe, schema-bound tensor artifacts for features and detectors."""

from __future__ import annotations

import hashlib
import json
import math
import os
import uuid
from pathlib import Path
from typing import Any

import torch

from .detectors import (
    DirectionalRobustEnsembleDetector,
    RobustDiagonalDetector,
    ShrinkageMahalanobisDetector,
    detector_from_state,
)
from .schemas import FeatureSchema, get_feature_schema

_REFERENCE_ASSUMPTIONS = {"clean-reference", "mostly-normal"}
_FEATURE_KEYS = {
    "artifact_type",
    "schema_id",
    "feature_names",
    "schema_sha256",
    "values",
    "config",
    "extraction_contract",
    "extraction_contract_sha256",
    "index_sha256",
    "ordered_sample_sha256",
}
_DETECTOR_KEYS = {
    "artifact_type",
    "detector_type",
    "schema_id",
    "schema_sha256",
    "reference_assumption",
    "state",
    "calibration",
    "extraction_contract",
    "extraction_contract_sha256",
}


def _safe_load(path: str | Path) -> dict[str, Any]:
    value = torch.load(Path(path), map_location="cpu", weights_only=True)
    if not isinstance(value, dict):
        raise TypeError(f"{path} does not contain a tensor dictionary")
    return value


def _prepare_parent(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)


def _atomic_torch_save(value: dict[str, Any], destination: Path):
    _prepare_parent(destination)
    temporary = destination.with_name(f".{destination.name}.{uuid.uuid4().hex}.tmp")
    try:
        torch.save(value, temporary)
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()


def _validate_sha256(value: Any, name: str) -> str:
    text = str(value)
    if len(text) != 64 or any(
        character not in "0123456789abcdef" for character in text
    ):
        raise ValueError(f"{name} must be a lowercase SHA-256 digest")
    return text


def contract_sha256(contract: dict[str, Any]) -> str:
    if not isinstance(contract, dict) or not contract:
        raise ValueError("extraction contract must be a non-empty dictionary")
    try:
        payload = json.dumps(
            contract,
            ensure_ascii=True,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    except (TypeError, ValueError) as error:
        raise ValueError("extraction contract must be canonical JSON") from error
    return hashlib.sha256(payload).hexdigest()


def _schema_from_artifact(artifact: dict[str, Any]) -> FeatureSchema:
    config = artifact["config"]
    if not isinstance(config, dict):
        raise ValueError("feature artifact config must be a dictionary")
    allowed_config = {"kind", "tau"}
    if not set(config).issubset(allowed_config):
        raise ValueError("feature artifact config contains unsupported fields")
    tau = config.get("tau")
    schema_id = str(artifact["schema_id"])
    kind = config.get("kind")
    expected_kind = "cache" if schema_id == "cache_enriched_v1" else "graph"
    if kind != expected_kind:
        raise ValueError("feature artifact kind does not match its schema")
    expected_config = {"kind", "tau"} if expected_kind == "cache" else {"kind"}
    if set(config) != expected_config:
        raise ValueError("feature artifact config does not match its schema")
    schema = get_feature_schema(schema_id, tau=tau)
    if tuple(artifact["feature_names"]) != schema.names:
        raise ValueError("feature names do not match the declared schema")
    digest = _validate_sha256(artifact["schema_sha256"], "schema hash")
    if digest != schema.sha256:
        raise ValueError("feature artifact schema hash is invalid")
    return schema


def save_feature_artifact(
    path: str | Path,
    *,
    values: torch.Tensor,
    schema: FeatureSchema,
    config: dict[str, Any],
    extraction_contract: dict[str, Any],
    index_sha256: str,
    ordered_sample_sha256: str,
) -> dict[str, Any]:
    tensor = torch.as_tensor(values).detach().cpu().to(torch.float32)
    if tensor.ndim != 2 or tensor.size(0) == 0 or tensor.size(1) != schema.dimension:
        raise ValueError(
            "feature values must be non-empty and match the declared schema"
        )
    if not torch.isfinite(tensor).all():
        raise ValueError("feature values must be finite")
    artifact = {
        "artifact_type": "response_features_v1",
        "schema_id": schema.schema_id,
        "feature_names": list(schema.names),
        "schema_sha256": schema.sha256,
        "values": tensor,
        "config": dict(config),
        "extraction_contract": dict(extraction_contract),
        "extraction_contract_sha256": contract_sha256(extraction_contract),
        "index_sha256": _validate_sha256(index_sha256, "index digest"),
        "ordered_sample_sha256": _validate_sha256(
            ordered_sample_sha256, "ordered sample digest"
        ),
    }
    _validate_feature_artifact(artifact)
    destination = Path(path)
    _atomic_torch_save(artifact, destination)
    return artifact


def _validate_feature_artifact(artifact: dict[str, Any]) -> dict[str, Any]:
    if set(artifact) != _FEATURE_KEYS:
        raise ValueError("feature artifact has unexpected or missing fields")
    if artifact["artifact_type"] != "response_features_v1":
        raise ValueError("unsupported feature artifact type")
    schema = _schema_from_artifact(artifact)
    contract = artifact["extraction_contract"]
    digest = contract_sha256(contract)
    if digest != _validate_sha256(
        artifact["extraction_contract_sha256"], "extraction contract digest"
    ):
        raise ValueError("feature artifact extraction contract hash is invalid")
    _validate_sha256(artifact["index_sha256"], "index digest")
    _validate_sha256(artifact["ordered_sample_sha256"], "ordered sample digest")
    values = torch.as_tensor(artifact["values"]).detach().cpu().to(torch.float32)
    if values.ndim != 2 or values.size(0) == 0 or values.size(1) != schema.dimension:
        raise ValueError("feature artifact values have the wrong shape")
    if not torch.isfinite(values).all():
        raise ValueError("feature artifact contains non-finite values")
    artifact = dict(artifact)
    artifact["values"] = values
    artifact["feature_names"] = list(schema.names)
    artifact["config"] = dict(artifact["config"])
    artifact["extraction_contract"] = dict(contract)
    return artifact


def load_feature_artifact(path: str | Path) -> dict[str, Any]:
    return _validate_feature_artifact(_safe_load(path))


def _detector_payload(
    *,
    detector: (
        RobustDiagonalDetector
        | ShrinkageMahalanobisDetector
        | DirectionalRobustEnsembleDetector
    ),
    schema_sha256: str,
    schema_id: str,
    reference_assumption: str,
    extraction_contract: dict[str, Any],
    calibration: dict[str, float] | None = None,
) -> dict[str, Any]:
    if reference_assumption not in _REFERENCE_ASSUMPTIONS:
        raise ValueError(
            "reference assumption must be 'clean-reference' or 'mostly-normal'"
        )
    if (
        detector.detector_type == ShrinkageMahalanobisDetector.detector_type
        and reference_assumption != "clean-reference"
    ):
        raise ValueError("shrinkage-mahalanobis requires a clean-reference assumption")
    return {
        "artifact_type": "one_class_detector_v1",
        "detector_type": detector.detector_type,
        "schema_id": str(schema_id),
        "schema_sha256": _validate_sha256(schema_sha256, "schema hash"),
        "reference_assumption": reference_assumption,
        "state": detector.state_dict(),
        "calibration": calibration,
        "extraction_contract": dict(extraction_contract),
        "extraction_contract_sha256": contract_sha256(extraction_contract),
    }


def _validate_detector_artifact(artifact: dict[str, Any]) -> dict[str, Any]:
    if set(artifact) != _DETECTOR_KEYS:
        raise ValueError("detector artifact has unexpected or missing fields")
    if artifact["artifact_type"] != "one_class_detector_v1":
        raise ValueError("unsupported detector artifact type")
    if artifact["reference_assumption"] not in _REFERENCE_ASSUMPTIONS:
        raise ValueError("detector artifact has an invalid reference assumption")
    if (
        artifact["detector_type"] == ShrinkageMahalanobisDetector.detector_type
        and artifact["reference_assumption"] != "clean-reference"
    ):
        raise ValueError("shrinkage-mahalanobis artifact requires clean-reference")
    _validate_sha256(artifact["schema_sha256"], "schema hash")
    contract = artifact["extraction_contract"]
    if contract_sha256(contract) != _validate_sha256(
        artifact["extraction_contract_sha256"], "extraction contract digest"
    ):
        raise ValueError("detector extraction contract hash is invalid")
    if not isinstance(artifact["state"], dict):
        raise ValueError("detector state must be a dictionary")
    detector_from_state(str(artifact["detector_type"]), artifact["state"])
    calibration = artifact["calibration"]
    if calibration is not None:
        if set(calibration) != {"quantile", "threshold"}:
            raise ValueError("invalid detector calibration")
        quantile = float(calibration["quantile"])
        threshold = float(calibration["threshold"])
        if not 0.0 < quantile < 1.0 or not math.isfinite(threshold):
            raise ValueError("invalid detector calibration values")
    return dict(artifact)


def save_detector_artifact(
    path: str | Path,
    *,
    detector: (
        RobustDiagonalDetector
        | ShrinkageMahalanobisDetector
        | DirectionalRobustEnsembleDetector
    ),
    schema_sha256: str,
    schema_id: str,
    reference_assumption: str,
    extraction_contract: dict[str, Any],
    calibration: dict[str, float] | None = None,
) -> dict[str, Any]:
    artifact = _detector_payload(
        detector=detector,
        schema_sha256=schema_sha256,
        schema_id=schema_id,
        reference_assumption=reference_assumption,
        extraction_contract=extraction_contract,
        calibration=calibration,
    )
    _validate_detector_artifact(artifact)
    destination = Path(path)
    _atomic_torch_save(artifact, destination)
    return artifact


def load_detector_artifact(path: str | Path) -> dict[str, Any]:
    return _validate_detector_artifact(_safe_load(path))


def detector_from_artifact(
    artifact: dict[str, Any],
) -> (
    RobustDiagonalDetector
    | ShrinkageMahalanobisDetector
    | DirectionalRobustEnsembleDetector
):
    checked = _validate_detector_artifact(artifact)
    return detector_from_state(checked["detector_type"], checked["state"])


def require_matching_schema(
    feature_artifact: dict[str, Any],
    detector_artifact: dict[str, Any],
):
    if (
        feature_artifact["schema_id"] != detector_artifact["schema_id"]
        or feature_artifact["schema_sha256"] != detector_artifact["schema_sha256"]
    ):
        raise ValueError("feature and detector schema hashes do not match")
    if (
        feature_artifact["extraction_contract_sha256"]
        != detector_artifact["extraction_contract_sha256"]
        or feature_artifact["extraction_contract"]
        != detector_artifact["extraction_contract"]
    ):
        raise ValueError("feature and detector extraction contracts do not match")


__all__ = [
    "contract_sha256",
    "detector_from_artifact",
    "load_detector_artifact",
    "load_feature_artifact",
    "require_matching_schema",
    "save_detector_artifact",
    "save_feature_artifact",
]
