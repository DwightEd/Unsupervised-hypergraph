"""Materialize deterministic fit/calibration subsets from formal artifacts.

The split unit is ``source_id``.  Consequently, multiple responses derived
from the same source can never cross the fit/calibration boundary.  This
module only copies or hard-links already validated tensors; it does not read
labels or rewrite tensor payloads.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import torch

ArtifactKind = Literal["graph", "cache"]
FileMode = Literal["hardlink", "copy"]

_MATERIALIZATION_SCHEMA = "source-group-reference-split-v1"


@dataclass(frozen=True)
class _SourceArtifact:
    path: Path
    name: str
    source_id: str
    response_id: str
    sha256: str


@dataclass(frozen=True)
class _FormalSource:
    directory: Path
    manifest_sha256: str
    spec: dict[str, Any]
    fingerprint: str
    artifacts: tuple[_SourceArtifact, ...]


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _fingerprint(value: dict[str, Any]) -> str:
    try:
        payload = json.dumps(
            value,
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    except (TypeError, ValueError) as error:
        raise ValueError("formal extraction spec must be canonical JSON") from error
    return hashlib.sha256(payload).hexdigest()


def _load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ValueError(f"required formal metadata is missing: {path}")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f"invalid JSON metadata: {path}") from error
    if not isinstance(value, dict):
        raise ValueError(f"formal metadata must contain a JSON object: {path}")
    return value


def _atomic_write_json(path: Path, value: dict[str, Any]) -> None:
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
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_bytes(payload)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _load_tensor_dictionary(path: Path) -> dict[str, Any]:
    try:
        value = torch.load(path, map_location="cpu", weights_only=True)
    except (OSError, RuntimeError, TypeError, ValueError) as error:
        raise ValueError(f"invalid tensor artifact: {path}") from error
    if not isinstance(value, dict):
        raise ValueError(f"tensor artifact is not a dictionary: {path}")
    return value


def _require_source_graph_validation(
    directory: Path,
    *,
    manifest_sha256: str,
    fingerprint: str,
) -> None:
    report = _load_json(directory / "validation_report.json")
    if report.get("status") != "pass":
        raise ValueError("formal source graph validation report did not pass")
    if report.get("manifest_sha256") != manifest_sha256:
        raise ValueError(
            "formal source graph validation report does not bind the manifest"
        )
    report_fingerprint = report.get("extraction_fingerprint")
    if report_fingerprint is not None and report_fingerprint != fingerprint:
        raise ValueError("source validation report fingerprint is inconsistent")


def _stored_inventory(
    manifest: dict[str, Any],
    *,
    kind: ArtifactKind,
) -> dict[str, str]:
    inventory_name = "graph_files_sha256" if kind == "graph" else "cache_files_sha256"
    inventory = manifest.get(inventory_name)
    if not isinstance(inventory, dict) or not inventory:
        raise ValueError(f"formal source manifest has no {inventory_name} inventory")
    if not all(
        isinstance(name, str) and isinstance(digest, str) and len(digest) == 64
        for name, digest in inventory.items()
    ):
        raise ValueError("formal source manifest has an invalid file inventory")
    return dict(inventory)


def _load_formal_source(directory: Path, *, kind: ArtifactKind) -> _FormalSource:
    manifest_path = directory / "manifest.json"
    manifest = _load_json(manifest_path)
    if manifest.get("state") != "complete":
        raise ValueError("formal source manifest state must be 'complete'")

    spec_name = "extraction_spec" if kind == "graph" else "attention_cache_spec"
    fingerprint_name = (
        "extraction_fingerprint" if kind == "graph" else "attention_cache_fingerprint"
    )
    spec = manifest.get(spec_name)
    if not isinstance(spec, dict) or not spec:
        raise ValueError(f"formal source manifest has no {spec_name} dictionary")
    fingerprint = manifest.get(fingerprint_name)
    if not isinstance(fingerprint, str) or fingerprint != _fingerprint(spec):
        raise ValueError("formal source manifest fingerprint is inconsistent")
    if spec.get("split") != "train":
        raise ValueError("reference splits can only be materialized from train")

    manifest_sha256 = _sha256_file(manifest_path)
    if kind == "graph":
        _require_source_graph_validation(
            directory,
            manifest_sha256=manifest_sha256,
            fingerprint=fingerprint,
        )

    paths = sorted(directory.glob("*.pt"), key=lambda path: path.name)
    if not paths:
        raise ValueError("formal source directory contains no tensor artifacts")
    actual_names = [path.name for path in paths]
    stored_hashes = _stored_inventory(manifest, kind=kind)
    if set(stored_hashes) != set(actual_names):
        raise ValueError("source artifact inventory differs from the manifest")
    expected_count_name = "graph_files" if kind == "graph" else "cache_files"
    if int(manifest.get(expected_count_name, -1)) != len(paths):
        raise ValueError("source artifact inventory count differs from the manifest")
    if kind == "cache" and manifest.get("cache_file_names") != actual_names:
        raise ValueError("source cache name inventory differs from the manifest")

    artifacts = []
    response_ids = set()
    for path in paths:
        actual_hash = _sha256_file(path)
        if stored_hashes[path.name] != actual_hash:
            raise ValueError("source artifact inventory hash mismatch")
        raw = _load_tensor_dictionary(path)
        if raw.get(fingerprint_name) != fingerprint:
            raise ValueError("source artifact fingerprint is inconsistent")
        if raw.get("split") != "train":
            raise ValueError("source tensor artifact is not from the train split")
        source_id = raw.get("source_id")
        response_id = raw.get("response_id")
        if not isinstance(source_id, str) or not source_id:
            raise ValueError("source tensor artifact has no non-empty source_id")
        if not isinstance(response_id, str) or not response_id:
            raise ValueError("source tensor artifact has no non-empty response_id")
        if response_id in response_ids:
            raise ValueError("source tensor artifacts contain duplicate response_id")
        response_ids.add(response_id)
        artifacts.append(
            _SourceArtifact(
                path=path,
                name=path.name,
                source_id=source_id,
                response_id=response_id,
                sha256=actual_hash,
            )
        )
    return _FormalSource(
        directory=directory,
        manifest_sha256=manifest_sha256,
        spec=dict(spec),
        fingerprint=fingerprint,
        artifacts=tuple(artifacts),
    )


def _rank_source_id(source_id: str, *, seed: int) -> tuple[str, str]:
    digest = hashlib.sha256(f"{seed}\0{source_id}".encode("utf-8")).hexdigest()
    return digest, source_id


def _partition_artifacts(
    artifacts: tuple[_SourceArtifact, ...],
    *,
    calibration_fraction: float,
    seed: int,
) -> dict[str, tuple[_SourceArtifact, ...]]:
    grouped: dict[str, list[_SourceArtifact]] = {}
    for artifact in artifacts:
        grouped.setdefault(artifact.source_id, []).append(artifact)
    ranked_sources = sorted(
        grouped,
        key=lambda source_id: _rank_source_id(source_id, seed=seed),
    )
    calibration_groups = math.floor(len(ranked_sources) * calibration_fraction + 0.5)
    if calibration_groups <= 0 or calibration_groups >= len(ranked_sources):
        raise ValueError("split would create an empty fit or calibration partition")
    calibration_ids = set(ranked_sources[:calibration_groups])
    fit = tuple(
        artifact for artifact in artifacts if artifact.source_id not in calibration_ids
    )
    calibration = tuple(
        artifact for artifact in artifacts if artifact.source_id in calibration_ids
    )
    if not fit or not calibration:
        raise ValueError("split would create an empty fit or calibration partition")
    return {"fit": fit, "calibration": calibration}


def _materialization_provenance(
    source: _FormalSource,
    *,
    role: str,
    kind: ArtifactKind,
    seed: int,
    calibration_fraction: float,
    file_mode: FileMode,
) -> dict[str, Any]:
    return {
        "schema": _MATERIALIZATION_SCHEMA,
        "role": role,
        "kind": kind,
        "source_dir": str(source.directory),
        "source_manifest_sha256": source.manifest_sha256,
        "grouping_key": "source_id",
        "seed": seed,
        "calibration_fraction": calibration_fraction,
        "file_mode": file_mode,
        "source_files": len(source.artifacts),
        "source_groups": len({artifact.source_id for artifact in source.artifacts}),
    }


def _materialize_file(
    source: Path,
    destination: Path,
    *,
    file_mode: FileMode,
) -> None:
    if file_mode == "hardlink":
        os.link(source, destination)
    else:
        shutil.copy2(source, destination)


def _write_subset_metadata(
    directory: Path,
    artifacts: tuple[_SourceArtifact, ...],
    source: _FormalSource,
    *,
    role: str,
    kind: ArtifactKind,
    seed: int,
    calibration_fraction: float,
    file_mode: FileMode,
) -> None:
    file_hashes = {
        artifact.name: _sha256_file(directory / artifact.name) for artifact in artifacts
    }
    expected_hashes = {artifact.name: artifact.sha256 for artifact in artifacts}
    if file_hashes != expected_hashes:
        raise ValueError("materialized file content differs from its source")
    provenance = _materialization_provenance(
        source,
        role=role,
        kind=kind,
        seed=seed,
        calibration_fraction=calibration_fraction,
        file_mode=file_mode,
    )
    manifest: dict[str, Any] = {
        "state": "complete",
        "matched_samples": len(artifacts),
        "response_ids": [artifact.response_id for artifact in artifacts],
        "source_ids": sorted({artifact.source_id for artifact in artifacts}),
        "materialization": provenance,
    }
    if kind == "graph":
        manifest.update(
            {
                "output_dir": str(directory),
                "complete_no_truncation": True,
                "extraction_spec": source.spec,
                "extraction_fingerprint": source.fingerprint,
                "graph_files": len(artifacts),
                "graph_files_sha256": file_hashes,
            }
        )
    else:
        names = sorted(file_hashes)
        manifest.update(
            {
                "attention_cache_dir": str(directory),
                "attention_cache_spec": source.spec,
                "attention_cache_fingerprint": source.fingerprint,
                "cache_files": len(artifacts),
                "cache_file_names": names,
                "cache_files_sha256": {name: file_hashes[name] for name in names},
            }
        )
    manifest_path = directory / "manifest.json"
    _atomic_write_json(manifest_path, manifest)
    if kind == "graph":
        _atomic_write_json(
            directory / "validation_report.json",
            {
                "status": "pass",
                "validation_scope": "content-preserving-formal-source-subset",
                "graph_dir": str(directory),
                "extraction_fingerprint": source.fingerprint,
                "graph_files": len(artifacts),
                "manifest_sha256": _sha256_file(manifest_path),
                "source_manifest_sha256": source.manifest_sha256,
                "materialization_role": role,
            },
        )


def _is_within(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
    except ValueError:
        return False
    return True


def materialize_reference_splits(
    source_dir: str | Path,
    fit_dir: str | Path,
    calibration_dir: str | Path,
    *,
    kind: ArtifactKind,
    calibration_fraction: float,
    seed: int,
    file_mode: FileMode = "hardlink",
) -> dict[str, Any]:
    """Create deterministic, source-group-disjoint fit/calibration directories.

    ``source_dir`` must be a completed, content-bound formal train graph/cache
    directory.  Both outputs must not yet exist.  ``hardlink`` is the default
    zero-copy mode; use ``copy`` when the outputs reside on another filesystem.
    """

    if kind not in {"graph", "cache"}:
        raise ValueError("kind must be 'graph' or 'cache'")
    if file_mode not in {"hardlink", "copy"}:
        raise ValueError("file_mode must be 'hardlink' or 'copy'")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an integer")
    try:
        fraction = float(calibration_fraction)
    except (TypeError, ValueError) as error:
        raise TypeError("calibration_fraction must be numeric") from error
    if not math.isfinite(fraction) or not 0.0 < fraction < 1.0:
        raise ValueError("calibration_fraction must be finite and between 0 and 1")

    source_path = Path(source_dir).resolve(strict=True)
    if not source_path.is_dir():
        raise ValueError("source_dir must be a directory")
    fit_path = Path(fit_dir).resolve(strict=False)
    calibration_path = Path(calibration_dir).resolve(strict=False)
    if fit_path == calibration_path or source_path in {fit_path, calibration_path}:
        raise ValueError("source, fit, and calibration directories must be distinct")
    if _is_within(fit_path, calibration_path) or _is_within(calibration_path, fit_path):
        raise ValueError("fit and calibration directories must not contain one another")
    if _is_within(fit_path, source_path) or _is_within(calibration_path, source_path):
        raise ValueError("output directories must not be inside the source directory")
    for path in (fit_path, calibration_path):
        if os.path.lexists(path):
            raise FileExistsError(f"output already exists: {path}")

    source = _load_formal_source(source_path, kind=kind)
    partitions = _partition_artifacts(
        source.artifacts,
        calibration_fraction=fraction,
        seed=seed,
    )

    output_paths = {"fit": fit_path, "calibration": calibration_path}
    created_paths: list[Path] = []
    try:
        for path in output_paths.values():
            path.mkdir(parents=True, exist_ok=False)
            created_paths.append(path)
        for role, artifacts in partitions.items():
            destination_dir = output_paths[role]
            for artifact in artifacts:
                _materialize_file(
                    artifact.path,
                    destination_dir / artifact.name,
                    file_mode=file_mode,
                )
            _write_subset_metadata(
                destination_dir,
                artifacts,
                source,
                role=role,
                kind=kind,
                seed=seed,
                calibration_fraction=fraction,
                file_mode=file_mode,
            )
    except BaseException:
        for path in reversed(created_paths):
            if path.is_dir():
                shutil.rmtree(path)
        raise

    return {
        "artifact_type": "reference_split_materialization_v1",
        "status": "complete",
        "kind": kind,
        "source_dir": str(source.directory),
        "source_manifest_sha256": source.manifest_sha256,
        "fit_dir": str(fit_path),
        "calibration_dir": str(calibration_path),
        "file_counts": {role: len(artifacts) for role, artifacts in partitions.items()},
        "group_counts": {
            role: len({artifact.source_id for artifact in artifacts})
            for role, artifacts in partitions.items()
        },
        "seed": seed,
        "calibration_fraction": fraction,
        "file_mode": file_mode,
    }


def _load_exploratory_artifacts(source: Path) -> tuple[_SourceArtifact, ...]:
    paths = sorted(source.glob("*.pt"), key=lambda path: path.name)
    if not paths:
        raise ValueError("exploratory source directory contains no tensor artifacts")
    artifacts = []
    response_ids = set()
    for path in paths:
        raw = _load_tensor_dictionary(path)
        source_id = raw.get("source_id")
        response_id = raw.get("response_id")
        if not isinstance(source_id, str) or not source_id:
            raise ValueError("exploratory tensor artifact has no non-empty source_id")
        if not isinstance(response_id, str) or not response_id:
            raise ValueError("exploratory tensor artifact has no non-empty response_id")
        if response_id in response_ids:
            raise ValueError("exploratory tensor artifacts contain duplicate response_id")
        response_ids.add(response_id)
        artifacts.append(
            _SourceArtifact(
                path=path,
                name=path.name,
                source_id=source_id,
                response_id=response_id,
                sha256=_sha256_file(path),
            )
        )
    return tuple(artifacts)


def _three_way_partitions(
    artifacts: tuple[_SourceArtifact, ...],
    *,
    calibration_fraction: float,
    test_fraction: float,
    seed: int,
) -> dict[str, tuple[_SourceArtifact, ...]]:
    grouped: dict[str, list[_SourceArtifact]] = {}
    for artifact in artifacts:
        grouped.setdefault(artifact.source_id, []).append(artifact)
    ranked_sources = sorted(
        grouped,
        key=lambda source_id: _rank_source_id(source_id, seed=seed),
    )
    calibration_groups = math.floor(
        len(ranked_sources) * calibration_fraction + 0.5
    )
    test_groups = math.floor(len(ranked_sources) * test_fraction + 0.5)
    if (
        calibration_groups <= 0
        or test_groups <= 0
        or calibration_groups + test_groups >= len(ranked_sources)
    ):
        raise ValueError("split would create an empty exploratory partition")
    test_ids = set(ranked_sources[:test_groups])
    calibration_ids = set(
        ranked_sources[test_groups : test_groups + calibration_groups]
    )
    partitions = {
        "fit": tuple(
            artifact
            for artifact in artifacts
            if artifact.source_id not in test_ids | calibration_ids
        ),
        "calibration": tuple(
            artifact
            for artifact in artifacts
            if artifact.source_id in calibration_ids
        ),
        "test": tuple(
            artifact for artifact in artifacts if artifact.source_id in test_ids
        ),
    }
    if any(not partition for partition in partitions.values()):
        raise ValueError("split would create an empty exploratory partition")
    return partitions


def materialize_exploratory_splits(
    source_dir: str | Path,
    fit_dir: str | Path,
    calibration_dir: str | Path,
    test_dir: str | Path,
    *,
    calibration_fraction: float,
    test_fraction: float,
    seed: int,
    file_mode: FileMode = "hardlink",
) -> dict[str, Any]:
    """Split a frozen incomplete snapshot without claiming formal completeness.

    Only ``source_id`` and ``response_id`` are consulted.  Output directories
    deliberately receive no formal manifest and must be consumed in explicit
    legacy/exploratory mode.
    """

    if file_mode not in {"hardlink", "copy"}:
        raise ValueError("file_mode must be 'hardlink' or 'copy'")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an integer")
    try:
        calibration = float(calibration_fraction)
        test = float(test_fraction)
    except (TypeError, ValueError) as error:
        raise TypeError("split fractions must be numeric") from error
    if not all(math.isfinite(value) and value > 0.0 for value in (calibration, test)):
        raise ValueError("split fractions must be positive and finite")
    if calibration + test >= 1.0:
        raise ValueError("calibration and test fractions must sum to less than one")

    source_path = Path(source_dir).resolve(strict=True)
    if not source_path.is_dir():
        raise ValueError("source_dir must be a directory")
    output_paths = {
        "fit": Path(fit_dir).resolve(strict=False),
        "calibration": Path(calibration_dir).resolve(strict=False),
        "test": Path(test_dir).resolve(strict=False),
    }
    paths = (source_path, *output_paths.values())
    if len(set(paths)) != len(paths):
        raise ValueError("source and exploratory output directories must be distinct")
    for output in output_paths.values():
        if _is_within(output, source_path):
            raise ValueError("exploratory outputs must not be inside the source")
        if os.path.lexists(output):
            raise FileExistsError(f"output already exists: {output}")
    outputs = tuple(output_paths.values())
    for left_index, left in enumerate(outputs):
        for right in outputs[left_index + 1 :]:
            if _is_within(left, right) or _is_within(right, left):
                raise ValueError("exploratory outputs must not contain one another")

    artifacts = _load_exploratory_artifacts(source_path)
    partitions = _three_way_partitions(
        artifacts,
        calibration_fraction=calibration,
        test_fraction=test,
        seed=seed,
    )
    created_paths: list[Path] = []
    try:
        for path in output_paths.values():
            path.mkdir(parents=True, exist_ok=False)
            created_paths.append(path)
        for role, partition in partitions.items():
            for artifact in partition:
                destination = output_paths[role] / artifact.name
                _materialize_file(artifact.path, destination, file_mode=file_mode)
                if file_mode == "hardlink":
                    content_matches = os.path.samefile(artifact.path, destination)
                else:
                    content_matches = _sha256_file(destination) == artifact.sha256
                if not content_matches:
                    raise ValueError("materialized exploratory file content changed")
    except BaseException:
        for path in reversed(created_paths):
            if path.is_dir():
                shutil.rmtree(path)
        raise

    return {
        "artifact_type": "exploratory_three_way_split_v1",
        "status": "complete",
        "warning": "exploratory_only_incomplete_source_inventory",
        "source_dir": str(source_path),
        "grouping_key": "source_id",
        "fit_dir": str(output_paths["fit"]),
        "calibration_dir": str(output_paths["calibration"]),
        "test_dir": str(output_paths["test"]),
        "file_counts": {
            role: len(partition) for role, partition in partitions.items()
        },
        "group_counts": {
            role: len({artifact.source_id for artifact in partition})
            for role, partition in partitions.items()
        },
        "seed": seed,
        "calibration_fraction": calibration,
        "test_fraction": test,
        "file_mode": file_mode,
    }


__all__ = ["materialize_exploratory_splits", "materialize_reference_splits"]
