from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pytest
import torch

from unsupervised_feature_learning.cli import main
from unsupervised_feature_learning.splits import (
    materialize_exploratory_splits,
    materialize_reference_splits,
)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _fingerprint(value: dict[str, object]) -> str:
    payload = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _write_json(path: Path, value: dict[str, object]) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _write_formal_train_directory(
    directory: Path,
    *,
    kind: str,
    source_ids: list[str],
) -> tuple[dict[str, object], str]:
    directory.mkdir()
    if kind == "graph":
        spec_name = "extraction_spec"
        fingerprint_name = "extraction_fingerprint"
        spec = {
            "builder_schema": "formal-graph-v1",
            "input_policy": "full_context_no_truncation",
            "split": "train",
            "model_path": "/observer/model",
        }
        prefix = "hypergraph"
    elif kind == "cache":
        spec_name = "attention_cache_spec"
        fingerprint_name = "attention_cache_fingerprint"
        spec = {
            "attention_cache_schema": "formal-cache-v1",
            "input_policy": "full_context_no_truncation",
            "split": "train",
            "model_path": "/observer/model",
        }
        prefix = "attention"
    else:  # pragma: no cover - test helper contract
        raise AssertionError(kind)

    fingerprint = _fingerprint(spec)
    file_hashes: dict[str, str] = {}
    for index, source_id in enumerate(source_ids):
        name = f"{prefix}_{index:03d}.pt"
        artifact = {
            "source_id": source_id,
            "response_id": f"response-{index:03d}",
            "split": "train",
            fingerprint_name: fingerprint,
            "payload": torch.tensor([float(index)]),
        }
        torch.save(artifact, directory / name)
        file_hashes[name] = _sha256_file(directory / name)

    manifest: dict[str, object] = {
        "state": "complete",
        spec_name: spec,
        fingerprint_name: fingerprint,
    }
    if kind == "graph":
        manifest.update(
            {
                "output_dir": str(directory.resolve()),
                "complete_no_truncation": True,
                "graph_files": len(file_hashes),
                "graph_files_sha256": file_hashes,
            }
        )
    else:
        manifest.update(
            {
                "attention_cache_dir": str(directory.resolve()),
                "cache_files": len(file_hashes),
                "cache_file_names": sorted(file_hashes),
                "cache_files_sha256": file_hashes,
            }
        )
    manifest_path = directory / "manifest.json"
    _write_json(manifest_path, manifest)
    if kind == "graph":
        _write_json(
            directory / "validation_report.json",
            {
                "status": "pass",
                "manifest_sha256": _sha256_file(manifest_path),
            },
        )
    return spec, fingerprint


def _artifact_sources(directory: Path) -> dict[str, str]:
    result = {}
    for path in sorted(directory.glob("*.pt")):
        artifact = torch.load(path, map_location="cpu", weights_only=True)
        result[path.name] = str(artifact["source_id"])
    return result


def test_exploratory_split_is_three_way_source_disjoint_and_label_blind(
    tmp_path: Path,
) -> None:
    source = tmp_path / "partial-snapshot"
    source.mkdir()
    for index in range(12):
        torch.save(
            {
                "source_id": f"source-{index // 2}",
                "response_id": f"response-{index}",
                "response_label": index % 2,
                "payload": torch.tensor([float(index)]),
            },
            source / f"attention_{index:03d}.pt",
        )

    fit = tmp_path / "fit"
    calibration = tmp_path / "calibration"
    test = tmp_path / "test"
    result = materialize_exploratory_splits(
        source,
        fit,
        calibration,
        test,
        calibration_fraction=0.2,
        test_fraction=0.2,
        seed=71,
        file_mode="hardlink",
    )

    source_sets = [set(_artifact_sources(path).values()) for path in (fit, calibration, test)]
    assert all(source_set for source_set in source_sets)
    assert source_sets[0].isdisjoint(source_sets[1])
    assert source_sets[0].isdisjoint(source_sets[2])
    assert source_sets[1].isdisjoint(source_sets[2])
    assert sum(result["file_counts"].values()) == 12
    assert result["artifact_type"] == "exploratory_three_way_split_v1"
    assert result["warning"] == "exploratory_only_incomplete_source_inventory"
    assert "label" not in repr(result).lower()
    assert not any((path / "manifest.json").exists() for path in (fit, calibration, test))

    for directory in (fit, calibration, test):
        for path in directory.glob("*.pt"):
            assert os.path.samefile(source / path.name, path)


def test_exploratory_split_rejects_fractions_without_a_fit_partition(
    tmp_path: Path,
) -> None:
    source = tmp_path / "partial-snapshot"
    source.mkdir()
    torch.save(
        {"source_id": "source", "response_id": "response"},
        source / "one.pt",
    )
    with pytest.raises(ValueError, match="sum to less than one"):
        materialize_exploratory_splits(
            source,
            tmp_path / "fit",
            tmp_path / "calibration",
            tmp_path / "test",
            calibration_fraction=0.5,
            test_fraction=0.5,
            seed=7,
        )


def test_cli_materializes_exploratory_three_way_split(tmp_path: Path) -> None:
    source = tmp_path / "partial-snapshot"
    source.mkdir()
    for index in range(6):
        torch.save(
            {
                "source_id": f"source-{index}",
                "response_id": f"response-{index}",
            },
            source / f"attention_{index:03d}.pt",
        )
    output = tmp_path / "split.json"
    assert (
        main(
            [
                "materialize-exploratory-splits",
                "--source-dir",
                str(source),
                "--fit-dir",
                str(tmp_path / "fit"),
                "--calibration-dir",
                str(tmp_path / "calibration"),
                "--test-dir",
                str(tmp_path / "test"),
                "--calibration-fraction",
                "0.2",
                "--test-fraction",
                "0.2",
                "--seed",
                "19",
                "--output",
                str(output),
            ]
        )
        == 0
    )
    assert json.loads(output.read_text(encoding="utf-8"))["status"] == "complete"


def test_graph_materialization_is_deterministic_grouped_and_content_bound(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source"
    spec, fingerprint = _write_formal_train_directory(
        source,
        kind="graph",
        source_ids=["source-a", "source-a", "source-b", "source-c", "source-d"],
    )
    fit = tmp_path / "fit"
    calibration = tmp_path / "calibration"

    result = materialize_reference_splits(
        source,
        fit,
        calibration,
        kind="graph",
        calibration_fraction=0.5,
        seed=73,
        file_mode="hardlink",
    )

    fit_sources = _artifact_sources(fit)
    calibration_sources = _artifact_sources(calibration)
    assert fit_sources
    assert calibration_sources
    assert set(fit_sources).isdisjoint(calibration_sources)
    assert set(fit_sources) | set(calibration_sources) == {
        path.name for path in source.glob("*.pt")
    }
    assert set(fit_sources.values()).isdisjoint(calibration_sources.values())
    assert [*fit_sources.values(), *calibration_sources.values()].count("source-a") == 2
    assert result["file_counts"] == {
        "fit": len(fit_sources),
        "calibration": len(calibration_sources),
    }

    second_fit = tmp_path / "second-fit"
    second_calibration = tmp_path / "second-calibration"
    materialize_reference_splits(
        source,
        second_fit,
        second_calibration,
        kind="graph",
        calibration_fraction=0.5,
        seed=73,
        file_mode="copy",
    )
    assert set(_artifact_sources(second_fit)) == set(fit_sources)
    assert set(_artifact_sources(second_calibration)) == set(calibration_sources)

    source_manifest_hash = _sha256_file(source / "manifest.json")
    for role, directory in (("fit", fit), ("calibration", calibration)):
        manifest_path = directory / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        actual_hashes = {
            path.name: _sha256_file(path) for path in sorted(directory.glob("*.pt"))
        }
        assert manifest["state"] == "complete"
        assert manifest["extraction_spec"] == spec
        assert manifest["extraction_fingerprint"] == fingerprint
        assert manifest["graph_files"] == len(actual_hashes)
        assert manifest["graph_files_sha256"] == actual_hashes
        assert manifest["materialization"] == {
            "schema": "source-group-reference-split-v1",
            "role": role,
            "kind": "graph",
            "source_dir": str(source.resolve()),
            "source_manifest_sha256": source_manifest_hash,
            "grouping_key": "source_id",
            "seed": 73,
            "calibration_fraction": 0.5,
            "file_mode": "hardlink",
            "source_files": 5,
            "source_groups": 4,
        }
        validation = json.loads(
            (directory / "validation_report.json").read_text(encoding="utf-8")
        )
        assert validation["status"] == "pass"
        assert validation["manifest_sha256"] == _sha256_file(manifest_path)
        assert validation["source_manifest_sha256"] == source_manifest_hash
        for name in actual_hashes:
            assert os.path.samefile(source / name, directory / name)


def test_cache_materialization_copy_writes_complete_subset_inventories(
    tmp_path: Path,
) -> None:
    source = tmp_path / "cache-source"
    spec, fingerprint = _write_formal_train_directory(
        source,
        kind="cache",
        source_ids=["source-a", "source-b", "source-c", "source-d"],
    )
    fit = tmp_path / "cache-fit"
    calibration = tmp_path / "cache-calibration"

    materialize_reference_splits(
        source,
        fit,
        calibration,
        kind="cache",
        calibration_fraction=0.25,
        seed=11,
        file_mode="copy",
    )

    for role, directory in (("fit", fit), ("calibration", calibration)):
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        actual_names = sorted(path.name for path in directory.glob("*.pt"))
        actual_hashes = {name: _sha256_file(directory / name) for name in actual_names}
        assert manifest["state"] == "complete"
        assert manifest["attention_cache_spec"] == spec
        assert manifest["attention_cache_fingerprint"] == fingerprint
        assert manifest["cache_files"] == len(actual_names)
        assert manifest["cache_file_names"] == actual_names
        assert manifest["cache_files_sha256"] == actual_hashes
        assert manifest["materialization"]["role"] == role
        assert manifest["materialization"]["file_mode"] == "copy"
        assert not (directory / "validation_report.json").exists()
        for name in actual_names:
            assert not os.path.samefile(source / name, directory / name)


def test_materialization_cli_writes_a_machine_readable_report(tmp_path: Path) -> None:
    source = tmp_path / "cli-source"
    _write_formal_train_directory(
        source,
        kind="graph",
        source_ids=["source-a", "source-b", "source-c"],
    )
    fit = tmp_path / "cli-fit"
    calibration = tmp_path / "cli-calibration"
    report = tmp_path / "materialization.json"

    assert (
        main(
            [
                "materialize-reference-splits",
                "--source-dir",
                str(source),
                "--fit-dir",
                str(fit),
                "--calibration-dir",
                str(calibration),
                "--kind",
                "graph",
                "--calibration-fraction",
                "0.34",
                "--seed",
                "17",
                "--file-mode",
                "copy",
                "--output",
                str(report),
            ]
        )
        == 0
    )
    payload = json.loads(report.read_text(encoding="utf-8"))
    assert payload["status"] == "complete"
    assert payload["fit_dir"] == str(fit.resolve())
    assert payload["calibration_dir"] == str(calibration.resolve())


def test_materialization_rejects_existing_outputs_without_partial_creation(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source"
    _write_formal_train_directory(
        source,
        kind="graph",
        source_ids=["source-a", "source-b"],
    )
    fit = tmp_path / "fit"
    fit.mkdir()
    calibration = tmp_path / "calibration"

    with pytest.raises(FileExistsError, match="output already exists"):
        materialize_reference_splits(
            source,
            fit,
            calibration,
            kind="graph",
            calibration_fraction=0.5,
            seed=1,
        )

    assert not calibration.exists()


def test_materialization_rejects_nested_output_directories(tmp_path: Path) -> None:
    source = tmp_path / "source"
    _write_formal_train_directory(
        source,
        kind="graph",
        source_ids=["source-a", "source-b"],
    )
    fit = tmp_path / "new-output"
    calibration = fit / "calibration"

    with pytest.raises(ValueError, match="must not contain one another"):
        materialize_reference_splits(
            source,
            fit,
            calibration,
            kind="graph",
            calibration_fraction=0.5,
            seed=1,
        )

    assert not fit.exists()


def test_materialization_rejects_an_empty_source_group_partition(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source"
    _write_formal_train_directory(
        source,
        kind="cache",
        source_ids=["only-source", "only-source"],
    )
    fit = tmp_path / "fit"
    calibration = tmp_path / "calibration"

    with pytest.raises(ValueError, match="empty fit or calibration partition"):
        materialize_reference_splits(
            source,
            fit,
            calibration,
            kind="cache",
            calibration_fraction=0.5,
            seed=1,
        )

    assert not fit.exists()
    assert not calibration.exists()


def test_materialization_rejects_source_inventory_mismatch(tmp_path: Path) -> None:
    source = tmp_path / "source"
    _write_formal_train_directory(
        source,
        kind="graph",
        source_ids=["source-a", "source-b"],
    )
    manifest_path = source / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["graph_files_sha256"]["hypergraph_000.pt"] = "0" * 64
    _write_json(manifest_path, manifest)
    _write_json(
        source / "validation_report.json",
        {"status": "pass", "manifest_sha256": _sha256_file(manifest_path)},
    )

    with pytest.raises(ValueError, match="inventory"):
        materialize_reference_splits(
            source,
            tmp_path / "fit",
            tmp_path / "calibration",
            kind="graph",
            calibration_fraction=0.5,
            seed=1,
        )


@pytest.mark.parametrize("mismatch", ["manifest", "artifact"])
def test_materialization_rejects_fingerprint_mismatch(
    tmp_path: Path,
    mismatch: str,
) -> None:
    source = tmp_path / "source"
    _write_formal_train_directory(
        source,
        kind="cache",
        source_ids=["source-a", "source-b"],
    )
    manifest_path = source / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if mismatch == "manifest":
        manifest["attention_cache_fingerprint"] = "f" * 64
    else:
        artifact_path = source / "attention_000.pt"
        artifact = torch.load(artifact_path, map_location="cpu", weights_only=True)
        artifact["attention_cache_fingerprint"] = "f" * 64
        torch.save(artifact, artifact_path)
        manifest["cache_files_sha256"][artifact_path.name] = _sha256_file(artifact_path)
    _write_json(manifest_path, manifest)

    with pytest.raises(ValueError, match="fingerprint"):
        materialize_reference_splits(
            source,
            tmp_path / "fit",
            tmp_path / "calibration",
            kind="cache",
            calibration_fraction=0.5,
            seed=1,
        )
