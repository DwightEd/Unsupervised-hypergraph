"""Streaming preparation and label-free storage for attributed graphs."""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from .data import GRAPH_SCHEMA, build_label_free_attribute_graph


PREPARED_SCHEMA = "attention-attribute-graph-prepared-v1"


def _rank_source(source_id: str, seed: int) -> tuple[str, str]:
    digest = hashlib.sha256(f"{seed}\0{source_id}".encode()).hexdigest()
    return digest, source_id


def _source_partitions(
    source_ids: set[str],
    *,
    validation_fraction: float,
    test_fraction: float,
    seed: int,
) -> dict[str, str]:
    if not all(
        math.isfinite(value) and value > 0
        for value in (validation_fraction, test_fraction)
    ) or validation_fraction + test_fraction >= 1:
        raise ValueError("split fractions must be positive and sum below one")
    ranked = sorted(source_ids, key=lambda value: _rank_source(value, seed))
    validation_count = math.floor(len(ranked) * validation_fraction + 0.5)
    test_count = math.floor(len(ranked) * test_fraction + 0.5)
    if min(validation_count, test_count) <= 0:
        raise ValueError("split needs at least one validation and test source")
    if validation_count + test_count >= len(ranked):
        raise ValueError("split leaves no training source")
    result = {source: "test" for source in ranked[:test_count]}
    result.update(
        {
            source: "validation"
            for source in ranked[test_count : test_count + validation_count]
        }
    )
    result.update({source: "train" for source in ranked if source not in result})
    return result


def _atomic_text(path: Path, content: str) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(content, encoding="utf-8")
    os.replace(temporary, path)


def _jsonl(rows: list[dict[str, Any]]) -> str:
    return "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows)


def prepare_partial_cache(
    input_dir: str | Path,
    output_dir: str | Path,
    *,
    tau: float,
    validation_fraction: float = 0.2,
    test_fraction: float = 0.2,
    seed: int = 20260803,
    max_samples: int | None = None,
    on_sample: Callable[[int, int], None] | None = None,
) -> dict[str, Any]:
    """Stream an incomplete attention cache into attributed graph artifacts."""

    source = Path(input_dir).resolve(strict=True)
    destination = Path(output_dir).resolve(strict=False)
    if not source.is_dir():
        raise ValueError("input_dir must be a directory")
    if destination.exists():
        raise FileExistsError(f"refusing to overwrite: {destination}")
    paths = sorted(source.glob("attention_*.pt"), key=lambda path: path.name)
    if max_samples is not None:
        if max_samples <= 0:
            raise ValueError("max_samples must be positive")
        paths = paths[:max_samples]
    if not paths:
        raise ValueError("input cache contains no attention_*.pt files")

    graph_dir = destination / "graphs"
    index_rows: list[dict[str, Any]] = []
    label_rows: list[dict[str, Any]] = []
    source_ids: set[str] = set()
    response_ids: set[str] = set()
    layouts: set[tuple[int, int]] = set()
    destination.mkdir(parents=True, exist_ok=False)
    graph_dir.mkdir()
    try:
        for current, path in enumerate(paths, start=1):
            cache = torch.load(path, map_location="cpu", weights_only=True)
            if not isinstance(cache, dict):
                raise ValueError(f"cache is not a tensor dictionary: {path}")
            graph, labels = build_label_free_attribute_graph(cache, tau=tau)
            response_id = str(graph["response_id"])
            if response_id in response_ids:
                raise ValueError(f"duplicate response_id: {response_id}")
            response_ids.add(response_id)
            source_ids.add(str(graph["source_id"]))
            graph_name = f"{path.stem}.pt"
            torch.save(graph, graph_dir / graph_name)
            index_rows.append(
                {
                    "response_id": response_id,
                    "source_id": graph["source_id"],
                    "graph_path": f"graphs/{graph_name}",
                    "nodes": int(graph["response_tokens"]),
                    "edges": int(graph["edge_weight"].numel()),
                }
            )
            label_rows.append(labels)
            layouts.add(
                (
                    int(cache["num_attention_layers"]),
                    int(cache["num_attention_heads"]),
                )
            )
            del cache, graph
            if on_sample is not None:
                on_sample(current, len(paths))

        roles = _source_partitions(
            source_ids,
            validation_fraction=validation_fraction,
            test_fraction=test_fraction,
            seed=seed,
        )
        for row in index_rows:
            row["partition"] = roles[str(row["source_id"])]
        if len(layouts) != 1:
            raise ValueError(f"cache layouts do not match: {sorted(layouts)}")
        _atomic_text(destination / "index.jsonl", _jsonl(index_rows))
        _atomic_text(
            destination / "evaluation_labels.jsonl",
            _jsonl(label_rows),
        )
        counts = {
            partition: sum(row["partition"] == partition for row in index_rows)
            for partition in ("train", "validation", "test")
        }
        source_sets = {
            partition: {
                str(row["source_id"])
                for row in index_rows
                if row["partition"] == partition
            }
            for partition in counts
        }
        overlap = {
            "train_validation": len(source_sets["train"] & source_sets["validation"]),
            "train_test": len(source_sets["train"] & source_sets["test"]),
            "validation_test": len(
                source_sets["validation"] & source_sets["test"]
            ),
        }
        layers, heads = next(iter(layouts))
        report = {
            "schema": PREPARED_SCHEMA,
            "graph_schema": GRAPH_SCHEMA,
            "status": "complete",
            "warning": "exploratory_partial_cache_inventory",
            "input_dir": str(source),
            "samples": len(index_rows),
            "sample_counts": counts,
            "source_overlap": overlap,
            "tau": float(tau),
            "seed": seed,
            "validation_fraction": validation_fraction,
            "test_fraction": test_fraction,
            "num_layers": layers,
            "num_heads": heads,
        }
        _atomic_text(
            destination / "manifest.json",
            json.dumps(report, indent=2, sort_keys=True) + "\n",
        )
        return report
    except BaseException:
        shutil.rmtree(destination)
        raise


@dataclass(frozen=True)
class GraphIndexRow:
    response_id: str
    source_id: str
    graph_path: str
    partition: str
    nodes: int
    edges: int


class PreparedAttributeGraphStore:
    """Training-only store; it never opens the evaluation label sidecar."""

    def __init__(self, directory: str | Path) -> None:
        self.directory = Path(directory).resolve(strict=True)
        self.manifest = json.loads(
            (self.directory / "manifest.json").read_text(encoding="utf-8")
        )
        if self.manifest.get("schema") != PREPARED_SCHEMA:
            raise ValueError("unsupported prepared attributed-graph schema")
        rows = [
            json.loads(line)
            for line in (self.directory / "index.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if line.strip()
        ]
        self.rows = tuple(GraphIndexRow(**row) for row in rows)
        if not self.rows:
            raise ValueError("prepared graph index is empty")

    def _load(self, row: GraphIndexRow) -> dict[str, Any]:
        path = (self.directory / row.graph_path).resolve(strict=True)
        if self.directory not in path.parents:
            raise ValueError("graph path escapes prepared directory")
        graph = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(graph, dict) or graph.get("schema") != GRAPH_SCHEMA:
            raise ValueError(f"invalid attributed graph: {path}")
        if graph.get("response_id") != row.response_id:
            raise ValueError("graph response_id disagrees with index")
        return graph

    def iter_partition(self, partition: str) -> Iterator[dict[str, Any]]:
        if partition not in {"train", "validation", "test"}:
            raise ValueError("partition must be train, validation, or test")
        for row in self.rows:
            if row.partition == partition:
                yield self._load(row)


__all__ = [
    "GraphIndexRow",
    "PREPARED_SCHEMA",
    "PreparedAttributeGraphStore",
    "prepare_partial_cache",
]
