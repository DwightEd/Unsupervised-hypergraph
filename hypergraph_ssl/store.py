"""Read-only access to a prepared label-free hypergraph store."""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import torch

from .batch import _validated_graph
from .data import FORBIDDEN_TRAINING_KEYS, PREPARED_SCHEMA


@dataclass(frozen=True)
class GraphIndexRow:
    response_id: str
    source_id: str
    partition: str
    graph_path: str
    nodes: int
    hyperedges: int
    incidences: int


class PreparedGraphStore:
    """A training-only view that never opens the evaluation sidecar."""

    def __init__(self, directory: str | Path) -> None:
        self.directory = Path(directory).resolve(strict=True)
        manifest_path = self.directory / "manifest.json"
        index_path = self.directory / "index.jsonl"
        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if self.manifest.get("schema") != PREPARED_SCHEMA:
            raise ValueError("unsupported prepared graph manifest")
        if self.manifest.get("status") != "complete":
            raise ValueError("prepared graph store is incomplete")
        self._rows = tuple(self._load_index(index_path))
        if not self._rows:
            raise ValueError("prepared graph index is empty")

    @staticmethod
    def _load_index(path: Path) -> list[GraphIndexRow]:
        rows = []
        response_ids = set()
        for line_number, line in enumerate(
            path.read_text(encoding="utf-8").splitlines(),
            start=1,
        ):
            raw = json.loads(line)
            leaked = set(raw) & FORBIDDEN_TRAINING_KEYS
            if leaked:
                raise ValueError(
                    f"prepared index line {line_number} contains labels: {sorted(leaked)}"
                )
            row = GraphIndexRow(**raw)
            if row.partition not in {"train", "validation", "test"}:
                raise ValueError(f"invalid partition on index line {line_number}")
            if row.response_id in response_ids:
                raise ValueError(f"duplicate response_id on index line {line_number}")
            if min(row.nodes, row.hyperedges, row.incidences) < 0:
                raise ValueError(f"negative graph size on index line {line_number}")
            response_ids.add(row.response_id)
            rows.append(row)
        return rows

    def rows(self, partition: str) -> tuple[GraphIndexRow, ...]:
        if partition not in {"train", "validation", "test"}:
            raise ValueError("partition must be train, validation, or test")
        return tuple(row for row in self._rows if row.partition == partition)

    def load(self, row: GraphIndexRow) -> dict[str, Any]:
        path = (self.directory / row.graph_path).resolve(strict=True)
        if not path.is_relative_to(self.directory):
            raise ValueError("graph path escapes the prepared store")
        graph = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(graph, dict):
            raise ValueError(f"prepared graph is not a dictionary: {path}")
        graph = _validated_graph(graph)
        if graph["response_id"] != row.response_id:
            raise ValueError("prepared graph response_id disagrees with index")
        expected_layout = (
            int(self.manifest["num_layers"]),
            int(self.manifest["num_heads"]),
        )
        actual_layout = (int(graph["num_layers"]), int(graph["num_heads"]))
        if actual_layout != expected_layout:
            raise ValueError("prepared graph layout disagrees with manifest")
        if graph["node_attention"].size(1) != math.prod(expected_layout):
            raise ValueError("prepared graph node dimension disagrees with manifest")
        if float(graph["tau"]) != float(self.manifest["tau"]):
            raise ValueError("prepared graph tau disagrees with manifest")
        if graph["incidence_weight"].numel() != row.incidences:
            raise ValueError("prepared graph incidence count disagrees with index")
        return graph

    def iter_batches(
        self,
        partition: str,
        *,
        batch_size: int,
        max_batch_incidences: int | None,
        shuffle: bool,
        seed: int,
    ) -> Iterator[list[dict[str, Any]]]:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if max_batch_incidences is not None and max_batch_incidences <= 0:
            raise ValueError("max_batch_incidences must be positive")
        rows = list(self.rows(partition))
        if not rows:
            raise ValueError(f"prepared store has no {partition} rows")
        if shuffle:
            random.Random(seed).shuffle(rows)
        batch: list[dict[str, Any]] = []
        incidence_total = 0
        for row in rows:
            exceeds_count = len(batch) >= batch_size
            exceeds_budget = (
                max_batch_incidences is not None
                and batch
                and incidence_total + row.incidences > max_batch_incidences
            )
            if exceeds_count or exceeds_budget:
                yield batch
                batch = []
                incidence_total = 0
            graph = self.load(row)
            batch.append(graph)
            incidence_total += int(graph["incidence_weight"].numel())
        if batch:
            yield batch


__all__ = ["GraphIndexRow", "PreparedGraphStore"]
