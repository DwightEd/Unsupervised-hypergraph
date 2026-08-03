"""Prepare label-isolated weighted hypergraphs from partial attention caches."""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch

from unsupervised_feature_learning.views import AttentionCacheView


GRAPH_SCHEMA = "attention-hypergraph-ssl-v1"
PREPARED_SCHEMA = "attention-hypergraph-ssl-prepared-v1"
FORBIDDEN_TRAINING_KEYS = frozenset(
    {
        "label",
        "labels",
        "y",
        "y_token",
        "response_label",
        "response_token_labels",
        "quality",
        "label_policy",
    }
)


def _scalar_text(source: dict[str, Any], key: str) -> str:
    value = source.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"attention cache requires non-empty {key}")
    return value


def _validate_tau(tau: float, floor: float) -> float:
    value = float(tau)
    if not math.isfinite(value) or not 0.0 < value <= 1.0:
        raise ValueError("tau must be finite and lie in (0, 1]")
    if value < floor:
        raise ValueError(
            f"requested tau={value} is below cached attention floor {floor}"
        )
    return value


def _weighted_self_reliance(
    rows: torch.Tensor,
    columns: torch.Tensor,
    weights: torch.Tensor,
    *,
    response_idx: int,
    response_tokens: int,
) -> tuple[torch.Tensor, float]:
    relative_centers = rows.remainder(response_tokens)
    response_mass = torch.zeros(response_tokens, dtype=torch.float32)
    history_mass = torch.zeros(response_tokens, dtype=torch.float32)
    history_mass.index_add_(0, relative_centers, weights)
    is_response_history = columns >= response_idx
    response_mass.index_add_(
        0,
        relative_centers[is_response_history],
        weights[is_response_history],
    )
    token_anchor = torch.full((response_tokens,), 0.5, dtype=torch.float32)
    observed = history_mass > 0
    token_anchor[observed] = response_mass[observed] / history_mass[observed]
    total = float(history_mass.sum().item())
    graph_anchor = float(response_mass.sum().item() / total) if total > 0 else 0.5
    return token_anchor, graph_anchor


def build_label_free_graph(
    cache: dict[str, Any],
    *,
    tau: float,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return a training graph and a physically separate evaluation record."""

    view = AttentionCacheView.from_object(cache)
    threshold = _validate_tau(tau, view.attention_floor)
    source_id = _scalar_text(cache, "source_id")
    response_id = _scalar_text(cache, "response_id")

    row_lengths = view.row_ptr[1:] - view.row_ptr[:-1]
    all_rows = torch.repeat_interleave(
        torch.arange(row_lengths.numel(), dtype=torch.long),
        row_lengths,
    )
    keep = view.values > threshold
    kept_rows = all_rows[keep]
    kept_columns = view.columns[keep]
    kept_values = view.values[keep].to(torch.float32)
    kept_counts = torch.bincount(
        kept_rows,
        minlength=row_lengths.numel(),
    )
    active_rows = torch.nonzero(kept_counts > 0, as_tuple=False).flatten()
    history_counts = kept_counts[active_rows]
    member_counts = history_counts + 1
    edge_count = int(active_rows.numel())
    incidence_count = int(member_counts.sum().item())
    edge_ids = torch.repeat_interleave(
        torch.arange(edge_count, dtype=torch.long),
        member_counts,
    )
    center_positions = member_counts.cumsum(0) - 1
    history_positions = torch.ones(incidence_count, dtype=torch.bool)
    history_positions[center_positions] = False
    incidence_nodes = torch.empty(incidence_count, dtype=torch.long)
    incidence_weights = torch.empty(incidence_count, dtype=torch.float32)
    incidence_nodes[history_positions] = kept_columns
    incidence_weights[history_positions] = kept_values

    response_tokens = view.response_tokens
    flattened_heads = active_rows.div(response_tokens, rounding_mode="floor")
    centers = view.response_idx + active_rows.remainder(response_tokens)
    incidence_nodes[center_positions] = centers
    diagonal_flat = view.diagonal.reshape(view.layout.flattened_heads, -1)
    incidence_weights[center_positions] = diagonal_flat[flattened_heads, centers]
    token_anchor, graph_anchor = _weighted_self_reliance(
        kept_rows,
        kept_columns,
        kept_values,
        response_idx=view.response_idx,
        response_tokens=response_tokens,
    )

    graph = {
        "schema": GRAPH_SCHEMA,
        "source_id": source_id,
        "response_id": response_id,
        "tau": threshold,
        "cache_floor": view.attention_floor,
        "num_layers": view.layout.layers,
        "num_heads": view.layout.heads,
        "response_idx": view.response_idx,
        "node_attention": torch.as_tensor(cache["attention_diagonal"])
        .detach()
        .cpu()
        .permute(2, 0, 1)
        .reshape(
            view.total_tokens,
            view.layout.flattened_heads,
        ),
        "incidence_index": torch.stack([incidence_nodes, edge_ids]),
        "incidence_weight": incidence_weights,
        "edge_layer": flattened_heads.div(
            view.layout.heads,
            rounding_mode="floor",
        ),
        "edge_head": flattened_heads.remainder(view.layout.heads),
        "edge_center": centers,
        # Semantic anchors are never model inputs; they only resolve GMM label
        # permutation after unlabeled fitting.
        "token_self_reliance": token_anchor,
        "response_self_reliance": graph_anchor,
    }
    leaked = set(graph) & FORBIDDEN_TRAINING_KEYS
    if leaked:
        raise RuntimeError(f"training graph contains forbidden keys: {sorted(leaked)}")

    raw_labels = torch.as_tensor(cache.get("y_token")).flatten().to(torch.float32)
    if raw_labels.numel() != view.total_tokens:
        raise ValueError("y_token does not align with the attention cache")
    response_labels = (raw_labels[view.response_idx :] > 0).to(torch.int64)
    evaluation = {
        "response_id": response_id,
        "source_id": source_id,
        "response_label": int(response_labels.any().item()),
        "response_token_labels": response_labels.tolist(),
        "task_type": str(cache.get("task_type", "unknown")),
        "generator_model": str(cache.get("generator_model", "unknown")),
        "prompt_tokens": view.response_idx,
        "response_tokens": response_tokens,
    }
    return graph, evaluation


def _rank_source(source_id: str, seed: int) -> tuple[str, str]:
    digest = hashlib.sha256(f"{seed}\0{source_id}".encode("utf-8")).hexdigest()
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
        raise ValueError("split fractions must be positive and sum to less than one")
    ranked = sorted(source_ids, key=lambda value: _rank_source(value, seed))
    validation_count = math.floor(len(ranked) * validation_fraction + 0.5)
    test_count = math.floor(len(ranked) * test_fraction + 0.5)
    if validation_count <= 0 or test_count <= 0:
        raise ValueError("split requires at least one validation and test source")
    if validation_count + test_count >= len(ranked):
        raise ValueError("split leaves no training source")
    roles = {source_id: "test" for source_id in ranked[:test_count]}
    roles.update(
        {
            source_id: "validation"
            for source_id in ranked[test_count : test_count + validation_count]
        }
    )
    roles.update({source_id: "train" for source_id in ranked if source_id not in roles})
    return roles


def _atomic_write(path: Path, content: str) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(content, encoding="utf-8")
    os.replace(temporary, path)


def _json_lines(rows: list[dict[str, Any]]) -> str:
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
    """Materialize a label-free graph store from an incomplete cache snapshot."""

    source = Path(input_dir).resolve(strict=True)
    destination = Path(output_dir).resolve(strict=False)
    if not source.is_dir():
        raise ValueError("input_dir must be a directory")
    if destination.exists():
        raise FileExistsError(f"refusing to overwrite prepared directory: {destination}")
    paths = sorted(source.glob("attention_*.pt"), key=lambda path: path.name)
    if max_samples is not None:
        if max_samples <= 0:
            raise ValueError("max_samples must be positive")
        paths = paths[:max_samples]
    if not paths:
        raise ValueError("input directory contains no attention_*.pt files")

    source_ids: set[str] = set()
    response_ids: set[str] = set()
    graph_dir = destination / "graphs"
    index_rows: list[dict[str, Any]] = []
    label_rows: list[dict[str, Any]] = []
    layouts: set[tuple[int, int]] = set()
    destination.mkdir(parents=True, exist_ok=False)
    graph_dir.mkdir()
    try:
        # Stream one cache at a time. Attention payloads are large enough that
        # retaining the full snapshot in a Python list can exhaust host RAM.
        for sample_index, input_path in enumerate(paths, start=1):
            cache = torch.load(input_path, map_location="cpu", weights_only=True)
            if not isinstance(cache, dict):
                raise ValueError(f"cache is not a tensor dictionary: {input_path}")
            graph, labels = build_label_free_graph(cache, tau=tau)
            if graph["response_id"] in response_ids:
                raise ValueError(f"duplicate response_id: {graph['response_id']}")
            response_ids.add(graph["response_id"])
            source_ids.add(graph["source_id"])
            graph_name = f"{input_path.stem}.pt"
            graph_path = graph_dir / graph_name
            torch.save(graph, graph_path)
            index_rows.append(
                {
                    "response_id": graph["response_id"],
                    "source_id": graph["source_id"],
                    "graph_path": f"graphs/{graph_name}",
                    "nodes": int(graph["node_attention"].size(0)),
                    "hyperedges": int(graph["edge_layer"].numel()),
                    "incidences": int(graph["incidence_weight"].numel()),
                }
            )
            label_rows.append(labels)
            layouts.add((int(graph["num_layers"]), int(graph["num_heads"])))
            del cache, graph
            if on_sample is not None:
                on_sample(sample_index, len(paths))
        roles = _source_partitions(
            source_ids,
            validation_fraction=validation_fraction,
            test_fraction=test_fraction,
            seed=seed,
        )
        for row in index_rows:
            row["partition"] = roles[row["source_id"]]
        if len(layouts) != 1:
            raise ValueError(f"attention caches use inconsistent layouts: {layouts}")
        _atomic_write(destination / "index.jsonl", _json_lines(index_rows))
        _atomic_write(
            destination / "evaluation_labels.jsonl",
            _json_lines(label_rows),
        )
        counts = {
            role: sum(row["partition"] == role for row in index_rows)
            for role in ("train", "validation", "test")
        }
        source_sets = {
            role: {
                row["source_id"]
                for row in index_rows
                if row["partition"] == role
            }
            for role in counts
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
            "status": "complete",
            "warning": "exploratory_partial_cache_inventory",
            "input_dir": str(source),
            "samples": len(index_rows),
            "sample_counts": counts,
            "source_counts": {role: len(values) for role, values in source_sets.items()},
            "source_overlap": overlap,
            "tau": float(tau),
            "seed": seed,
            "validation_fraction": validation_fraction,
            "test_fraction": test_fraction,
            "num_layers": layers,
            "num_heads": heads,
        }
        _atomic_write(
            destination / "manifest.json",
            json.dumps(report, indent=2, sort_keys=True) + "\n",
        )
        return report
    except BaseException:
        shutil.rmtree(destination)
        raise


__all__ = [
    "FORBIDDEN_TRAINING_KEYS",
    "GRAPH_SCHEMA",
    "PREPARED_SCHEMA",
    "build_label_free_graph",
    "prepare_partial_cache",
]
