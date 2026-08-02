"""Versioned, fixed-width feature schemas."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass


_STAT_NAMES = ("mean", "std", "q10", "q50", "q90")
_DEPTH_GRID = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)


def _statistics(prefix: str) -> tuple[str, ...]:
    return tuple(f"{prefix}.{stat}" for stat in _STAT_NAMES)


_CORE_NAMES = (
    "boundary.log1p_prompt_tokens",
    "boundary.log1p_response_tokens",
    "boundary.response_fraction",
    "boundary.has_edges",
    *_statistics("diagonal.response_values"),
    *_statistics("diagonal.response_token_means"),
    *_statistics("diagonal.response_head_means"),
    *_statistics("diagonal.response_minus_prompt_head_means"),
    *_statistics("hyperedge.member_attention_mean"),
    *_statistics("hyperedge.member_attention_max"),
    *_statistics("hyperedge.member_count"),
    "topology.log1p_hyperedges",
    "topology.log1p_incidences",
    "topology.hyperedges_per_response_token",
    "topology.incidences_per_hyperedge",
    "topology.prompt_crossing_edge_fraction",
    "topology.prompt_member_incidence_fraction",
    "topology.historical_response_member_fraction",
    "topology.unique_response_centers_fraction",
    "topology.active_flat_head_fraction",
    "topology.normalized_edge_count_entropy_over_heads",
    "topology.edge_occupancy",
    "topology.normalized_causal_lag_mean",
    "topology.normalized_causal_lag_q90",
)

_DEPTH_NAMES = tuple(
    f"depth.response_mean.d{index}" for index in range(len(_DEPTH_GRID))
) + tuple(
    f"depth.response_minus_prompt_mean.d{index}"
    for index in range(len(_DEPTH_GRID))
)

_CACHE_NAMES = (
    *_statistics("cache.retained_history_density"),
    *_statistics("cache.retained_historical_mass"),
    *_statistics("cache.retained_prompt_mass"),
    *_statistics("cache.retained_response_history_mass"),
    *_statistics("cache.prompt_fraction_of_retained_mass"),
    *_statistics("cache.unresolved_attention_mass_upper_bound"),
)


@dataclass(frozen=True)
class FeatureSchema:
    """Names and semantic hash for one feature vector layout."""

    schema_id: str
    names: tuple[str, ...]
    semantic_parameters: tuple[tuple[str, str], ...] = ()

    @property
    def dimension(self) -> int:
        return len(self.names)

    @property
    def sha256(self) -> str:
        material = {
            "schema_id": self.schema_id,
            "names": self.names,
            "semantic_parameters": self.semantic_parameters,
            "statistics": "population_std_and_linear_quantiles",
            "depth_grid": _DEPTH_GRID,
        }
        payload = json.dumps(
            material,
            ensure_ascii=True,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()


def get_feature_schema(
    schema_id: str,
    *,
    tau: float | None = None,
) -> FeatureSchema:
    """Return a schema, including cache threshold semantics in its hash."""

    if schema_id == "graph_core_v1":
        if tau is not None:
            raise ValueError("graph_core_v1 does not accept tau")
        return FeatureSchema(schema_id, _CORE_NAMES)
    if schema_id == "graph_depth6_v1":
        if tau is not None:
            raise ValueError("graph_depth6_v1 does not accept tau")
        return FeatureSchema(schema_id, _CORE_NAMES + _DEPTH_NAMES)
    if schema_id == "cache_enriched_v1":
        if tau is None or not math.isfinite(float(tau)):
            raise ValueError("cache_enriched_v1 requires a finite tau")
        if not 0.0 <= float(tau) <= 1.0:
            raise ValueError("tau must lie in [0, 1]")
        parameter = (("strict_attention_tau", float(tau).hex()),)
        return FeatureSchema(
            schema_id,
            _CORE_NAMES + _DEPTH_NAMES + _CACHE_NAMES,
            parameter,
        )
    raise ValueError(f"unknown feature schema: {schema_id}")


__all__ = ["FeatureSchema", "get_feature_schema"]

