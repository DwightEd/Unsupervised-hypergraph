"""Frozen, schema-bound recipes derived from development-set graph audits."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .detectors import DirectionalRobustEnsembleDetector
from .schemas import FeatureSchema

RAGTRUTH_ATTENTION_PATTERN_V1 = "ragtruth-attention-pattern-v1"


@dataclass(frozen=True)
class _FeatureDirection:
    name: str
    direction: int
    group: str


_RAGTRUTH_ATTENTION_PATTERN = (
    _FeatureDirection(
        "diagonal.response_head_means.std", -1, "attention_dispersion"
    ),
    _FeatureDirection("diagonal.response_values.std", -1, "attention_dispersion"),
    _FeatureDirection(
        "depth.response_minus_prompt_mean.d5", -1, "attention_dispersion"
    ),
    _FeatureDirection("depth.response_mean.d5", -1, "attention_dispersion"),
    _FeatureDirection(
        "topology.prompt_member_incidence_fraction", -1, "grounding_balance"
    ),
    _FeatureDirection(
        "topology.historical_response_member_fraction", 1, "grounding_balance"
    ),
    _FeatureDirection(
        "cache.retained_response_history_mass.q50", 1, "grounding_balance"
    ),
    _FeatureDirection(
        "cache.prompt_fraction_of_retained_mass.q50", -1, "grounding_balance"
    ),
    _FeatureDirection(
        "hyperedge.member_attention_mean.q50", 1, "concentration_locality"
    ),
    _FeatureDirection("hyperedge.member_count.q50", -1, "concentration_locality"),
    _FeatureDirection(
        "topology.normalized_causal_lag_mean", -1, "concentration_locality"
    ),
    _FeatureDirection(
        "cache.retained_history_density.q50", -1, "concentration_locality"
    ),
)


def build_directional_detector(
    schema: FeatureSchema,
    *,
    recipe_id: str = RAGTRUTH_ATTENTION_PATTERN_V1,
    eps: float = 1e-5,
) -> DirectionalRobustEnsembleDetector:
    """Resolve a frozen feature recipe against an exact feature schema."""

    if recipe_id != RAGTRUTH_ATTENTION_PATTERN_V1:
        raise ValueError(f"unknown directional detector recipe: {recipe_id}")
    if schema.schema_id != "cache_enriched_v1":
        raise ValueError(
            f"{recipe_id} requires the cache_enriched_v1 feature schema"
        )
    name_to_index = {name: index for index, name in enumerate(schema.names)}
    missing = [
        item.name
        for item in _RAGTRUTH_ATTENTION_PATTERN
        if item.name not in name_to_index
    ]
    if missing:
        raise ValueError("directional recipe features are absent: " + ", ".join(missing))

    group_names = tuple(dict.fromkeys(item.group for item in _RAGTRUTH_ATTENTION_PATTERN))
    group_to_index = {name: index for index, name in enumerate(group_names)}
    return DirectionalRobustEnsembleDetector(
        feature_indices=torch.tensor(
            [name_to_index[item.name] for item in _RAGTRUTH_ATTENTION_PATTERN]
        ),
        directions=torch.tensor(
            [item.direction for item in _RAGTRUTH_ATTENTION_PATTERN],
            dtype=torch.float64,
        ),
        group_ids=torch.tensor(
            [group_to_index[item.group] for item in _RAGTRUTH_ATTENTION_PATTERN]
        ),
        feature_names=tuple(item.name for item in _RAGTRUTH_ATTENTION_PATTERN),
        group_names=group_names,
        recipe_id=recipe_id,
        eps=eps,
    )


__all__ = ["RAGTRUTH_ATTENTION_PATTERN_V1", "build_directional_detector"]
