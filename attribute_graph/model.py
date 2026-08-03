"""Free-proportion node mixtures for attention-only and attributed-graph views."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from hypergraph_ssl.mixture import (
    OrientedDiagonalGMM,
    fit_oriented_diagonal_gmm,
    score_oriented_diagonal_gmm,
)

from .data import NODE_ATTRIBUTE_NAMES
from .features import assemble_node_features


MODEL_SCHEMA = "attribute-graph-node-mixture-v1"
VARIANTS = ("attention_only", "attribute_graph")
NODE_PRIOR_DIRECTION = torch.tensor(
    [-1.0, 1.0, -1.0, -1.0, -1.0, 1.0],
    dtype=torch.float64,
)


@dataclass(frozen=True)
class FeatureNormalizer:
    mean: torch.Tensor
    scale: torch.Tensor

    def __post_init__(self) -> None:
        if self.mean.shape != (len(NODE_ATTRIBUTE_NAMES),):
            raise ValueError("normalizer mean has the wrong shape")
        if self.scale.shape != self.mean.shape or bool((self.scale <= 0).any()):
            raise ValueError("normalizer scale must be aligned and positive")

    @classmethod
    def fit(cls, values: torch.Tensor) -> FeatureNormalizer:
        matrix = torch.as_tensor(values, dtype=torch.float64)
        if matrix.ndim != 2 or matrix.shape[1] != len(NODE_ATTRIBUTE_NAMES):
            raise ValueError("node attributes have the wrong shape")
        if matrix.shape[0] < 2 or not bool(torch.isfinite(matrix).all()):
            raise ValueError("at least two finite nodes are required")
        mean = matrix.mean(dim=0)
        scale = matrix.std(dim=0, unbiased=False)
        scale = torch.where(scale > 1e-8, scale, torch.ones_like(scale))
        return cls(mean=mean, scale=scale)

    def transform(self, values: torch.Tensor) -> torch.Tensor:
        matrix = torch.as_tensor(values, dtype=torch.float64)
        if matrix.ndim != 2 or matrix.shape[1] != self.mean.numel():
            raise ValueError("node attributes do not align with normalizer")
        transformed = (matrix - self.mean) / self.scale
        if not bool(torch.isfinite(transformed).all()):
            raise ValueError("normalized node attributes are not finite")
        return transformed

    def to_dict(self) -> dict[str, Any]:
        return {"mean": self.mean.tolist(), "scale": self.scale.tolist()}

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> FeatureNormalizer:
        return cls(
            mean=torch.as_tensor(payload["mean"], dtype=torch.float64),
            scale=torch.as_tensor(payload["scale"], dtype=torch.float64),
        )


def node_prior_anchor(normalized_base: torch.Tensor) -> np.ndarray:
    values = torch.as_tensor(normalized_base, dtype=torch.float64)
    if values.ndim != 2 or values.shape[1] != NODE_PRIOR_DIRECTION.numel():
        raise ValueError("prior anchor requires the six registered node attributes")
    anchors = values @ NODE_PRIOR_DIRECTION / math.sqrt(values.size(1))
    return anchors.detach().cpu().numpy()


def pool_response_score(scores: torch.Tensor, *, temperature: float) -> float:
    values = torch.as_tensor(scores, dtype=torch.float64).flatten()
    if values.numel() == 0 or not bool(torch.isfinite(values).all()):
        raise ValueError("response pooling requires finite token scores")
    if bool(((values < 0) | (values > 1)).any()):
        raise ValueError("token scores must lie in [0, 1]")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be positive")
    result = temperature * (
        torch.logsumexp(values / temperature, dim=0)
        - math.log(values.numel())
    )
    return float(result.item())


@dataclass(frozen=True)
class AttributeGraphMixtureBundle:
    normalizer: FeatureNormalizer
    variants: dict[str, OrientedDiagonalGMM]
    response_temperature: float

    def __post_init__(self) -> None:
        if set(self.variants) != set(VARIANTS):
            raise ValueError("bundle requires both registered variants")
        if self.response_temperature <= 0:
            raise ValueError("response temperature must be positive")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": MODEL_SCHEMA,
            "node_attribute_names": list(NODE_ATTRIBUTE_NAMES),
            "node_prior_direction": NODE_PRIOR_DIRECTION.tolist(),
            "normalizer": self.normalizer.to_dict(),
            "response_temperature": self.response_temperature,
            "variants": {
                name: model.to_dict() for name, model in self.variants.items()
            },
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> AttributeGraphMixtureBundle:
        if payload.get("schema") != MODEL_SCHEMA:
            raise ValueError("unsupported attribute-graph model schema")
        if tuple(payload.get("node_attribute_names", ())) != NODE_ATTRIBUTE_NAMES:
            raise ValueError("model node attributes do not match this implementation")
        return cls(
            normalizer=FeatureNormalizer.from_dict(payload["normalizer"]),
            variants={
                name: OrientedDiagonalGMM.from_dict(value)
                for name, value in payload["variants"].items()
            },
            response_temperature=float(payload["response_temperature"]),
        )


def fit_mixture_bundle(
    graphs: list[dict[str, Any]],
    *,
    seed: int,
    n_init: int,
    reg_covar: float,
    response_temperature: float,
) -> AttributeGraphMixtureBundle:
    if not graphs:
        raise ValueError("training requires at least one graph")
    raw = torch.cat([torch.as_tensor(graph["node_attributes"]) for graph in graphs])
    normalizer = FeatureNormalizer.fit(raw)
    normalized_by_graph = [
        normalizer.transform(torch.as_tensor(graph["node_attributes"]))
        for graph in graphs
    ]
    anchors = np.concatenate(
        [node_prior_anchor(values) for values in normalized_by_graph]
    )
    variants = {}
    for variant in VARIANTS:
        features = torch.cat(
            [
                assemble_node_features(graph, values, variant=variant)
                for graph, values in zip(graphs, normalized_by_graph, strict=True)
            ]
        )
        variants[variant] = fit_oriented_diagonal_gmm(
            features.numpy(),
            anchors,
            seed=seed,
            n_init=n_init,
            reg_covar=reg_covar,
        )
    return AttributeGraphMixtureBundle(
        normalizer=normalizer,
        variants=variants,
        response_temperature=response_temperature,
    )


def fit_mixture_bundle_streaming(
    graph_factory: Callable[[], Iterable[dict[str, Any]]],
    *,
    seed: int,
    n_init: int,
    reg_covar: float,
    response_temperature: float,
) -> AttributeGraphMixtureBundle:
    """Fit without retaining graph edges from different responses together."""

    raw_batches = [
        torch.as_tensor(graph["node_attributes"], dtype=torch.float64)
        for graph in graph_factory()
    ]
    if not raw_batches:
        raise ValueError("training partition contains no graphs")
    normalizer = FeatureNormalizer.fit(torch.cat(raw_batches))
    variants = {}
    for variant in VARIANTS:
        feature_batches = []
        anchor_batches = []
        for graph in graph_factory():
            normalized = normalizer.transform(graph["node_attributes"])
            feature_batches.append(
                assemble_node_features(graph, normalized, variant=variant)
            )
            anchor_batches.append(node_prior_anchor(normalized))
        features = torch.cat(feature_batches)
        anchors = np.concatenate(anchor_batches)
        variants[variant] = fit_oriented_diagonal_gmm(
            features.numpy(),
            anchors,
            seed=seed,
            n_init=n_init,
            reg_covar=reg_covar,
        )
    return AttributeGraphMixtureBundle(
        normalizer=normalizer,
        variants=variants,
        response_temperature=response_temperature,
    )


def score_graph(
    bundle: AttributeGraphMixtureBundle,
    graph: dict[str, Any],
    *,
    variant: str,
) -> tuple[np.ndarray, float]:
    if variant not in bundle.variants:
        raise ValueError(f"unknown model variant: {variant}")
    normalized = bundle.normalizer.transform(
        torch.as_tensor(graph["node_attributes"])
    )
    features = assemble_node_features(graph, normalized, variant=variant)
    token_scores = score_oriented_diagonal_gmm(
        bundle.variants[variant],
        features.numpy(),
    )
    response_score = pool_response_score(
        torch.from_numpy(token_scores),
        temperature=bundle.response_temperature,
    )
    return token_scores, response_score


__all__ = [
    "AttributeGraphMixtureBundle",
    "FeatureNormalizer",
    "MODEL_SCHEMA",
    "NODE_PRIOR_DIRECTION",
    "VARIANTS",
    "fit_mixture_bundle",
    "fit_mixture_bundle_streaming",
    "node_prior_anchor",
    "pool_response_score",
    "score_graph",
]
