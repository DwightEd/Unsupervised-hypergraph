"""Free-proportion two-mode clustering with behavior-only orientation."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.mixture import GaussianMixture


@dataclass(frozen=True)
class OrientedDiagonalGMM:
    weights: np.ndarray
    means: np.ndarray
    covariances: np.ndarray
    component_anchor: np.ndarray
    hallucination_component: int

    def __post_init__(self) -> None:
        if self.weights.shape != (2,):
            raise ValueError("mixture requires exactly two weights")
        if self.means.ndim != 2 or self.means.shape[0] != 2:
            raise ValueError("mixture means must have shape [2, dimensions]")
        if self.covariances.shape != self.means.shape:
            raise ValueError("diagonal covariance shape mismatch")
        if self.component_anchor.shape != (2,):
            raise ValueError("component anchors must have shape [2]")
        if self.hallucination_component not in {0, 1}:
            raise ValueError("hallucination component must be 0 or 1")
        if not np.isclose(self.weights.sum(), 1.0):
            raise ValueError("mixture weights must sum to one")
        if np.any(self.weights <= 0) or np.any(self.covariances <= 0):
            raise ValueError("mixture weights and variances must be positive")

    def to_dict(self) -> dict[str, Any]:
        return {
            "weights": self.weights.tolist(),
            "means": self.means.tolist(),
            "covariances": self.covariances.tolist(),
            "component_anchor": self.component_anchor.tolist(),
            "hallucination_component": self.hallucination_component,
            "orientation_margin": float(abs(np.diff(self.component_anchor)[0])),
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> OrientedDiagonalGMM:
        return cls(
            weights=np.asarray(value["weights"], dtype=np.float64),
            means=np.asarray(value["means"], dtype=np.float64),
            covariances=np.asarray(value["covariances"], dtype=np.float64),
            component_anchor=np.asarray(value["component_anchor"], dtype=np.float64),
            hallucination_component=int(value["hallucination_component"]),
        )


def _matrix(values: Any, name: str, *, min_samples: int) -> np.ndarray:
    matrix = np.asarray(values, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] < min_samples or matrix.shape[1] == 0:
        raise ValueError(f"{name} must have shape [samples, dimensions]")
    if not np.isfinite(matrix).all():
        raise ValueError(f"{name} must contain finite values")
    return matrix


def fit_oriented_diagonal_gmm(
    embeddings: Any,
    semantic_anchor: Any,
    *,
    seed: int,
    n_init: int = 10,
    reg_covar: float = 1e-5,
) -> OrientedDiagonalGMM:
    """Learn both modes and their proportions without correctness labels."""

    values = _matrix(embeddings, "embeddings", min_samples=2)
    anchors = np.asarray(semantic_anchor, dtype=np.float64).reshape(-1)
    if anchors.shape != (values.shape[0],) or not np.isfinite(anchors).all():
        raise ValueError("semantic anchor must align with embeddings")
    if n_init <= 0 or reg_covar <= 0:
        raise ValueError("n_init and reg_covar must be positive")
    estimator = GaussianMixture(
        n_components=2,
        covariance_type="diag",
        n_init=n_init,
        reg_covar=reg_covar,
        random_state=seed,
    ).fit(values)
    responsibilities = estimator.predict_proba(values)
    component_mass = responsibilities.sum(axis=0)
    component_anchor = (responsibilities.T @ anchors) / np.maximum(
        component_mass,
        np.finfo(np.float64).eps,
    )
    hallucination_component = int(np.argmax(component_anchor))
    return OrientedDiagonalGMM(
        weights=estimator.weights_.astype(np.float64),
        means=estimator.means_.astype(np.float64),
        covariances=estimator.covariances_.astype(np.float64),
        component_anchor=component_anchor,
        hallucination_component=hallucination_component,
    )


def score_oriented_diagonal_gmm(
    model: OrientedDiagonalGMM,
    embeddings: Any,
) -> np.ndarray:
    values = _matrix(embeddings, "embeddings", min_samples=1)
    if values.shape[1] != model.means.shape[1]:
        raise ValueError("embedding dimension does not match mixture")
    differences = values[:, None, :] - model.means[None, :, :]
    log_density = -0.5 * (
        np.sum(
            np.log(2.0 * math.pi * model.covariances)[None, :, :]
            + differences**2 / model.covariances[None, :, :],
            axis=2,
        )
    )
    log_joint = log_density + np.log(model.weights)[None, :]
    log_joint -= log_joint.max(axis=1, keepdims=True)
    posterior = np.exp(log_joint)
    posterior /= posterior.sum(axis=1, keepdims=True)
    return posterior[:, model.hallucination_component]


def scores_to_segments(
    scores: Sequence[float],
    *,
    threshold: float = 0.5,
) -> list[dict[str, float | int]]:
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must lie in [0, 1]")
    values = [float(value) for value in scores]
    if any(not math.isfinite(value) or not 0.0 <= value <= 1.0 for value in values):
        raise ValueError("token scores must be finite probabilities")
    segments = []
    start = None
    for index in range(len(values) + 1):
        positive = index < len(values) and values[index] >= threshold
        if positive and start is None:
            start = index
        if not positive and start is not None:
            end = index - 1
            segments.append(
                {
                    "start": start,
                    "end": end,
                    "mean_score": sum(values[start:index]) / (index - start),
                }
            )
            start = None
    return segments


__all__ = [
    "OrientedDiagonalGMM",
    "fit_oriented_diagonal_gmm",
    "score_oriented_diagonal_gmm",
    "scores_to_segments",
]
