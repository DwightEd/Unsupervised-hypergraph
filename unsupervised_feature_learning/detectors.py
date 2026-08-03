"""Small one-class detectors with explicit, label-free fit APIs."""

from __future__ import annotations

import math
from typing import Any

import torch


def _matrix(features: torch.Tensor, *, allow_empty: bool = False) -> torch.Tensor:
    values = torch.as_tensor(features).detach().cpu().to(torch.float64)
    if values.ndim != 2:
        raise ValueError("features must have shape [samples, dimensions]")
    if not allow_empty and (values.size(0) == 0 or values.size(1) == 0):
        raise ValueError("features must be non-empty")
    if not torch.isfinite(values).all():
        raise ValueError("features must contain only finite values")
    return values


def _vector(values: torch.Tensor, name: str) -> torch.Tensor:
    tensor = torch.as_tensor(values).detach().cpu().to(torch.float64).flatten()
    if not tensor.numel() or not torch.isfinite(tensor).all():
        raise ValueError(f"{name} must be a non-empty finite vector")
    return tensor


def _coordinate_median(values: torch.Tensor) -> torch.Tensor:
    return torch.quantile(values, 0.5, dim=0)


def _robust_location_scale(
    values: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    location = _coordinate_median(values)
    absolute_deviation = (values - location).abs()
    mad_scale = 1.4826 * _coordinate_median(absolute_deviation)
    standard_scale = values.std(dim=0, unbiased=False)
    scale = torch.where(mad_scale > eps, mad_scale, standard_scale).clamp_min(eps)
    return location, scale


def _finite_float32(values: torch.Tensor, name: str) -> torch.Tensor:
    if not torch.isfinite(values).all():
        raise ValueError(f"{name} produced non-finite float64 values")
    converted = values.to(torch.float32)
    if not torch.isfinite(converted).all():
        raise ValueError(f"{name} exceeds the finite float32 range")
    return converted


class RobustDiagonalDetector:
    """Median/MAD standardized distance with no covariance inversion."""

    detector_type = "robust-diagonal"

    def __init__(self, *, eps: float = 1e-5):
        if not math.isfinite(float(eps)) or eps <= 0:
            raise ValueError("eps must be positive and finite")
        self.eps = float(eps)
        self.location: torch.Tensor | None = None
        self.scale: torch.Tensor | None = None

    def fit(self, features: torch.Tensor) -> "RobustDiagonalDetector":
        values = _matrix(features)
        self.location, self.scale = _robust_location_scale(values, self.eps)
        return self

    def score_samples(self, features: torch.Tensor) -> torch.Tensor:
        if self.location is None or self.scale is None:
            raise RuntimeError("detector must be fitted before scoring")
        values = _matrix(features)
        if values.size(1) != self.location.numel():
            raise ValueError("feature dimension does not match fitted detector")
        standardized = (values - self.location) / self.scale
        return _finite_float32(
            standardized.square().mean(dim=1).sqrt(),
            "robust-diagonal scoring",
        )

    def state_dict(self) -> dict[str, Any]:
        if self.location is None or self.scale is None:
            raise RuntimeError("cannot serialize an unfitted detector")
        return {
            "eps": self.eps,
            "location": self.location,
            "scale": self.scale,
        }

    @classmethod
    def from_state_dict(cls, state: dict[str, Any]) -> "RobustDiagonalDetector":
        if set(state) != {"eps", "location", "scale"}:
            raise ValueError("invalid robust-diagonal detector state")
        detector = cls(eps=float(state["eps"]))
        detector.location = _vector(state["location"], "location")
        detector.scale = _vector(state["scale"], "scale")
        if detector.location.shape != detector.scale.shape or bool(
            (detector.scale <= 0).any()
        ):
            raise ValueError("invalid robust-diagonal detector dimensions")
        return detector


class ShrinkageMahalanobisDetector:
    """Full-covariance distance regularized for N < D and constant columns."""

    detector_type = "shrinkage-mahalanobis"

    def __init__(self, *, shrinkage: float = 0.1, eps: float = 1e-5):
        if not math.isfinite(float(shrinkage)) or not 0.0 <= shrinkage <= 1.0:
            raise ValueError("shrinkage must lie in [0, 1]")
        if not math.isfinite(float(eps)) or eps <= 0:
            raise ValueError("eps must be positive and finite")
        self.shrinkage = float(shrinkage)
        self.eps = float(eps)
        self.feature_center: torch.Tensor | None = None
        self.feature_scale: torch.Tensor | None = None
        self.location: torch.Tensor | None = None
        self.cholesky: torch.Tensor | None = None

    def fit(self, features: torch.Tensor) -> "ShrinkageMahalanobisDetector":
        values = _matrix(features)
        self.feature_center, self.feature_scale = _robust_location_scale(
            values, self.eps
        )
        standardized = (values - self.feature_center) / self.feature_scale
        self.location = standardized.mean(dim=0)
        centered = standardized - self.location
        denominator = max(values.size(0) - 1, 1)
        empirical = centered.T @ centered / denominator
        dimension = values.size(1)
        average_variance = empirical.diagonal().mean().clamp_min(self.eps)
        covariance = (1.0 - self.shrinkage) * empirical
        covariance += (
            self.shrinkage
            * average_variance
            * torch.eye(dimension, dtype=torch.float64)
        )
        covariance.diagonal().add_(self.eps)
        cholesky, info = torch.linalg.cholesky_ex(covariance)
        if int(info.max()) != 0:
            raise ValueError("regularized covariance is not positive definite")
        self.cholesky = cholesky
        return self

    def score_samples(self, features: torch.Tensor) -> torch.Tensor:
        if (
            self.feature_center is None
            or self.feature_scale is None
            or self.location is None
            or self.cholesky is None
        ):
            raise RuntimeError("detector must be fitted before scoring")
        values = _matrix(features)
        if values.size(1) != self.location.numel():
            raise ValueError("feature dimension does not match fitted detector")
        standardized = (values - self.feature_center) / self.feature_scale
        centered = standardized - self.location
        solved = torch.cholesky_solve(centered.T, self.cholesky).T
        squared_distance = (centered * solved).sum(dim=1).clamp_min(0.0)
        return _finite_float32(
            squared_distance.sqrt(),
            "shrinkage-mahalanobis scoring",
        )

    def state_dict(self) -> dict[str, Any]:
        if (
            self.feature_center is None
            or self.feature_scale is None
            or self.location is None
            or self.cholesky is None
        ):
            raise RuntimeError("cannot serialize an unfitted detector")
        return {
            "shrinkage": self.shrinkage,
            "eps": self.eps,
            "feature_center": self.feature_center,
            "feature_scale": self.feature_scale,
            "location": self.location,
            "cholesky": self.cholesky,
        }

    @classmethod
    def from_state_dict(
        cls,
        state: dict[str, Any],
    ) -> "ShrinkageMahalanobisDetector":
        if set(state) != {
            "shrinkage",
            "eps",
            "feature_center",
            "feature_scale",
            "location",
            "cholesky",
        }:
            raise ValueError("invalid shrinkage-mahalanobis detector state")
        detector = cls(
            shrinkage=float(state["shrinkage"]),
            eps=float(state["eps"]),
        )
        detector.feature_center = _vector(state["feature_center"], "feature_center")
        detector.feature_scale = _vector(state["feature_scale"], "feature_scale")
        detector.location = _vector(state["location"], "location")
        if (
            detector.feature_center.shape != detector.location.shape
            or detector.feature_scale.shape != detector.location.shape
            or bool((detector.feature_scale <= 0).any())
        ):
            raise ValueError("invalid shrinkage-mahalanobis scaler dimensions")
        cholesky = torch.as_tensor(state["cholesky"]).detach().cpu().to(torch.float64)
        if (
            cholesky.ndim != 2
            or cholesky.shape[0] != cholesky.shape[1]
            or cholesky.shape[0] != detector.location.numel()
            or not torch.isfinite(cholesky).all()
            or bool((cholesky.diagonal() <= 0).any())
            or not torch.equal(cholesky, torch.tril(cholesky))
        ):
            raise ValueError("invalid shrinkage-mahalanobis Cholesky factor")
        detector.cholesky = cholesky
        return detector


class DirectionalRobustEnsembleDetector:
    """Group-balanced one-sided robust deviations from an unlabeled reference.

    Directions and feature groups are part of a frozen research recipe.  ``fit``
    only estimates coordinate medians and MAD scales; it never accepts labels.
    """

    detector_type = "directional-robust-ensemble"

    def __init__(
        self,
        *,
        feature_indices: torch.Tensor,
        directions: torch.Tensor,
        group_ids: torch.Tensor,
        feature_names: tuple[str, ...],
        group_names: tuple[str, ...],
        recipe_id: str,
        eps: float = 1e-5,
    ):
        if not math.isfinite(float(eps)) or eps <= 0:
            raise ValueError("eps must be positive and finite")
        raw_indices = torch.as_tensor(feature_indices).detach().cpu().flatten()
        if raw_indices.numel() == 0 or bool((raw_indices != raw_indices.round()).any()):
            raise ValueError("feature_indices must contain integers")
        indices = raw_indices.to(torch.long)
        direction_values = _vector(directions, "directions")
        raw_group_ids = torch.as_tensor(group_ids).detach().cpu().flatten()
        if raw_group_ids.numel() == 0 or bool(
            (raw_group_ids != raw_group_ids.round()).any()
        ):
            raise ValueError("group_ids must contain integers")
        groups = raw_group_ids.to(torch.long)
        count = indices.numel()
        if direction_values.numel() != count or groups.numel() != count:
            raise ValueError("directional detector vectors must have equal length")
        if (
            len(feature_names) != count
            or not all(isinstance(name, str) and name for name in feature_names)
            or len(set(feature_names)) != count
        ):
            raise ValueError("feature_names must be unique and match feature_indices")
        if bool((indices < 0).any()) or torch.unique(indices).numel() != count:
            raise ValueError("feature_indices must be unique and non-negative")
        if bool((direction_values.abs() != 1.0).any()):
            raise ValueError("directions must contain only -1 or +1")
        if bool((groups < 0).any()):
            raise ValueError("group_ids must be non-negative")
        unique_groups = torch.unique(groups, sorted=True)
        expected_groups = torch.arange(unique_groups.numel(), dtype=torch.long)
        if not torch.equal(unique_groups, expected_groups):
            raise ValueError("group_ids must be contiguous from zero")
        if (
            len(group_names) != unique_groups.numel()
            or not all(isinstance(name, str) and name for name in group_names)
            or len(set(group_names)) != len(group_names)
        ):
            raise ValueError("group_names must be unique and match group_ids")
        if not isinstance(recipe_id, str) or not recipe_id:
            raise ValueError("recipe_id must be a non-empty string")

        self.eps = float(eps)
        self.feature_indices = indices
        self.directions = direction_values
        self.group_ids = groups
        self.feature_names = tuple(feature_names)
        self.group_names = tuple(group_names)
        self.recipe_id = recipe_id
        self.input_dimension: int | None = None
        self.location: torch.Tensor | None = None
        self.scale: torch.Tensor | None = None

    def fit(self, features: torch.Tensor) -> DirectionalRobustEnsembleDetector:
        values = _matrix(features)
        if int(self.feature_indices.max()) >= values.size(1):
            raise ValueError("feature index exceeds the input dimension")
        selected = values[:, self.feature_indices]
        self.location, self.scale = _robust_location_scale(selected, self.eps)
        self.input_dimension = int(values.size(1))
        return self

    def _oriented_deviations(self, features: torch.Tensor) -> torch.Tensor:
        if self.location is None or self.scale is None or self.input_dimension is None:
            raise RuntimeError("detector must be fitted before scoring")
        values = _matrix(features)
        if values.size(1) != self.input_dimension:
            raise ValueError("feature dimension does not match fitted detector")
        selected = values[:, self.feature_indices]
        standardized = (selected - self.location) / self.scale
        return (standardized * self.directions).clamp_min(0.0)

    def score_components(self, features: torch.Tensor) -> dict[str, torch.Tensor]:
        oriented = self._oriented_deviations(features)
        result = {}
        for group_index, group_name in enumerate(self.group_names):
            group_values = oriented[:, self.group_ids == group_index]
            score = group_values.square().mean(dim=1).sqrt()
            result[group_name] = _finite_float32(
                score,
                f"directional component {group_name}",
            )
        return result

    def score_samples(self, features: torch.Tensor) -> torch.Tensor:
        components = self.score_components(features)
        stacked = torch.stack(
            [components[name].to(torch.float64) for name in self.group_names],
            dim=1,
        )
        return _finite_float32(
            stacked.mean(dim=1),
            "directional robust ensemble scoring",
        )

    def state_dict(self) -> dict[str, Any]:
        if self.location is None or self.scale is None or self.input_dimension is None:
            raise RuntimeError("cannot serialize an unfitted detector")
        return {
            "eps": self.eps,
            "feature_indices": self.feature_indices,
            "directions": self.directions,
            "group_ids": self.group_ids,
            "feature_names": list(self.feature_names),
            "group_names": list(self.group_names),
            "recipe_id": self.recipe_id,
            "input_dimension": self.input_dimension,
            "location": self.location,
            "scale": self.scale,
        }

    @classmethod
    def from_state_dict(
        cls,
        state: dict[str, Any],
    ) -> DirectionalRobustEnsembleDetector:
        expected = {
            "eps",
            "feature_indices",
            "directions",
            "group_ids",
            "feature_names",
            "group_names",
            "recipe_id",
            "input_dimension",
            "location",
            "scale",
        }
        if set(state) != expected:
            raise ValueError("invalid directional robust ensemble detector state")
        detector = cls(
            eps=float(state["eps"]),
            feature_indices=torch.as_tensor(state["feature_indices"]),
            directions=torch.as_tensor(state["directions"]),
            group_ids=torch.as_tensor(state["group_ids"]),
            feature_names=tuple(state["feature_names"]),
            group_names=tuple(state["group_names"]),
            recipe_id=str(state["recipe_id"]),
        )
        raw_input_dimension = state["input_dimension"]
        if isinstance(raw_input_dimension, bool) or not isinstance(
            raw_input_dimension, int
        ):
            raise ValueError("invalid directional detector input dimension")
        input_dimension = raw_input_dimension
        if input_dimension <= int(detector.feature_indices.max()):
            raise ValueError("invalid directional detector input dimension")
        detector.input_dimension = input_dimension
        detector.location = _vector(state["location"], "location")
        detector.scale = _vector(state["scale"], "scale")
        if detector.location.numel() != detector.feature_indices.numel() or (
            detector.scale.shape != detector.location.shape
        ) or bool((detector.scale <= 0).any()):
            raise ValueError("invalid directional detector scaler dimensions")
        return detector


class QuantileCalibrator:
    """Unlabeled score threshold fitted on a separate calibration reference."""

    def __init__(self):
        self.threshold: float | None = None
        self.quantile: float | None = None

    def fit(
        self,
        scores: torch.Tensor,
        *,
        quantile: float = 0.95,
    ) -> "QuantileCalibrator":
        values = _vector(scores, "scores")
        if not math.isfinite(float(quantile)) or not 0.0 < quantile < 1.0:
            raise ValueError("quantile must lie strictly between 0 and 1")
        self.quantile = float(quantile)
        self.threshold = float(torch.quantile(values, self.quantile))
        return self

    def predict(self, scores: torch.Tensor) -> torch.Tensor:
        if self.threshold is None:
            raise RuntimeError("calibrator must be fitted before prediction")
        values = _vector(scores, "scores")
        return values > self.threshold


def detector_from_state(
    detector_type: str,
    state: dict[str, Any],
) -> (
    RobustDiagonalDetector
    | ShrinkageMahalanobisDetector
    | DirectionalRobustEnsembleDetector
):
    if detector_type == RobustDiagonalDetector.detector_type:
        return RobustDiagonalDetector.from_state_dict(state)
    if detector_type == ShrinkageMahalanobisDetector.detector_type:
        return ShrinkageMahalanobisDetector.from_state_dict(state)
    if detector_type == DirectionalRobustEnsembleDetector.detector_type:
        return DirectionalRobustEnsembleDetector.from_state_dict(state)
    raise ValueError(f"unknown detector type: {detector_type}")


__all__ = [
    "DirectionalRobustEnsembleDetector",
    "QuantileCalibrator",
    "RobustDiagonalDetector",
    "ShrinkageMahalanobisDetector",
    "detector_from_state",
]
