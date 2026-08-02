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
) -> RobustDiagonalDetector | ShrinkageMahalanobisDetector:
    if detector_type == RobustDiagonalDetector.detector_type:
        return RobustDiagonalDetector.from_state_dict(state)
    if detector_type == ShrinkageMahalanobisDetector.detector_type:
        return ShrinkageMahalanobisDetector.from_state_dict(state)
    raise ValueError(f"unknown detector type: {detector_type}")


__all__ = [
    "QuantileCalibrator",
    "RobustDiagonalDetector",
    "ShrinkageMahalanobisDetector",
    "detector_from_state",
]
