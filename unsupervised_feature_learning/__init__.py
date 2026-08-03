"""Label-isolated response features and one-class baselines.

This package deliberately has no dependency on ``torch_geometric``.  It reads
the persisted attention hypergraph tensors through a strict whitelist and
never exposes annotation or provenance fields to a detector.
"""

from .detectors import (
    DirectionalRobustEnsembleDetector,
    QuantileCalibrator,
    RobustDiagonalDetector,
    ShrinkageMahalanobisDetector,
)
from .features import FeatureVector, ResponseFeatureExtractor
from .schemas import FeatureSchema, get_feature_schema
from .splits import materialize_exploratory_splits, materialize_reference_splits
from .views import AttentionCacheView, AttentionLayout, HypergraphView

__all__ = [
    "AttentionCacheView",
    "AttentionLayout",
    "DirectionalRobustEnsembleDetector",
    "FeatureSchema",
    "FeatureVector",
    "HypergraphView",
    "QuantileCalibrator",
    "ResponseFeatureExtractor",
    "RobustDiagonalDetector",
    "ShrinkageMahalanobisDetector",
    "get_feature_schema",
    "materialize_exploratory_splits",
    "materialize_reference_splits",
]
