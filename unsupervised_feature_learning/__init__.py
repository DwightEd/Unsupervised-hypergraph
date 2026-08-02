"""Label-isolated response features and one-class baselines.

This package deliberately has no dependency on ``torch_geometric``.  It reads
the persisted attention hypergraph tensors through a strict whitelist and
never exposes annotation or provenance fields to a detector.
"""

from .features import FeatureVector, ResponseFeatureExtractor
from .detectors import (
    QuantileCalibrator,
    RobustDiagonalDetector,
    ShrinkageMahalanobisDetector,
)
from .schemas import FeatureSchema, get_feature_schema
from .splits import materialize_reference_splits
from .views import AttentionCacheView, AttentionLayout, HypergraphView

__all__ = [
    "AttentionCacheView",
    "AttentionLayout",
    "FeatureSchema",
    "FeatureVector",
    "HypergraphView",
    "QuantileCalibrator",
    "ResponseFeatureExtractor",
    "RobustDiagonalDetector",
    "ShrinkageMahalanobisDetector",
    "get_feature_schema",
    "materialize_reference_splits",
]
