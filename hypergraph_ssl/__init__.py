"""Direct self-supervised learning on weighted attention hypergraphs."""

from .data import build_label_free_graph, prepare_partial_cache

__all__ = ["build_label_free_graph", "prepare_partial_cache"]
