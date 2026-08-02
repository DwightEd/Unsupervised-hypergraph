"""Strict tensor-only views over persisted hypergraphs and attention caches."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch


_NO_DEFAULT = object()
_MISSING = object()


def _read(source: Mapping[str, Any] | Any, name: str, default: Any = _NO_DEFAULT):
    if isinstance(source, Mapping):
        if name in source:
            return source[name]
    else:
        try:
            return getattr(source, name)
        except AttributeError:
            pass
    if default is not _NO_DEFAULT:
        return default
    raise KeyError(f"missing required field: {name}")


def _read_alias(
    source: Mapping[str, Any] | Any,
    canonical: str,
    alias: str,
):
    value = _read(source, canonical, _MISSING)
    if value is not _MISSING:
        return value
    value = _read(source, alias, _MISSING)
    if value is not _MISSING:
        return value
    raise KeyError(f"missing required field: {canonical} (alias: {alias})")


def _scalar_int(value: Any, name: str) -> int:
    tensor = torch.as_tensor(value)
    if tensor.numel() != 1:
        raise ValueError(f"{name} must be a scalar integer")
    numeric = float(tensor.item())
    if not math.isfinite(numeric) or numeric != round(numeric):
        raise ValueError(f"{name} must be a scalar integer")
    return int(numeric)


def _long_tensor(value: Any, name: str) -> torch.Tensor:
    original = torch.as_tensor(value).detach().cpu()
    if original.is_floating_point():
        if not torch.isfinite(original).all() or not torch.equal(
            original, original.round()
        ):
            raise ValueError(f"{name} must contain finite integers")
    return original.to(torch.long)


def _float_tensor(value: Any, name: str) -> torch.Tensor:
    tensor = torch.as_tensor(value).detach().cpu().to(torch.float32)
    if not torch.isfinite(tensor).all():
        raise ValueError(f"{name} must contain only finite values")
    return tensor


@dataclass(frozen=True)
class AttentionLayout:
    layers: int
    heads: int

    def __post_init__(self):
        if self.layers <= 0 or self.heads <= 0:
            raise ValueError("attention layout dimensions must be positive")

    @property
    def flattened_heads(self) -> int:
        return self.layers * self.heads


def _optional_layout(
    source: Mapping[str, Any] | Any,
    explicit: AttentionLayout | None,
) -> AttentionLayout | None:
    raw_layers = _read(source, "num_attention_layers", _MISSING)
    raw_heads = _read(source, "num_attention_heads", _MISSING)
    if (raw_layers is _MISSING) != (raw_heads is _MISSING):
        raise ValueError("attention layout metadata is incomplete")
    stored = None
    if raw_layers is not _MISSING:
        stored = AttentionLayout(
            _scalar_int(raw_layers, "num_attention_layers"),
            _scalar_int(raw_heads, "num_attention_heads"),
        )
    if explicit is not None and stored is not None and explicit != stored:
        raise ValueError("explicit and stored attention layout disagree")
    layout = explicit or stored
    raw_flattened = _read(
        source,
        "num_flattened_attention_heads",
        _MISSING,
    )
    if raw_flattened is not _MISSING and layout is not None:
        if _scalar_int(raw_flattened, "num_flattened_attention_heads") != (
            layout.flattened_heads
        ):
            raise ValueError("flattened attention layout metadata is invalid")
    return layout


@dataclass(frozen=True)
class HypergraphView:
    x: torch.Tensor
    incidence: torch.Tensor
    edge_attr: torch.Tensor
    edge_mark: torch.Tensor
    member_counts: torch.Tensor
    response_idx: int
    layout: AttentionLayout | None

    @property
    def total_tokens(self) -> int:
        return int(self.x.size(0))

    @property
    def response_tokens(self) -> int:
        return self.total_tokens - self.response_idx

    @property
    def num_edges(self) -> int:
        return int(self.edge_attr.size(0))

    @classmethod
    def from_object(
        cls,
        source: Mapping[str, Any] | Any,
        *,
        layout: AttentionLayout | None = None,
    ) -> "HypergraphView":
        x = _float_tensor(_read(source, "x"), "x")
        incidence = _long_tensor(
            _read_alias(source, "he_incidence_index", "he_index"),
            "he_incidence_index",
        )
        edge_attr = _float_tensor(_read(source, "he_attr"), "he_attr")
        raw_mark = _read(source, "he_mark", None)
        if raw_mark is None:
            edge_mark = torch.empty((edge_attr.size(0), 2), dtype=torch.float32)
        else:
            edge_mark = _float_tensor(raw_mark, "he_mark")
        member_counts = _float_tensor(
            _read_alias(source, "he_member_counts", "he_count"),
            "he_member_counts",
        ).flatten()
        response_idx = _scalar_int(_read(source, "response_idx"), "response_idx")
        resolved_layout = _optional_layout(source, layout)

        if x.ndim != 2 or x.size(0) < 2 or x.size(1) < 1:
            raise ValueError("x must have shape [tokens, flattened_heads]")
        if bool(((x < 0.0) | (x > 1.0)).any()):
            raise ValueError("x attention features must lie in [0, 1]")
        total_tokens, flattened_heads = x.shape
        if not 0 < response_idx < total_tokens:
            raise ValueError("response_idx must split non-empty prompt and response")
        if resolved_layout is not None and (
            resolved_layout.flattened_heads != flattened_heads
        ):
            raise ValueError("attention layout does not match x feature width")
        if incidence.ndim != 2 or incidence.shape[0] != 2:
            raise ValueError("he_incidence_index must have shape [2, incidences]")
        if edge_attr.ndim != 2 or edge_attr.shape[1] != 3:
            raise ValueError("he_attr must have shape [hyperedges, 3]")
        edge_count = int(edge_attr.size(0))
        if raw_mark is None:
            edge_mark = torch.zeros((edge_count, 2), dtype=torch.float32)
        if edge_mark.shape != (edge_count, 2):
            raise ValueError("he_mark must have shape [hyperedges, 2]")
        if member_counts.shape != (edge_count,):
            raise ValueError("he_member_counts must have shape [hyperedges]")
        if bool(((edge_attr < 0.0) | (edge_attr > 1.0)).any()):
            raise ValueError("he_attr values must lie in [0, 1]")
        if edge_count and bool((edge_attr[:, 0] > edge_attr[:, 1] + 1e-6).any()):
            raise ValueError("hyperedge mean attention cannot exceed its maximum")
        if incidence.size(1) != int(member_counts.sum().round().item()):
            raise ValueError("hyperedge member counts do not match incidences")
        if bool((member_counts != member_counts.round()).any()):
            raise ValueError("hyperedge member counts must be integers")

        nodes, edges = incidence
        if edge_count == 0:
            if incidence.numel() or member_counts.numel():
                raise ValueError("empty hypergraph has non-empty incidence data")
            return cls(
                x,
                incidence,
                edge_attr,
                edge_mark,
                member_counts,
                response_idx,
                resolved_layout,
            )
        if nodes.numel() == 0:
            raise ValueError("non-empty hypergraph has no incidences")
        if int(nodes.min()) < 0 or int(nodes.max()) >= total_tokens:
            raise ValueError("hypergraph incidence contains an invalid node")
        if int(edges.min()) < 0 or int(edges.max()) >= edge_count:
            raise ValueError("hypergraph incidence contains an invalid edge id")
        observed_counts = torch.bincount(edges, minlength=edge_count).to(torch.float32)
        if not torch.equal(observed_counts, member_counts):
            raise ValueError("hyperedge member counts do not match incidences")
        if bool((member_counts < 2).any()):
            raise ValueError("each hyperedge requires history and a response center")

        inferred_marks = []
        for edge_id in range(edge_count):
            members = nodes[edges == edge_id]
            center = int(members.max())
            if center < response_idx:
                raise ValueError("each hyperedge must have a response center")
            if torch.unique(members).numel() != members.numel():
                raise ValueError("a hyperedge cannot repeat a member")
            if int((members == center).sum()) != 1:
                raise ValueError("each hyperedge must have one response center")
            history = members[members != center]
            if not history.numel() or bool((history >= center).any()):
                raise ValueError("hyperedge members violate causal ordering")
            inferred_marks.append(
                torch.tensor(
                    [1.0, 0.0]
                    if bool((history < response_idx).any())
                    else [0.0, 1.0],
                    dtype=torch.float32,
                )
            )
        inferred_mark = torch.stack(inferred_marks)
        if raw_mark is None:
            edge_mark = inferred_mark
        else:
            if not torch.equal(edge_mark, inferred_mark):
                raise ValueError("he_mark disagrees with hypergraph incidences")

        return cls(
            x,
            incidence,
            edge_attr,
            edge_mark,
            member_counts,
            response_idx,
            resolved_layout,
        )


@dataclass(frozen=True)
class AttentionCacheView:
    diagonal: torch.Tensor
    row_ptr: torch.Tensor
    columns: torch.Tensor
    values: torch.Tensor
    response_idx: int
    layout: AttentionLayout
    attention_floor: float

    @property
    def total_tokens(self) -> int:
        return int(self.diagonal.size(2))

    @property
    def response_tokens(self) -> int:
        return self.total_tokens - self.response_idx

    @classmethod
    def from_object(
        cls,
        source: Mapping[str, Any] | Any,
    ) -> "AttentionCacheView":
        diagonal = _float_tensor(
            _read(source, "attention_diagonal"),
            "attention_diagonal",
        )
        row_ptr = _long_tensor(
            _read(source, "response_row_ptr"),
            "response_row_ptr",
        ).flatten()
        columns = _long_tensor(
            _read(source, "response_column_indices"),
            "response_column_indices",
        ).flatten()
        values = _float_tensor(
            _read(source, "response_values"),
            "response_values",
        ).flatten()
        response_idx = _scalar_int(_read(source, "response_idx"), "response_idx")
        layout = _optional_layout(source, None)
        if layout is None:
            raise ValueError("attention cache requires layer/head layout metadata")
        floor = float(torch.as_tensor(_read(source, "attention_floor")).item())

        if diagonal.ndim != 3:
            raise ValueError("attention_diagonal must have shape [layers, heads, tokens]")
        if diagonal.shape[:2] != (layout.layers, layout.heads):
            raise ValueError("attention cache layout does not match its diagonal")
        if bool(((diagonal < 0.0) | (diagonal > 1.0)).any()):
            raise ValueError("attention diagonal values must lie in [0, 1]")
        total_tokens = int(diagonal.size(2))
        if not 0 < response_idx < total_tokens:
            raise ValueError("response_idx must split non-empty prompt and response")
        token_ids = _read(source, "token_ids", _MISSING)
        if token_ids is not _MISSING and torch.as_tensor(token_ids).numel() != total_tokens:
            raise ValueError("token_ids length does not match attention cache")
        if not math.isfinite(floor) or not 0.0 <= floor <= 1.0:
            raise ValueError("attention_floor must lie in [0, 1]")
        if values.numel() != columns.numel():
            raise ValueError("attention cache CSR values and columns do not align")
        expected_rows = layout.flattened_heads * (total_tokens - response_idx)
        if row_ptr.numel() != expected_rows + 1:
            raise ValueError("attention cache CSR row pointers have the wrong length")
        if (
            int(row_ptr[0]) != 0
            or bool((row_ptr[1:] < row_ptr[:-1]).any())
            or int(row_ptr[-1]) != values.numel()
        ):
            raise ValueError("attention cache CSR row pointers are invalid")
        if values.numel() and bool(((values < 0.0) | (values > 1.0)).any()):
            raise ValueError("attention cache values must lie in [0, 1]")

        response_tokens = total_tokens - response_idx
        for row in range(expected_rows):
            start = int(row_ptr[row])
            end = int(row_ptr[row + 1])
            row_columns = columns[start:end]
            relative_center = row % response_tokens
            center = response_idx + relative_center
            if row_columns.numel() and (
                int(row_columns.min()) < 0 or bool((row_columns >= center).any())
            ):
                raise ValueError("attention cache columns violate causal ordering")
            if row_columns.numel() > 1 and bool(
                (row_columns[1:] <= row_columns[:-1]).any()
            ):
                raise ValueError("attention cache columns must be unique and sorted")

        return cls(
            diagonal,
            row_ptr,
            columns,
            values,
            response_idx,
            layout,
            floor,
        )


__all__ = ["AttentionCacheView", "AttentionLayout", "HypergraphView"]
