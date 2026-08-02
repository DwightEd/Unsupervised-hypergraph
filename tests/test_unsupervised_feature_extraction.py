from __future__ import annotations

import ast
from copy import deepcopy
import inspect
import math
import textwrap
from types import SimpleNamespace

import pytest
import torch

from build_ragtruth_hypergraphs import OriginalHypergraphCollector
from unsupervised_feature_learning.features import (
    ResponseFeatureExtractor,
    _cache_statistics,
    _edge_centers,
    _graph_core,
    _graph_from_cache as _feature_graph_from_cache,
)
from unsupervised_feature_learning.schemas import get_feature_schema
from unsupervised_feature_learning.views import (
    AttentionCacheView,
    AttentionLayout,
    HypergraphView,
)


def _cache_fixture(*, layers: int = 2, heads: int = 2) -> dict[str, object]:
    prompt_tokens = 2
    total_tokens = 5
    response_tokens = total_tokens - prompt_tokens
    diagonal = torch.linspace(
        0.04,
        0.28,
        steps=layers * heads * total_tokens,
        dtype=torch.float32,
    ).reshape(layers, heads, total_tokens)

    row_ptr = [0]
    columns: list[int] = []
    values: list[float] = []
    for flat_head in range(layers * heads):
        for relative_center in range(response_tokens):
            center = prompt_tokens + relative_center
            row_columns = [0]
            row_values = [0.20 + 0.01 * flat_head]
            if relative_center:
                row_columns.append(center - 1)
                row_values.append(0.15 + 0.01 * relative_center)
            if flat_head == 0 and relative_center == 0:
                # The construction contract is strict value > tau.
                row_columns.append(1)
                row_values.append(0.10)
            columns.extend(row_columns)
            values.extend(row_values)
            row_ptr.append(len(columns))

    return {
        "token_ids": torch.arange(total_tokens, dtype=torch.long),
        "y_token": torch.tensor([0.0, 0.0, 0.0, 1.0, 0.0]),
        "response_label": 1,
        "source_id": "must-not-be-a-feature",
        "split": "train",
        "response_idx": prompt_tokens,
        "attention_diagonal": diagonal,
        "response_row_ptr": torch.tensor(row_ptr, dtype=torch.int64),
        "response_column_indices": torch.tensor(columns, dtype=torch.int32),
        "response_values": torch.tensor(values, dtype=torch.float32),
        "attention_floor": 0.05,
        "num_attention_layers": layers,
        "num_attention_heads": heads,
        "construction_policy": "original_layer_head_response_hyperedges",
    }


def _large_cache_fixture() -> dict[str, object]:
    """Build a formal row-major cache with thousands of rows/incidences."""

    layers = 4
    heads = 8
    prompt_tokens = 128
    response_tokens = 64
    total_tokens = prompt_tokens + response_tokens
    row_count = layers * heads * response_tokens
    cached_per_row = 9
    diagonal = torch.linspace(
        0.01,
        0.10,
        steps=layers * heads * total_tokens,
        dtype=torch.float32,
    ).reshape(layers, heads, total_tokens)
    columns = torch.arange(cached_per_row, dtype=torch.int32).repeat(row_count)
    values = torch.full(
        (row_count, cached_per_row),
        0.10000001,
        dtype=torch.float32,
    )
    # The final cached value is exactly tau and must not enter the graph/statistics.
    values[:, -1] = 0.10
    return {
        "token_ids": torch.arange(total_tokens, dtype=torch.long),
        "response_idx": prompt_tokens,
        "attention_diagonal": diagonal,
        "response_row_ptr": torch.arange(
            0,
            (row_count + 1) * cached_per_row,
            cached_per_row,
            dtype=torch.int64,
        ),
        "response_column_indices": columns,
        "response_values": values.flatten(),
        "attention_floor": 0.05,
        "num_attention_layers": layers,
        "num_attention_heads": heads,
    }


def _reference_stats(values: torch.Tensor) -> torch.Tensor:
    values = values.to(torch.float64).flatten()
    quantiles = torch.quantile(
        values,
        torch.tensor([0.10, 0.50, 0.90], dtype=torch.float64),
    )
    return torch.cat(
        [
            values.mean().reshape(1),
            values.std(unbiased=False).reshape(1),
            quantiles,
        ]
    )


def _reference_cache_statistics(
    view: AttentionCacheView,
    *,
    tau: float,
) -> torch.Tensor:
    groups: list[list[torch.Tensor]] = [[], [], [], [], [], []]
    for flat_head in range(view.layout.flattened_heads):
        layer = flat_head // view.layout.heads
        head = flat_head % view.layout.heads
        for relative_center in range(view.response_tokens):
            row = flat_head * view.response_tokens + relative_center
            start = int(view.row_ptr[row])
            end = int(view.row_ptr[row + 1])
            keep = view.values[start:end] > tau
            selected_values = view.values[start:end][keep].to(torch.float64)
            selected_columns = view.columns[start:end][keep]
            center = view.response_idx + relative_center
            historical_mass = selected_values.sum()
            prompt_mass = selected_values[selected_columns < view.response_idx].sum()
            response_mass = selected_values[
                (selected_columns >= view.response_idx) & (selected_columns < center)
            ].sum()
            groups[0].append(
                torch.tensor(selected_values.numel() / center, dtype=torch.float64)
            )
            groups[1].append(historical_mass)
            groups[2].append(prompt_mass)
            groups[3].append(response_mass)
            groups[4].append(
                prompt_mass / historical_mass
                if float(historical_mass) > 0.0
                else torch.tensor(0.0, dtype=torch.float64)
            )
            diagonal = view.diagonal[layer, head, center].to(torch.float64)
            groups[5].append((1.0 - diagonal - historical_mass).clamp(0.0, 1.0))
    return torch.cat([_reference_stats(torch.stack(group)) for group in groups])


def _graph_from_cache(cache: dict[str, object], *, tau: float = 0.10):
    diagonal = torch.as_tensor(cache["attention_diagonal"], dtype=torch.float32)
    layers, heads, total_tokens = diagonal.shape
    response_idx = int(cache["response_idx"])
    response_tokens = total_tokens - response_idx
    row_ptr = torch.as_tensor(cache["response_row_ptr"], dtype=torch.long)
    columns = torch.as_tensor(cache["response_column_indices"], dtype=torch.long)
    values = torch.as_tensor(cache["response_values"], dtype=torch.float32)

    incidence_nodes = []
    incidence_edges = []
    edge_attributes = []
    edge_marks = []
    counts = []
    edge_id = 0
    for flat_head in range(layers * heads):
        layer = flat_head // heads
        head = flat_head % heads
        for relative_center in range(response_tokens):
            row = flat_head * response_tokens + relative_center
            start = int(row_ptr[row])
            end = int(row_ptr[row + 1])
            row_columns = columns[start:end]
            row_values = values[start:end]
            keep = row_values > tau
            selected = row_columns[keep]
            selected_values = row_values[keep]
            if not selected.numel():
                continue
            center = response_idx + relative_center
            members = torch.cat([selected, selected.new_tensor([center])])
            incidence_nodes.append(members)
            incidence_edges.append(
                torch.full((members.numel(),), edge_id, dtype=torch.long)
            )
            center_value = diagonal[layer, head, center].reshape(1)
            member_values = torch.cat([selected_values, center_value])
            edge_attributes.append(
                torch.tensor(
                    [
                        float(member_values.mean()),
                        float(member_values.max()),
                        flat_head / max(layers * heads - 1, 1),
                    ],
                    dtype=torch.float32,
                )
            )
            edge_marks.append(
                torch.tensor(
                    [1.0, 0.0] if bool((selected < response_idx).any()) else [0.0, 1.0]
                )
            )
            counts.append(float(members.numel()))
            edge_id += 1

    if incidence_nodes:
        incidence = torch.stack(
            [torch.cat(incidence_nodes), torch.cat(incidence_edges)]
        )
        edge_attr = torch.stack(edge_attributes)
        edge_mark = torch.stack(edge_marks)
    else:
        incidence = torch.zeros((2, 0), dtype=torch.long)
        edge_attr = torch.zeros((0, 3), dtype=torch.float32)
        edge_mark = torch.zeros((0, 2), dtype=torch.float32)
    return {
        "token_ids": cache["token_ids"],
        "x": diagonal.permute(2, 0, 1).reshape(total_tokens, layers * heads),
        "he_incidence_index": incidence,
        "he_attr": edge_attr,
        "he_mark": edge_mark,
        "he_member_counts": torch.tensor(counts, dtype=torch.float32),
        "response_idx": response_idx,
        "num_attention_layers": layers,
        "num_attention_heads": heads,
        "num_flattened_attention_heads": layers * heads,
        "y_token": cache["y_token"],
        "response_label": cache["response_label"],
        "source_id": cache["source_id"],
        "split": cache["split"],
    }


class _PoisonGraph:
    def __init__(self, graph: dict[str, object]):
        for key, value in graph.items():
            if key not in {"y_token", "response_label", "source_id", "split"}:
                setattr(self, key, value)

    @property
    def y_token(self):
        raise AssertionError("the feature path read y_token")

    @property
    def response_label(self):
        raise AssertionError("the feature path read response_label")

    @property
    def source_id(self):
        raise AssertionError("the feature path read source_id")

    @property
    def split(self):
        raise AssertionError("the feature path read split")


def test_graph_view_accepts_explicit_aliases_but_not_directed_edge_index():
    graph = _graph_from_cache(_cache_fixture())
    canonical = HypergraphView.from_object(graph)

    aliases = deepcopy(graph)
    aliases["he_index"] = aliases.pop("he_incidence_index")
    aliases["he_count"] = aliases.pop("he_member_counts")
    aliased = HypergraphView.from_object(aliases)

    assert torch.equal(canonical.incidence, aliased.incidence)
    assert torch.equal(canonical.member_counts, aliased.member_counts)

    directed = deepcopy(graph)
    directed["edge_index"] = directed.pop("he_incidence_index")
    with pytest.raises(KeyError, match="he_incidence_index"):
        HypergraphView.from_object(directed)


def test_graph_view_validates_layout_counts_and_causality():
    graph = _graph_from_cache(_cache_fixture())
    view = HypergraphView.from_object(graph)
    assert view.layout == AttentionLayout(layers=2, heads=2)

    bad_layout = deepcopy(graph)
    bad_layout["num_attention_heads"] = 3
    with pytest.raises(ValueError, match="layout"):
        HypergraphView.from_object(bad_layout)

    bad_counts = deepcopy(graph)
    bad_counts["he_member_counts"][0] += 1
    with pytest.raises(ValueError, match="member counts"):
        HypergraphView.from_object(bad_counts)

    bad_center = deepcopy(graph)
    first_edge = bad_center["he_incidence_index"][1] == 0
    bad_center["he_incidence_index"][0, first_edge] = 0
    with pytest.raises(ValueError, match="response center"):
        HypergraphView.from_object(bad_center)


def test_cache_view_validates_csr_and_threshold_contract():
    cache = _cache_fixture()
    view = AttentionCacheView.from_object(cache)
    assert view.layout == AttentionLayout(layers=2, heads=2)
    assert view.response_tokens == 3

    bad_ptr = deepcopy(cache)
    bad_ptr["response_row_ptr"][2] = -1
    with pytest.raises(ValueError, match="row pointers"):
        AttentionCacheView.from_object(bad_ptr)

    bad_column = deepcopy(cache)
    bad_column["response_column_indices"][0] = 4
    with pytest.raises(ValueError, match="causal"):
        AttentionCacheView.from_object(bad_column)

    with pytest.raises(ValueError, match="below.*floor"):
        ResponseFeatureExtractor("cache_enriched_v1", tau=0.01).transform_one(
            cache, kind="cache"
        )


def test_cache_view_rejects_impossible_retained_attention_rows():
    below_floor = _cache_fixture(layers=1, heads=1)
    below_floor["response_values"] = torch.as_tensor(
        below_floor["response_values"]
    ).clone()
    below_floor["response_values"][0] = 0.01
    with pytest.raises(ValueError, match="attention floor"):
        AttentionCacheView.from_object(below_floor)

    excessive_mass = _cache_fixture(layers=1, heads=1)
    excessive_mass["response_values"] = torch.as_tensor(
        excessive_mass["response_values"]
    ).clone()
    excessive_mass["attention_diagonal"] = torch.as_tensor(
        excessive_mass["attention_diagonal"]
    ).clone()
    excessive_mass["response_values"][0] = 0.90
    excessive_mass["attention_diagonal"][0, 0, 2] = 0.30
    with pytest.raises(ValueError, match="attention mass"):
        AttentionCacheView.from_object(excessive_mass)


def test_cache_view_accepts_floor_equality_created_by_storage_quantization():
    cache = _cache_fixture(layers=1, heads=1)
    cache["cache_dtype"] = "torch.float16"
    cache["attention_diagonal"] = torch.as_tensor(cache["attention_diagonal"]).to(
        torch.float16
    )
    values = torch.as_tensor(cache["response_values"]).to(torch.float16)
    values[0] = torch.tensor(cache["attention_floor"], dtype=torch.float16)
    cache["response_values"] = values

    view = AttentionCacheView.from_object(cache)
    assert view.values[0] == float(
        torch.tensor(cache["attention_floor"], dtype=torch.float16)
    )


def test_cache_view_accepts_legacy_bfloat16_to_float16_mass_rounding():
    cache = _cache_fixture(layers=1, heads=1)
    source_pair = torch.tensor([0.60, 0.40], dtype=torch.float32).to(
        torch.bfloat16
    )
    stored_pair = source_pair.to(torch.float16)
    cache["cache_dtype"] = "torch.float16"
    cache["attention_diagonal"] = torch.as_tensor(
        cache["attention_diagonal"]
    ).to(torch.float16)
    cache["attention_diagonal"][0, 0, 2] = stored_pair[0]
    cache["response_row_ptr"] = torch.tensor([0, 1, 2, 3], dtype=torch.int64)
    cache["response_column_indices"] = torch.tensor(
        [0, 0, 0],
        dtype=torch.int32,
    )
    cache["response_values"] = torch.tensor(
        [float(stored_pair[1]), 0.20, 0.20],
        dtype=torch.float16,
    )

    stored_total = float(stored_pair.sum(dtype=torch.float64))
    previous_tolerance = float(torch.finfo(torch.float16).eps) + 8.0 * float(
        torch.finfo(torch.float32).eps
    )
    assert stored_total > 1.0 + previous_tolerance

    view = AttentionCacheView.from_object(cache)
    assert view.values[0] == float(stored_pair[1])


def test_formal_feature_path_has_no_per_edge_or_per_csr_row_python_loops():
    guarded_functions = (
        HypergraphView.from_object,
        AttentionCacheView.from_object,
        _edge_centers,
        _graph_core,
        _feature_graph_from_cache,
        _cache_statistics,
    )
    offenders = []
    for function in guarded_functions:
        tree = ast.parse(textwrap.dedent(inspect.getsource(function)))
        if any(isinstance(node, (ast.For, ast.While)) for node in ast.walk(tree)):
            offenders.append(function.__qualname__)
    assert offenders == []


def test_vectorized_cache_statistics_match_the_row_reference():
    view = AttentionCacheView.from_object(_cache_fixture())
    actual = _cache_statistics(view, tau=0.10)
    expected = _reference_cache_statistics(view, tau=0.10)
    assert torch.allclose(actual, expected, rtol=0.0, atol=1e-12)


def test_large_formal_cache_keeps_builder_rows_and_strict_tau_semantics():
    cache = _large_cache_fixture()
    cache_view = AttentionCacheView.from_object(cache)
    graph = _feature_graph_from_cache(cache_view, tau=0.10)

    row_count = cache_view.layout.flattened_heads * cache_view.response_tokens
    selected_history_per_row = 8
    members_per_edge = selected_history_per_row + 1
    expected_centers = cache_view.response_idx + (
        torch.arange(row_count) % cache_view.response_tokens
    )
    grouped_nodes = graph.incidence[0].reshape(row_count, members_per_edge)

    assert graph.num_edges == row_count
    assert graph.incidence.size(1) == row_count * members_per_edge
    assert torch.equal(
        graph.incidence[1],
        torch.arange(row_count).repeat_interleave(members_per_edge),
    )
    assert torch.equal(
        grouped_nodes[:, :-1],
        torch.arange(selected_history_per_row).expand(row_count, -1),
    )
    assert torch.equal(grouped_nodes[:, -1], expected_centers)
    assert torch.equal(
        graph.member_counts,
        torch.full((row_count,), float(members_per_edge)),
    )

    vector = ResponseFeatureExtractor("cache_enriched_v1", tau=0.10).transform_one(
        cache, kind="cache"
    )
    names = vector.schema.names
    assert vector.values[
        names.index("hyperedge.member_count.mean")
    ].item() == pytest.approx(members_per_edge)
    assert vector.values[
        names.index("topology.prompt_member_incidence_fraction")
    ].item() == pytest.approx(selected_history_per_row / members_per_edge)
    expected_density_mean = torch.mean(
        selected_history_per_row / expected_centers.to(torch.float64)
    ).item()
    assert vector.values[
        names.index("cache.retained_history_density.mean")
    ].item() == pytest.approx(expected_density_mean)
    assert vector.values[
        names.index("topology.log1p_hyperedges")
    ].item() == pytest.approx(math.log1p(row_count))


def test_graph_features_are_fixed_width_label_blind_and_finite():
    graph = _graph_from_cache(_cache_fixture())
    extractor = ResponseFeatureExtractor("graph_depth6_v1")
    expected_schema = get_feature_schema("graph_depth6_v1")

    dict_vector = extractor.transform_one(graph, kind="graph")
    namespace_vector = extractor.transform_one(SimpleNamespace(**graph), kind="graph")
    poison_vector = extractor.transform_one(_PoisonGraph(graph), kind="graph")

    relabeled = deepcopy(graph)
    relabeled["y_token"] = 1 - relabeled["y_token"]
    relabeled["response_label"] = 0
    relabeled["source_id"] = "different-id"
    relabeled["split"] = "test"
    relabeled_vector = extractor.transform_one(relabeled, kind="graph")

    assert dict_vector.schema == expected_schema
    assert dict_vector.values.shape == (64,)
    assert torch.isfinite(dict_vector.values).all()
    assert torch.equal(dict_vector.values, namespace_vector.values)
    assert torch.equal(dict_vector.values, poison_vector.values)
    assert torch.equal(dict_vector.values, relabeled_vector.values)


def test_core_and_depth_schemas_have_fixed_width_across_layouts():
    graph_2x2 = _graph_from_cache(_cache_fixture(layers=2, heads=2))
    graph_1x4 = _graph_from_cache(_cache_fixture(layers=1, heads=4))

    for schema_id, dimension in (("graph_core_v1", 52), ("graph_depth6_v1", 64)):
        extractor = ResponseFeatureExtractor(schema_id)
        first = extractor.transform_one(graph_2x2, kind="graph")
        second = extractor.transform_one(graph_1x4, kind="graph")
        assert first.values.shape == second.values.shape == (dimension,)


def test_cache_enriched_common_features_match_reconstructed_graph():
    cache = _cache_fixture()
    graph = _graph_from_cache(cache, tau=0.10)
    graph_vector = ResponseFeatureExtractor("graph_depth6_v1").transform_one(
        graph, kind="graph"
    )
    cache_vector = ResponseFeatureExtractor(
        "cache_enriched_v1", tau=0.10
    ).transform_one(cache, kind="cache")

    assert cache_vector.values.shape == (94,)
    assert torch.isfinite(cache_vector.values).all()
    assert torch.allclose(cache_vector.values[:64], graph_vector.values, atol=1e-7)


def test_feature_extractor_matches_the_formal_builder_cache_contract():
    token_ids = torch.arange(5, dtype=torch.long)
    labels = torch.zeros(5, dtype=torch.float32)
    collector = OriginalHypergraphCollector(
        response_idx=2,
        token_ids=token_ids,
        y_token=labels,
        num_layers=2,
        heads_per_layer=2,
        tau=0.10,
        cache_dtype=torch.float16,
        cache_floor=0.05,
    )
    for layer in range(2):
        attention = torch.zeros((1, 2, 5, 5), dtype=torch.float32)
        for head in range(2):
            attention[0, head].diagonal().fill_(0.25)
            attention[0, head, 2, 0] = 0.50
            attention[0, head, 3, 1] = 0.50
            attention[0, head, 3, 2] = 0.25
            attention[0, head, 4, 0] = 0.25
            attention[0, head, 4, 3] = 0.50
        collector.consume_layer(layer, attention)

    graph = collector.finalize()
    graph.update(
        {
            "num_attention_layers": 2,
            "num_attention_heads": 2,
            "num_flattened_attention_heads": 4,
        }
    )
    cache = collector.attention_cache()
    cache.update(
        {
            "token_ids": token_ids,
            "y_token": labels,
            "response_idx": 2,
            "num_attention_layers": 2,
            "num_attention_heads": 2,
        }
    )

    graph_values = (
        ResponseFeatureExtractor("graph_depth6_v1")
        .transform_one(graph, kind="graph")
        .values
    )
    cache_values = (
        ResponseFeatureExtractor("cache_enriched_v1", tau=0.10)
        .transform_one(cache, kind="cache")
        .values
    )
    assert torch.equal(cache_values[:64], graph_values)


def test_empty_hypergraph_produces_finite_features():
    graph = _graph_from_cache(_cache_fixture())
    graph["he_incidence_index"] = torch.zeros((2, 0), dtype=torch.long)
    graph["he_attr"] = torch.zeros((0, 3), dtype=torch.float32)
    graph["he_mark"] = torch.zeros((0, 2), dtype=torch.float32)
    graph["he_member_counts"] = torch.zeros(0, dtype=torch.float32)

    vector = ResponseFeatureExtractor("graph_depth6_v1").transform_one(
        graph, kind="graph"
    )
    has_edges_index = vector.schema.names.index("boundary.has_edges")
    assert vector.values[has_edges_index].item() == 0.0
    assert torch.isfinite(vector.values).all()


@pytest.mark.parametrize("field", ["x", "he_attr", "he_member_counts"])
def test_graph_view_fails_closed_on_non_finite_values(field):
    graph = _graph_from_cache(_cache_fixture())
    graph[field] = torch.as_tensor(graph[field]).contiguous()
    graph[field].flatten()[0] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        HypergraphView.from_object(graph)
