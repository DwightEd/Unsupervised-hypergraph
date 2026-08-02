import hashlib
import json
import subprocess
import sys
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import build_ragtruth_hypergraphs as ragtruth_builder
from build_ragtruth_hypergraphs import (
    ArtifactValidationError,
    OriginalHypergraphCollector,
    extract_original_hypergraph,
    hypergraph_from_attention_cache,
    labels_from_offsets,
    load_ragtruth_samples,
    tokenize_ragtruth_sample,
    validate_attention_cache,
    validate_graph_artifact,
)


def _write_jsonl(path, records):
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")


def _sha256_bytes(payload):
    return hashlib.sha256(payload).hexdigest()


def _original_reference_graph(
    attention,
    *,
    response_idx,
    token_ids,
    y_token,
    tau,
):
    """Small literal reference for supervised-origin/processed_hypergraph.py."""

    attention = attention.float()
    num_layers, heads_per_layer, sequence_length, _ = attention.shape
    total_heads = num_layers * heads_per_layer
    attention_flat = attention.reshape(
        total_heads,
        sequence_length,
        sequence_length,
    )
    diagonal = torch.arange(sequence_length)
    node_features = attention_flat[
        :,
        diagonal,
        diagonal,
    ].transpose(0, 1)

    valid_mask = torch.tril(
        torch.ones(
            sequence_length,
            sequence_length,
            dtype=torch.bool,
        ),
        diagonal=-1,
    )
    valid_mask[:response_idx, :response_idx] = False
    prompt_mask = torch.arange(sequence_length) < response_idx

    incidence_nodes = []
    incidence_edges = []
    edge_attributes = []
    edge_marks = []
    member_counts = []

    for global_head in range(total_heads):
        head_attention = attention_flat[global_head]
        masked_attention = head_attention * valid_mask
        for center in range(response_idx, sequence_length):
            members = torch.nonzero(
                masked_attention[center] > tau,
                as_tuple=False,
            ).flatten()
            members = torch.unique(
                torch.cat([members, members.new_tensor([center])]),
                sorted=True,
            )
            if members.numel() < 2:
                continue

            edge_id = len(edge_attributes)
            incidence_nodes.append(members)
            incidence_edges.append(
                torch.full(
                    (members.numel(),),
                    edge_id,
                    dtype=torch.long,
                )
            )
            values = head_attention[center, members]
            edge_attributes.append(
                torch.tensor(
                    [
                        max(0.0, min(float(values.mean()), 1.0)),
                        max(0.0, min(float(values.max()), 1.0)),
                        float(global_head) / max(1.0, total_heads - 1),
                    ],
                    dtype=torch.float32,
                )
            )
            crosses_prompt = bool(prompt_mask[members].any())
            edge_marks.append(
                torch.tensor(
                    [1.0, 0.0] if crosses_prompt else [0.0, 1.0],
                    dtype=torch.float32,
                )
            )
            member_counts.append(members.numel())

    if incidence_nodes:
        incidence = torch.stack(
            [
                torch.cat(incidence_nodes),
                torch.cat(incidence_edges),
            ]
        )
        edge_attr = torch.stack(edge_attributes)
        edge_mark = torch.stack(edge_marks)
    else:
        incidence = torch.zeros((2, 0), dtype=torch.long)
        edge_attr = torch.zeros((0, 3), dtype=torch.float32)
        edge_mark = torch.zeros((0, 2), dtype=torch.float32)

    return {
        "response_idx": response_idx,
        "token_ids": token_ids.to(torch.long),
        "x": node_features,
        "he_incidence_index": incidence,
        "he_attr": edge_attr,
        "he_mark": edge_mark,
        "he_member_counts": torch.tensor(
            member_counts,
            dtype=torch.float32,
        ),
        "y_token": y_token.to(torch.float32),
        "num_attention_layers": num_layers,
        "num_attention_heads": heads_per_layer,
        "num_flattened_attention_heads": total_heads,
    }


def _small_all_layer_attention():
    num_layers = 2
    heads_per_layer = 2
    sequence_length = 5
    tau = 0.2
    attention = torch.zeros(
        num_layers,
        heads_per_layer,
        sequence_length,
        sequence_length,
        dtype=torch.float32,
    )
    diagonal = torch.arange(sequence_length)
    for layer_index in range(num_layers):
        for local_head in range(heads_per_layer):
            global_head = layer_index * heads_per_layer + local_head
            attention[layer_index, local_head, diagonal, diagonal] = (
                0.01 * (global_head + 1) + torch.arange(sequence_length) * 0.001
            )
            attention[layer_index, local_head, 2, 0] = 0.31 + 0.01 * global_head
            attention[layer_index, local_head, 2, 1] = tau
            attention[layer_index, local_head, 3, 1] = 0.41
            attention[layer_index, local_head, 3, 2] = 0.25
            attention[layer_index, local_head, 4, 2] = 0.35
    return attention, tau


def _original_reference_attention_cache(
    attention,
    *,
    response_idx,
    floor,
    dtype,
):
    attention = attention.float()
    row_ptr = [0]
    column_indices = []
    values = []
    nnz = 0
    for layer_attention in attention:
        for head_attention in layer_attention:
            for center in range(response_idx, attention.size(2)):
                selected = torch.nonzero(
                    head_attention[center, :center] > floor,
                    as_tuple=False,
                ).flatten()
                if selected.numel():
                    column_indices.append(selected.to(torch.int32))
                    values.append(head_attention[center, selected].to(dtype))
                    nnz += int(selected.numel())
                row_ptr.append(nnz)
    return {
        "attention_diagonal": attention.diagonal(
            dim1=-2,
            dim2=-1,
        ).to(dtype),
        "response_row_ptr": torch.tensor(row_ptr, dtype=torch.int64),
        "response_column_indices": (
            torch.cat(column_indices)
            if column_indices
            else torch.zeros(0, dtype=torch.int32)
        ),
        "response_values": (
            torch.cat(values) if values else torch.zeros(0, dtype=dtype)
        ),
        "attention_floor": float(floor),
    }


def _dense_attention_replay_from_cache(
    cache,
    *,
    num_layers,
    heads_per_layer,
    sequence_length,
    response_idx,
):
    attention = torch.zeros(
        num_layers,
        heads_per_layer,
        sequence_length,
        sequence_length,
        dtype=torch.float32,
    )
    diagonal = cache["attention_diagonal"].to(torch.float32)
    token_indices = torch.arange(sequence_length)
    attention[:, :, token_indices, token_indices] = diagonal
    row_ptr = cache["response_row_ptr"]
    columns = cache["response_column_indices"].to(torch.long)
    values = cache["response_values"].to(torch.float32)
    response_length = sequence_length - response_idx
    rows_per_layer = heads_per_layer * response_length
    for row_index in range(num_layers * rows_per_layer):
        start = int(row_ptr[row_index])
        end = int(row_ptr[row_index + 1])
        layer_index = row_index // rows_per_layer
        layer_row = row_index % rows_per_layer
        head_index = layer_row // response_length
        center = response_idx + layer_row % response_length
        attention[
            layer_index,
            head_index,
            center,
            columns[start:end],
        ] = values[start:end]
    return attention


def _valid_attention_cache(*, dtype=torch.float16, floor=0.01):
    input_ids = torch.tensor([10, 11, 12, 13])
    token_labels = torch.zeros(4)
    sample = {
        "id": "r1",
        "source_id": "s1",
        "model": "llama-2-7b-chat",
        "split": "train",
        "task_type": "QA",
        "quality": "good",
    }
    cache = {
        "attention_cache_schema": ragtruth_builder.ATTENTION_CACHE_SCHEMA,
        "attention_cache_fingerprint": "cache-fingerprint",
        "cache_dtype": str(dtype),
        "source_id": "s1",
        "response_id": "r1",
        "split": "train",
        "task_type": "QA",
        "generator_model": "llama-2-7b-chat",
        "quality": "good",
        "input_policy": ragtruth_builder.INPUT_POLICY,
        "was_truncated": False,
        "token_ids": input_ids,
        "y_token": token_labels,
        "response_idx": 2,
        "num_attention_layers": 1,
        "num_attention_heads": 1,
        "attention_diagonal": torch.tensor(
            [[[1.0, 0.5, 0.5, 0.25]]],
            dtype=dtype,
        ),
        "response_row_ptr": torch.tensor([0, 1, 3]),
        "response_column_indices": torch.tensor([0, 0, 1]),
        "response_values": torch.tensor([0.4, 0.4, 0.3], dtype=dtype),
        "attention_floor": floor,
    }
    return cache, sample, input_ids, token_labels


def _validate_valid_attention_cache(cache, sample, input_ids, token_labels):
    validate_attention_cache(
        cache,
        expected_fingerprint="cache-fingerprint",
        expected_cache_dtype=torch.float16,
        sample=sample,
        input_ids=input_ids,
        response_idx=2,
        token_labels=token_labels,
        expected_layers=1,
        expected_heads=1,
        expected_attention_floor=cache["attention_floor"],
    )


class _FakeSelfAttention(torch.nn.Module):
    def __init__(self, attention):
        super().__init__()
        self.attention = attention

    def forward(self, hidden_states, output_attentions=False, **kwargs):
        del kwargs
        weights = self.attention.unsqueeze(0) if output_attentions else None
        return hidden_states, weights, None


class _FakeDecoderLayer(torch.nn.Module):
    def __init__(self, attention):
        super().__init__()
        self.self_attn = _FakeSelfAttention(attention)

    def forward(self, hidden_states, output_attentions=False, **kwargs):
        hidden_states, weights, _ = self.self_attn(
            hidden_states,
            output_attentions=output_attentions,
            **kwargs,
        )
        return (hidden_states, weights) if output_attentions else (hidden_states,)


class _FakeBackbone(torch.nn.Module):
    def __init__(self, attention):
        super().__init__()
        self.layers = torch.nn.ModuleList(
            [_FakeDecoderLayer(layer_attention) for layer_attention in attention]
        )

    def forward(
        self,
        input_ids,
        attention_mask,
        output_attentions,
        use_cache,
        return_dict,
    ):
        del attention_mask, use_cache, return_dict
        hidden_states = input_ids.float().unsqueeze(-1)
        returned_attentions = []
        for layer in self.layers:
            layer_output = layer(
                hidden_states,
                output_attentions=output_attentions,
            )
            hidden_states = layer_output[0]
            if output_attentions:
                returned_attentions.append(layer_output[1])
        return SimpleNamespace(
            last_hidden_state=hidden_states,
            attentions=tuple(returned_attentions),
        )


class _FakeObserver(torch.nn.Module):
    def __init__(self, attention):
        super().__init__()
        self.config = SimpleNamespace(
            num_hidden_layers=attention.size(0),
            num_attention_heads=attention.size(1),
            max_position_embeddings=64,
            _attn_implementation="eager",
        )
        self.model = _FakeBackbone(attention)


class _CountingTokenizer:
    is_fast = True

    def __init__(self):
        self.calls = 0

    def apply_chat_template(self, messages, **kwargs):
        del messages, kwargs
        return "<p/>"

    def __call__(self, text, **kwargs):
        del text, kwargs
        self.calls += 1
        return {
            "input_ids": [10, 11, 12, 13, 14],
            "offset_mapping": [
                (0, 2),
                (2, 4),
                (4, 6),
                (6, 8),
                (8, 10),
            ],
        }


def _valid_graph_artifact():
    return {
        "response_idx": 2,
        "response_id": "r1",
        "source_id": "s1",
        "split": "test",
        "task_type": "QA",
        "generator_model": "llama-2-7b-chat",
        "quality": "good",
        "response_label": 1.0,
        "token_ids": torch.tensor([10, 11, 12, 13]),
        "x": torch.ones(4, 4),
        "he_incidence_index": torch.tensor([[0, 2], [0, 0]]),
        "he_attr": torch.tensor([[0.5, 0.7, 0.0]]),
        "he_mark": torch.tensor([[1.0, 0.0]]),
        "he_member_counts": torch.tensor([2.0]),
        "y_token": torch.tensor([0.0, 0.0, 1.0, 0.0]),
        "extraction_fingerprint": "expected-fingerprint",
        "attention_cache_fingerprint": None,
        "attention_cache_sha256": None,
        "builder_schema": ragtruth_builder.BUILDER_SCHEMA,
        "input_policy": ragtruth_builder.INPUT_POLICY,
        "construction_policy": ragtruth_builder.CONSTRUCTION_POLICY,
        "quality_policy": ragtruth_builder.QUALITY_POLICY,
        "label_policy": ragtruth_builder.LABEL_POLICY,
        "was_truncated": False,
        "input_length": 4,
        "original_input_length": 4,
        "prompt_token_count": 2,
        "response_token_count": 2,
        "tau": 0.01,
        "num_attention_layers": 2,
        "num_attention_heads": 2,
        "num_flattened_attention_heads": 4,
    }


def test_attention_cache_completion_inventory_hashes_exact_expected_files(
    tmp_path,
):
    payloads = {
        "attention_r1.pt": b"first-cache",
        "attention_r2.pt": b"second-cache",
    }
    for name, payload in payloads.items():
        (tmp_path / name).write_bytes(payload)

    inventory = ragtruth_builder._validated_attention_cache_inventory(
        tmp_path,
        expected_names=list(reversed(payloads)),
    )

    assert inventory == {
        "cache_files": 2,
        "cache_file_names": ["attention_r1.pt", "attention_r2.pt"],
        "cache_files_sha256": {
            name: _sha256_bytes(payload) for name, payload in payloads.items()
        },
    }


@pytest.mark.parametrize(
    "actual_names",
    [
        ["attention_r1.pt"],
        ["attention_r1.pt", "attention_unexpected.pt"],
    ],
)
def test_attention_cache_completion_inventory_rejects_inconsistent_files(
    tmp_path,
    actual_names,
):
    for name in actual_names:
        (tmp_path / name).write_bytes(name.encode())

    with pytest.raises(ArtifactValidationError, match="artifact set mismatch"):
        ragtruth_builder._validated_attention_cache_inventory(
            tmp_path,
            expected_names=["attention_r1.pt", "attention_r2.pt"],
        )


def test_ragtruth_loader_joins_sources_and_filters_quality_model_split_and_task(
    tmp_path,
):
    _write_jsonl(
        tmp_path / "source_info.jsonl",
        [
            {"source_id": "s1", "task_type": "QA", "prompt": "question"},
            {"source_id": "s2", "task_type": "Summary", "prompt": "article"},
        ],
    )
    _write_jsonl(
        tmp_path / "response.jsonl",
        [
            {
                "id": "r1",
                "source_id": "s1",
                "model": "Llama-2-7B-chat",
                "split": "train",
                "quality": "good",
                "response": "answer",
                "labels": [],
            },
            {
                "id": "bad-quality",
                "source_id": "s1",
                "model": "llama-2-7b-chat",
                "split": "train",
                "quality": "bad",
                "response": "bad answer",
                "labels": [],
            },
            {
                "id": "missing-quality",
                "source_id": "s1",
                "model": "llama-2-7b-chat",
                "split": "train",
                "response": "unrated answer",
                "labels": [],
            },
            {
                "id": "wrong-model",
                "source_id": "s1",
                "model": "gpt-4-0613",
                "split": "train",
                "quality": "good",
                "response": "other model",
                "labels": [],
            },
            {
                "id": "wrong-split",
                "source_id": "s1",
                "model": "llama-2-7b-chat",
                "split": "test",
                "quality": "good",
                "response": "test answer",
                "labels": [],
            },
            {
                "id": "wrong-task",
                "source_id": "s2",
                "model": "llama-2-7b-chat",
                "split": "train",
                "quality": "good",
                "response": "summary",
                "labels": [],
            },
        ],
    )

    samples = load_ragtruth_samples(
        tmp_path,
        split="train",
        generator_model="llama-2-7b-chat",
        task_type="QA",
    )

    assert [sample["id"] for sample in samples] == ["r1"]
    assert samples[0]["quality"] == "good"
    assert samples[0]["prompt"] == "question"
    assert samples[0]["task_type"] == "QA"


def test_implicit_true_spans_are_included_in_token_labels():
    offsets = [(0, 2), (2, 4), (4, 6), (6, 6)]
    annotations = [
        {"start": 0, "end": 2, "implicit_true": False},
        {"start": 4, "end": 6, "implicit_true": True},
    ]

    labels = labels_from_offsets(offsets, annotations)

    assert labels.tolist() == [1.0, 0.0, 1.0, 0.0]


def test_tokenization_renders_and_tokenizes_the_complete_input_without_truncation():
    class FakeTokenizer:
        def apply_chat_template(self, messages, **kwargs):
            assert messages == [
                {
                    "role": "system",
                    "content": ragtruth_builder.ORIGINAL_SYSTEM_PROMPT,
                },
                {"role": "user", "content": "unchanged prompt"},
            ]
            assert kwargs == {
                "tokenize": False,
                "add_generation_prompt": True,
            }
            return "<p/>"

        def __call__(self, text, **kwargs):
            assert text == "<p/>abcdef"
            assert kwargs["add_special_tokens"] is False
            assert kwargs["return_offsets_mapping"] is True
            assert "truncation" not in kwargs
            assert "max_length" not in kwargs
            return {
                "input_ids": [1, 2, 7, 8, 9],
                "offset_mapping": [
                    (0, 2),
                    (2, 4),
                    (4, 6),
                    (6, 8),
                    (8, 10),
                ],
            }

    input_ids, response_idx, labels = tokenize_ragtruth_sample(
        FakeTokenizer(),
        {
            "prompt": "unchanged prompt",
            "response": "abcdef",
            "labels": [{"start": 2, "end": 4}],
        },
    )

    assert input_ids.tolist() == [1, 2, 7, 8, 9]
    assert response_idx == 2
    assert labels.tolist() == [0.0, 0.0, 0.0, 1.0, 0.0]


def test_full_input_beyond_model_context_is_rejected_instead_of_truncated():
    class FakeConfig:
        max_position_embeddings = 8

    class FakeModel:
        config = FakeConfig()

    with pytest.raises(RuntimeError, match="9.*8.*not truncate"):
        ragtruth_builder.validate_context_length(FakeModel(), 9)


def test_streaming_all_layer_collector_exactly_matches_original_construction():
    attention, tau = _small_all_layer_attention()
    token_ids = torch.tensor([10, 11, 12, 13, 14])
    y_token = torch.tensor([0.0, 0.0, 1.0, 0.0, 1.0])
    expected = _original_reference_graph(
        attention,
        response_idx=2,
        token_ids=token_ids,
        y_token=y_token,
        tau=tau,
    )
    collector = OriginalHypergraphCollector(
        response_idx=2,
        token_ids=token_ids,
        y_token=y_token,
        num_layers=attention.size(0),
        heads_per_layer=attention.size(1),
        tau=tau,
    )

    for layer_index in range(attention.size(0)):
        collector.consume_layer(
            layer_index,
            attention[layer_index].unsqueeze(0),
        )
    actual = collector.finalize()

    tensor_keys = (
        "token_ids",
        "x",
        "he_incidence_index",
        "he_attr",
        "he_mark",
        "he_member_counts",
        "y_token",
    )
    for key in tensor_keys:
        assert torch.equal(actual[key], expected[key]), key
    assert actual["x"].shape == (
        attention.size(2),
        attention.size(0) * attention.size(1),
    )
    assert actual["response_idx"] == expected["response_idx"]
    assert actual["num_attention_layers"] == expected["num_attention_layers"]
    assert actual["num_attention_heads"] == expected["num_attention_heads"]
    assert (
        actual["num_flattened_attention_heads"]
        == expected["num_flattened_attention_heads"]
    )


def test_sparse_attention_cache_rebuilds_without_dense_attention_rows():
    attention, tau = _small_all_layer_attention()
    token_ids = torch.tensor([10, 11, 12, 13, 14])
    y_token = torch.tensor([0.0, 0.0, 1.0, 0.0, 1.0])
    collector = OriginalHypergraphCollector(
        response_idx=2,
        token_ids=token_ids,
        y_token=y_token,
        num_layers=attention.size(0),
        heads_per_layer=attention.size(1),
        tau=tau,
        cache_dtype=torch.float32,
        cache_floor=tau,
    )
    for layer_index in range(attention.size(0)):
        collector.consume_layer(
            layer_index,
            attention[layer_index].unsqueeze(0),
        )
    cache = {
        **collector.attention_cache(),
        "response_idx": 2,
        "token_ids": token_ids,
        "y_token": y_token,
        "num_attention_layers": attention.size(0),
        "num_attention_heads": attention.size(1),
    }

    rebuilt = hypergraph_from_attention_cache(cache, tau=tau)
    direct = collector.finalize()

    assert "response_attention" not in cache
    assert cache["response_row_ptr"].ndim == 1
    for key in (
        "x",
        "he_incidence_index",
        "he_attr",
        "he_mark",
        "he_member_counts",
    ):
        assert torch.equal(rebuilt[key], direct[key]), key


def test_sparse_attention_cache_rejects_tau_below_saved_floor():
    cache = {
        "attention_floor": 0.01,
    }

    with pytest.raises(ArtifactValidationError, match="below cached"):
        hypergraph_from_attention_cache(cache, tau=0.005)


def test_attention_cache_accepts_value_equal_to_quantized_floor():
    cache, sample, input_ids, token_labels = _valid_attention_cache()
    cache["response_values"][0] = torch.tensor(
        cache["attention_floor"],
        dtype=cache["response_values"].dtype,
    )

    _validate_valid_attention_cache(
        cache,
        sample,
        input_ids,
        token_labels,
    )


def test_attention_cache_rejects_value_below_quantized_floor():
    cache, sample, input_ids, token_labels = _valid_attention_cache()
    quantized_floor = torch.tensor(
        cache["attention_floor"],
        dtype=cache["response_values"].dtype,
    )
    cache["response_values"][0] = torch.nextafter(
        quantized_floor,
        torch.tensor(float("-inf"), dtype=quantized_floor.dtype),
    )

    with pytest.raises(ArtifactValidationError, match="quantized.*floor"):
        _validate_valid_attention_cache(
            cache,
            sample,
            input_ids,
            token_labels,
        )


def test_attention_cache_accepts_small_dtype_rounding_excess_in_row_mass():
    cache, sample, input_ids, token_labels = _valid_attention_cache()
    cache["response_values"][0] = torch.tensor(0.3, dtype=torch.float16)
    cache["attention_diagonal"][0, 0, 2] = torch.tensor(
        0.7,
        dtype=torch.float16,
    )
    assert (
        float(cache["response_values"][0]) + float(cache["attention_diagonal"][0, 0, 2])
        > 1.0
    )

    _validate_valid_attention_cache(
        cache,
        sample,
        input_ids,
        token_labels,
    )


def test_attention_cache_accepts_legacy_bfloat16_to_float16_mass_rounding():
    cache, sample, input_ids, token_labels = _valid_attention_cache()
    source_pair = torch.tensor([0.60, 0.40], dtype=torch.float32).to(
        torch.bfloat16
    )
    stored_pair = source_pair.to(torch.float16)
    cache["attention_diagonal"][0, 0, 2] = stored_pair[0]
    cache["response_values"][0] = stored_pair[1]

    stored_total = float(stored_pair.sum(dtype=torch.float64))
    previous_tolerance = float(torch.finfo(torch.float16).eps) + 8.0 * float(
        torch.finfo(torch.float32).eps
    )
    assert stored_total > 1.0 + previous_tolerance

    _validate_valid_attention_cache(
        cache,
        sample,
        input_ids,
        token_labels,
    )


def test_attention_cache_rejects_retained_mass_plus_diagonal_above_one():
    cache, sample, input_ids, token_labels = _valid_attention_cache()
    cache["attention_diagonal"][0, 0, 2] = torch.tensor(
        0.6044921875,
        dtype=torch.float16,
    )
    cache["response_values"][0] = torch.tensor(
        0.400390625,
        dtype=torch.float16,
    )
    stored_total = float(cache["attention_diagonal"][0, 0, 2]) + float(
        cache["response_values"][0]
    )
    assert 1.0045 < stored_total < 1.01

    with pytest.raises(ArtifactValidationError, match="row mass"):
        _validate_valid_attention_cache(
            cache,
            sample,
            input_ids,
            token_labels,
        )


@pytest.mark.parametrize(
    ("field", "replacement"),
    [
        ("generator_model", "another-observer"),
        ("task_type", "Summary"),
        ("quality", "another-quality"),
    ],
)
def test_attention_cache_rejects_sample_metadata_drift(field, replacement):
    cache, sample, input_ids, token_labels = _valid_attention_cache()
    cache[field] = replacement

    with pytest.raises(ArtifactValidationError, match=field):
        _validate_valid_attention_cache(
            cache,
            sample,
            input_ids,
            token_labels,
        )


def test_graph_cache_replay_accepts_an_exact_rebuild():
    cache, _, _, _ = _valid_attention_cache()
    graph = hypergraph_from_attention_cache(cache, tau=0.01)

    ragtruth_builder._validate_graph_matches_attention_cache(
        graph,
        cache,
        tau=0.01,
    )


@pytest.mark.parametrize("failure", ["diagonal-range", "causal", "duplicate"])
def test_attention_cache_rejects_impossible_csr_attention_content(failure):
    cache, sample, input_ids, token_labels = _valid_attention_cache()
    if failure == "diagonal-range":
        cache["attention_diagonal"][0, 0, 2] = -0.1
        pattern = "range"
    elif failure == "causal":
        cache["response_column_indices"][0] = 2
        pattern = "causal"
    else:
        cache["response_column_indices"][2] = 0
        pattern = "unique.*sorted"

    with pytest.raises(ArtifactValidationError, match=pattern):
        _validate_valid_attention_cache(
            cache,
            sample,
            input_ids,
            token_labels,
        )


@pytest.mark.parametrize("attention_dtype", [torch.float16, torch.bfloat16])
def test_cold_cache_preserves_float32_threshold_semantics(attention_dtype):
    floor = 0.01
    attention = torch.zeros(
        1,
        1,
        3,
        3,
        dtype=attention_dtype,
    )
    attention[0, 0, 2, 0] = floor
    quantized_value = attention[0, 0, 2, 0]
    assert float(quantized_value) > floor

    collector = OriginalHypergraphCollector(
        response_idx=2,
        token_ids=torch.tensor([1, 2, 3]),
        y_token=torch.zeros(3),
        num_layers=1,
        heads_per_layer=1,
        tau=floor,
        cache_dtype=torch.float16,
        cache_floor=floor,
        build_graph=False,
    )
    collector.consume_layer(0, attention)
    actual = collector.attention_cache()
    expected = _original_reference_attention_cache(
        attention,
        response_idx=2,
        floor=floor,
        dtype=torch.float16,
    )

    assert torch.equal(
        actual["response_row_ptr"],
        expected["response_row_ptr"],
    )
    assert torch.equal(
        actual["response_column_indices"],
        expected["response_column_indices"],
    )
    assert torch.equal(actual["response_values"], expected["response_values"])


def test_cold_attention_cache_constructs_only_the_persisted_final_graph(
    tmp_path,
    monkeypatch,
):
    attention, tau = _small_all_layer_attention()
    tokenizer = _CountingTokenizer()
    sample = {
        "id": "r1",
        "source_id": "s1",
        "model": "llama-2-7b-chat",
        "split": "train",
        "task_type": "QA",
        "quality": "good",
        "prompt": "question",
        "response": "abcdef",
        "labels": [{"start": 2, "end": 4}],
    }
    expected_token_ids, expected_response_idx, expected_y_token = (
        tokenize_ragtruth_sample(tokenizer, sample)
    )
    expected_cache = _original_reference_attention_cache(
        attention,
        response_idx=expected_response_idx,
        floor=tau,
        dtype=torch.float16,
    )
    expected_graph = _original_reference_graph(
        _dense_attention_replay_from_cache(
            expected_cache,
            num_layers=attention.size(0),
            heads_per_layer=attention.size(1),
            sequence_length=attention.size(2),
            response_idx=expected_response_idx,
        ),
        response_idx=expected_response_idx,
        token_ids=expected_token_ids,
        y_token=expected_y_token,
        tau=tau,
    )
    cache_path = tmp_path / "attention_r1.pt"
    finalize_calls = 0
    original_finalize = OriginalHypergraphCollector.finalize

    def counted_finalize(collector):
        nonlocal finalize_calls
        finalize_calls += 1
        return original_finalize(collector)

    monkeypatch.setattr(
        OriginalHypergraphCollector,
        "finalize",
        counted_finalize,
    )

    graph, cache_hit, cache_sha256 = (
        ragtruth_builder.build_sample_hypergraph_with_attention_cache(
            _FakeObserver(attention),
            tokenizer,
            sample,
            device=torch.device("cpu"),
            tau=tau,
            extraction_fingerprint="graph-fingerprint",
            attention_cache_path=cache_path,
            attention_cache_fingerprint="cache-fingerprint",
            attention_cache_dtype=torch.float16,
            attention_cache_floor=tau,
            expected_layers=attention.size(0),
            expected_heads=attention.size(1),
        )
    )
    cache = torch.load(cache_path, map_location="cpu", weights_only=True)

    assert cache_hit is False
    assert cache_sha256 == ragtruth_builder._sha256_file(cache_path)
    assert graph["attention_cache_sha256"] == cache_sha256
    assert finalize_calls == 1
    for key, expected in expected_cache.items():
        if torch.is_tensor(expected):
            assert torch.equal(cache[key], expected), key
        else:
            assert cache[key] == expected, key
    for key in (
        "x",
        "he_incidence_index",
        "he_attr",
        "he_mark",
        "he_member_counts",
    ):
        assert torch.equal(graph[key], expected_graph[key]), key


def test_cold_attention_cache_rejects_replacement_after_atomic_save(
    tmp_path,
    monkeypatch,
):
    attention, tau = _small_all_layer_attention()
    tokenizer = _CountingTokenizer()
    sample = {
        "id": "r1",
        "source_id": "s1",
        "model": "llama-2-7b-chat",
        "split": "train",
        "task_type": "QA",
        "quality": "good",
        "prompt": "question",
        "response": "abcdef",
        "labels": [{"start": 2, "end": 4}],
    }
    original_atomic_save = ragtruth_builder._atomic_torch_save

    def replace_saved_cache(payload, path):
        original_sha256 = original_atomic_save(payload, path)
        replacement = deepcopy(payload)
        replacement["response_values"][0] = torch.tensor(
            0.30,
            dtype=replacement["response_values"].dtype,
        )
        torch.save(replacement, path)
        return original_sha256

    monkeypatch.setattr(
        ragtruth_builder,
        "_atomic_torch_save",
        replace_saved_cache,
    )

    with pytest.raises(ArtifactValidationError, match="changed after atomic save"):
        ragtruth_builder.build_sample_hypergraph_with_attention_cache(
            _FakeObserver(attention),
            tokenizer,
            sample,
            device=torch.device("cpu"),
            tau=tau,
            extraction_fingerprint="graph-fingerprint",
            attention_cache_path=tmp_path / "attention_r1.pt",
            attention_cache_fingerprint="cache-fingerprint",
            attention_cache_dtype=torch.float16,
            attention_cache_floor=tau,
            expected_layers=attention.size(0),
            expected_heads=attention.size(1),
        )


def test_cold_attention_cache_reuses_pretokenized_sample(tmp_path):
    attention, tau = _small_all_layer_attention()
    tokenizer = _CountingTokenizer()
    tokenized = (
        torch.tensor([10, 11, 12, 13, 14]),
        2,
        torch.tensor([0.0, 0.0, 0.0, 1.0, 0.0]),
    )
    sample = {
        "id": "r1",
        "source_id": "s1",
        "model": "llama-2-7b-chat",
        "split": "train",
        "task_type": "QA",
        "quality": "good",
        "prompt": "question",
        "response": "abcdef",
        "labels": [{"start": 2, "end": 4}],
    }

    graph, cache_hit, cache_sha256 = (
        ragtruth_builder.build_sample_hypergraph_with_attention_cache(
            _FakeObserver(attention),
            tokenizer,
            sample,
            device=torch.device("cpu"),
            tau=tau,
            extraction_fingerprint="graph-fingerprint",
            attention_cache_path=tmp_path / "attention_r1.pt",
            attention_cache_fingerprint="cache-fingerprint",
            attention_cache_dtype=torch.float32,
            attention_cache_floor=tau,
            expected_layers=attention.size(0),
            expected_heads=attention.size(1),
            pretokenized=tokenized,
        )
    )

    assert cache_hit is False
    assert graph["attention_cache_sha256"] == cache_sha256
    assert tokenizer.calls == 0
    assert torch.equal(graph["token_ids"], tokenized[0])
    assert graph["response_idx"] == tokenized[1]
    assert torch.equal(graph["y_token"], tokenized[2])


def test_full_forward_hooks_consume_all_attentions_and_are_removed():
    all_attention, tau = _small_all_layer_attention()

    class FakeSelfAttention(torch.nn.Module):
        def __init__(self, attention):
            super().__init__()
            self.attention = attention
            self.output_attention_flags = []

        def forward(self, hidden_states, output_attentions=False, **kwargs):
            del kwargs
            self.output_attention_flags.append(output_attentions)
            weights = self.attention.unsqueeze(0) if output_attentions else None
            return hidden_states, weights, None

    class FakeLayer(torch.nn.Module):
        def __init__(self, attention):
            super().__init__()
            self.self_attn = FakeSelfAttention(attention)

        def forward(self, hidden_states, output_attentions=False, **kwargs):
            hidden_states, weights, _ = self.self_attn(
                hidden_states,
                output_attentions=output_attentions,
                **kwargs,
            )
            output = (hidden_states,)
            if output_attentions:
                output += (weights,)
            return output

    class FakeBackbone(torch.nn.Module):
        def __init__(self, attention):
            super().__init__()
            self.layers = torch.nn.ModuleList(
                [FakeLayer(layer_attention) for layer_attention in attention]
            )
            self.returned_attentions = None

        def forward(
            self,
            input_ids,
            attention_mask,
            output_attentions,
            use_cache,
            return_dict,
        ):
            del attention_mask, use_cache, return_dict
            hidden_states = input_ids.float().unsqueeze(-1)
            returned_attentions = []
            for layer in self.layers:
                layer_output = layer(
                    hidden_states,
                    output_attentions=output_attentions,
                )
                hidden_states = layer_output[0]
                if output_attentions:
                    returned_attentions.append(layer_output[1])
            self.returned_attentions = tuple(returned_attentions)
            return SimpleNamespace(
                last_hidden_state=hidden_states,
                attentions=self.returned_attentions,
            )

    class FakeConfig:
        num_hidden_layers = 2
        num_attention_heads = 2
        _attn_implementation = "eager"

    class FakeModel(torch.nn.Module):
        def __init__(self, attention):
            super().__init__()
            self.config = FakeConfig()
            self.model = FakeBackbone(attention)

    model = FakeModel(all_attention)
    token_ids = torch.tensor([10, 11, 12, 13, 14])
    graph = extract_original_hypergraph(
        model,
        input_ids=token_ids.unsqueeze(0),
        attention_mask=torch.ones(1, token_ids.numel(), dtype=torch.long),
        response_idx=2,
        token_ids=token_ids,
        y_token=torch.zeros(token_ids.numel()),
        tau=tau,
    )

    assert graph["x"].shape == (token_ids.numel(), 4)
    assert model.model.returned_attentions == (None, None)
    for layer in model.model.layers:
        assert layer.self_attn.output_attention_flags == [True]
        assert not layer.self_attn._forward_hooks


def test_original_attention_entrypoint_exposes_only_full_extraction_cli():
    project_dir = Path(__file__).resolve().parents[1]

    result = subprocess.run(
        [sys.executable, "get_response_attention.py", "--help"],
        cwd=project_dir,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0
    assert "--dataset-dir" in result.stdout
    assert "--model-path" in result.stdout
    assert "--attn-implementation" in result.stdout
    assert "--tau" in result.stdout
    assert "--resume-existing" in result.stdout
    assert "--attention-layer" not in result.stdout
    assert "--top-k" not in result.stdout
    assert "--max-length" not in result.stdout


def test_fresh_extraction_refuses_existing_graph_before_loading_observer(
    tmp_path,
    monkeypatch,
):
    dataset_dir = tmp_path / "dataset"
    model_path = tmp_path / "model"
    output_dir = tmp_path / "graphs"
    dataset_dir.mkdir()
    model_path.mkdir()
    output_dir.mkdir()
    (dataset_dir / "source_info.jsonl").write_text("", encoding="utf-8")
    (dataset_dir / "response.jsonl").write_text("", encoding="utf-8")
    (output_dir / "old.pt").write_bytes(b"old-cache")

    args = SimpleNamespace(
        dataset_dir=dataset_dir,
        model_path=model_path,
        output_dir=output_dir,
        split="train",
        generator_model="llama-2-7b-chat",
        task_type="all",
        tau=0.01,
        device="cpu",
        attn_implementation="eager",
        dtype="float32",
        resume_existing=False,
    )
    monkeypatch.setattr(ragtruth_builder, "_parse_args", lambda: args)
    monkeypatch.setattr(
        ragtruth_builder,
        "load_ragtruth_samples",
        lambda *unused_args, **unused_kwargs: [
            {
                "id": "r1",
                "source_id": "s1",
                "model": "llama-2-7b-chat",
                "split": "train",
                "task_type": "QA",
                "quality": "good",
                "prompt": "question",
                "response": "answer",
                "labels": [],
            }
        ],
    )
    monkeypatch.setattr(
        ragtruth_builder,
        "_load_observer",
        lambda *unused_args, **unused_kwargs: pytest.fail(
            "observer must not load when a fresh directory contains old graphs"
        ),
    )

    with pytest.raises(RuntimeError, match="fresh extraction.*1 \\.pt"):
        ragtruth_builder.main()


@pytest.mark.parametrize(
    ("corruption", "pattern"),
    [
        ("response-id", "response_id"),
        ("dtype", "configured dtype"),
        ("content", "cache SHA-256"),
    ],
)
def test_resume_existing_graph_revalidates_its_attention_cache(
    tmp_path,
    monkeypatch,
    corruption,
    pattern,
):
    dataset_dir = tmp_path / "dataset"
    model_path = tmp_path / "model"
    output_dir = tmp_path / "graphs"
    cache_dir = tmp_path / "attention"
    for directory in (dataset_dir, model_path, output_dir, cache_dir):
        directory.mkdir()
    (dataset_dir / "source_info.jsonl").write_text("", encoding="utf-8")
    (dataset_dir / "response.jsonl").write_text("", encoding="utf-8")

    cache, sample, input_ids, token_labels = _valid_attention_cache()
    if corruption == "content":
        cache["attention_diagonal"][0, 0, 3] = 0.5
        cache["response_column_indices"][1:] = torch.tensor([0, 2])
        cache["response_values"][1:] = torch.tensor(
            [0.3, 0.2],
            dtype=cache["response_values"].dtype,
        )
    cache_path = cache_dir / "attention_r1.pt"
    torch.save(cache, cache_path)
    original_cache_sha256 = ragtruth_builder._sha256_file(cache_path)
    graph = hypergraph_from_attention_cache(deepcopy(cache), tau=0.01)
    graph = ragtruth_builder._complete_graph_metadata(
        graph,
        sample,
        response_idx=2,
        token_labels=token_labels,
        input_length=input_ids.numel(),
        tau=0.01,
        extraction_fingerprint="graph-fingerprint",
        attention_cache_fingerprint="cache-fingerprint",
        attention_cache_sha256=original_cache_sha256,
    )
    if corruption == "response-id":
        cache["response_id"] = "a-different-response"
    elif corruption == "dtype":
        cache["cache_dtype"] = str(torch.float32)
        cache["attention_diagonal"] = cache["attention_diagonal"].to(torch.float32)
        cache["response_values"] = cache["response_values"].to(torch.float32)
    else:
        cache["response_values"][1:] = torch.tensor(
            [0.25, 0.25],
            dtype=cache["response_values"].dtype,
        )
        ragtruth_builder._validate_graph_matches_attention_cache(
            graph,
            cache,
            tau=0.01,
        )
    torch.save(graph, output_dir / "hypergraph_r1.pt")
    torch.save(cache, cache_path)

    args = SimpleNamespace(
        dataset_dir=dataset_dir,
        model_path=model_path,
        output_dir=output_dir,
        attention_cache_dir=cache_dir,
        attention_cache_dtype="float16",
        attention_cache_floor=0.01,
        split="train",
        generator_model="llama-2-7b-chat",
        task_type="all",
        tau=0.01,
        device="cpu",
        attn_implementation="eager",
        dtype="float32",
        resume_existing=True,
    )
    monkeypatch.setattr(ragtruth_builder, "_parse_args", lambda: args)
    monkeypatch.setattr(
        ragtruth_builder,
        "load_ragtruth_samples",
        lambda *unused_args, **unused_kwargs: [sample],
    )
    monkeypatch.setattr(
        ragtruth_builder,
        "_load_observer",
        lambda *unused_args, **unused_kwargs: (object(), object()),
    )
    monkeypatch.setattr(
        ragtruth_builder,
        "build_extraction_spec",
        lambda *unused_args, **unused_kwargs: {
            "num_hidden_layers": 1,
            "num_attention_heads": 1,
        },
    )
    monkeypatch.setattr(
        ragtruth_builder,
        "build_attention_cache_spec",
        lambda *unused_args, **unused_kwargs: {"is_cache": True},
    )
    monkeypatch.setattr(
        ragtruth_builder,
        "_fingerprint",
        lambda spec: (
            "cache-fingerprint" if spec.get("is_cache") else "graph-fingerprint"
        ),
    )
    monkeypatch.setattr(
        ragtruth_builder,
        "tokenize_ragtruth_sample",
        lambda *unused_args, **unused_kwargs: (input_ids, 2, token_labels),
    )
    monkeypatch.setattr(
        ragtruth_builder,
        "validate_context_length",
        lambda *unused_args, **unused_kwargs: None,
    )
    monkeypatch.setitem(
        sys.modules,
        "tqdm",
        SimpleNamespace(tqdm=lambda values, **unused_kwargs: values),
    )

    with pytest.raises(ArtifactValidationError, match=pattern):
        ragtruth_builder.main()


def test_valid_graph_artifact_accepts_all_layer_head_feature_shape():
    graph = _valid_graph_artifact()

    validate_graph_artifact(
        graph,
        expected_fingerprint="expected-fingerprint",
        expected_response_id="r1",
        expected_layers=2,
        expected_heads=2,
        expected_token_ids=torch.tensor([10, 11, 12, 13]),
        expected_response_idx=2,
        expected_source_id="s1",
        expected_split="test",
        expected_task_type="QA",
        expected_generator_model="Llama-2-7B-chat",
        expected_tau=0.01,
    )


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (
            lambda graph: graph.__setitem__("x", torch.zeros(4, 4)),
            "empty/non-finite",
        ),
        (
            lambda graph: graph.__setitem__("was_truncated", True),
            "no-truncation",
        ),
        (
            lambda graph: graph.__setitem__(
                "extraction_fingerprint",
                "wrong-fingerprint",
            ),
            "fingerprint mismatch",
        ),
        (
            lambda graph: graph.__setitem__("tau", 0.0),
            "tau must be finite and positive",
        ),
        (
            lambda graph: graph.__setitem__("response_token_count", 1),
            "response_token_count",
        ),
    ],
)
def test_graph_artifact_validation_rejects_zero_truncation_and_wrong_fingerprint(
    mutation,
    message,
):
    graph = deepcopy(_valid_graph_artifact())
    mutation(graph)

    with pytest.raises(ArtifactValidationError, match=message):
        validate_graph_artifact(
            graph,
            expected_fingerprint="expected-fingerprint",
            expected_response_id="r1",
            expected_layers=2,
            expected_heads=2,
        )
