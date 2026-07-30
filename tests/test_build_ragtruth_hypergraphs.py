import argparse
import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

import build_ragtruth_hypergraphs as ragtruth_builder
from build_ragtruth_hypergraphs import (
    attention_to_hypergraph,
    extract_selected_layer_attention,
    labels_from_offsets,
    load_ragtruth_samples,
    tokenize_ragtruth_sample,
)


def _write_jsonl(path, records):
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")


def test_ragtruth_loader_joins_sources_and_filters_generator_split_and_task(tmp_path):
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
                "response": "answer",
                "labels": [],
            },
            {
                "id": "r2",
                "source_id": "s1",
                "model": "gpt-4-0613",
                "split": "train",
                "response": "other model",
                "labels": [],
            },
            {
                "id": "r3",
                "source_id": "s1",
                "model": "llama-2-7b-chat",
                "split": "test",
                "response": "test answer",
                "labels": [],
            },
            {
                "id": "r4",
                "source_id": "s2",
                "model": "llama-2-7b-chat",
                "split": "train",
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
    assert samples[0]["prompt"] == "question"
    assert samples[0]["task_type"] == "QA"


def test_character_spans_are_mapped_to_overlapping_response_tokens():
    offsets = [(0, 3), (3, 4), (4, 9), (9, 9)]
    annotations = [
        {"start": 2, "end": 5, "implicit_true": False},
        {"start": 6, "end": 8, "implicit_true": True},
    ]

    labels = labels_from_offsets(offsets, annotations)

    assert labels.tolist() == [1.0, 1.0, 1.0, 0.0]


def test_tokenization_preserves_the_entire_prompt_and_response():
    class FakeTokenizer:
        def apply_chat_template(self, messages, **kwargs):
            assert messages == [{"role": "user", "content": "unchanged prompt"}]
            assert kwargs["add_generation_prompt"] is True
            return [1, 2, 3, 4, 5, 6]

        def __call__(self, text, **kwargs):
            assert text == "answer"
            assert kwargs["add_special_tokens"] is False
            return {
                "input_ids": [7, 8, 9],
                "offset_mapping": [(0, 2), (2, 4), (4, 6)],
            }

    input_ids, response_idx, labels = tokenize_ragtruth_sample(
        FakeTokenizer(),
        {
            "prompt": "unchanged prompt",
            "response": "answer",
            "labels": [{"start": 2, "end": 4}],
        },
    )

    assert input_ids.tolist() == [1, 2, 3, 4, 5, 6, 7, 8, 9]
    assert response_idx == 6
    assert labels.tolist() == [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0]


def test_full_input_beyond_model_context_is_rejected_instead_of_truncated():
    class FakeConfig:
        max_position_embeddings = 8

    class FakeModel:
        config = FakeConfig()

    with pytest.raises(RuntimeError, match="9.*8.*not truncate"):
        ragtruth_builder.validate_context_length(FakeModel(), 9)


def test_attention_is_compacted_into_response_centered_hyperedges():
    attention = torch.zeros(2, 4, 4)
    attention[:, 2, 0] = 0.7
    attention[:, 2, 1] = 0.2
    attention[:, 3, 2] = 0.8
    attention[:, 3, 1] = 0.1
    attention[:, torch.arange(4), torch.arange(4)] = 0.1

    graph = attention_to_hypergraph(
        attention,
        response_idx=2,
        token_ids=torch.tensor([10, 11, 12, 13]),
        y_token=torch.tensor([0.0, 0.0, 1.0, 0.0]),
        tau=0.05,
        top_k=2,
    )

    assert graph["x"].shape == (4, 2)
    assert graph["he_attr"].shape == (2, 3)
    assert graph["he_member_counts"].tolist() == [3.0, 3.0]
    assert graph["he_mark"].tolist() == [[1.0, 0.0], [1.0, 0.0]]
    assert graph["he_incidence_index"].shape == (2, 6)
    assert graph["y_token"].tolist() == [0.0, 0.0, 1.0, 0.0]


def test_attention_is_captured_when_new_decoder_api_discards_attention_output():
    class FakeSelfAttention(torch.nn.Module):
        def __init__(self, value):
            super().__init__()
            self.value = value
            self.attention_flags = []

        def forward(self, hidden_states, output_attentions=False, **kwargs):
            del kwargs
            self.attention_flags.append(output_attentions)
            length = hidden_states.size(1)
            attention = (
                torch.full((1, 2, length, length), self.value)
                if output_attentions
                else None
            )
            return hidden_states, attention

    class FakeLayer(torch.nn.Module):
        def __init__(self, value):
            super().__init__()
            self.self_attn = FakeSelfAttention(value)

        def forward(self, hidden_states, output_attentions=False, **kwargs):
            del kwargs
            hidden_states, _ = self.self_attn(
                hidden_states,
                output_attentions=output_attentions,
            )
            return hidden_states

    class FakeBackbone(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList(
                [FakeLayer(1.0), FakeLayer(2.0), FakeLayer(3.0)]
            )

    class FakeModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = FakeBackbone()

        def forward(
            self,
            input_ids,
            attention_mask,
            output_attentions=False,
            use_cache=False,
        ):
            del attention_mask, use_cache
            hidden = input_ids.float()
            for layer in self.model.layers:
                hidden = layer(
                    hidden,
                    output_attentions=output_attentions,
                )
            return hidden

    model = FakeModel()
    input_ids = torch.tensor([[1, 2, 3]])

    attention = extract_selected_layer_attention(
        model,
        input_ids=input_ids,
        attention_mask=torch.ones_like(input_ids),
        attention_layer=1,
    )

    assert attention.shape == (2, 3, 3)
    assert torch.all(attention == 2.0)
    assert model.model.layers[0].self_attn.attention_flags == [False]
    assert model.model.layers[1].self_attn.attention_flags == [True]
    assert model.model.layers[2].self_attn.attention_flags == [False]


def test_tokenization_keeps_response_offsets_aligned_with_ragtruth_labels():
    class FakeTokenizer:
        def apply_chat_template(self, messages, **kwargs):
            assert messages[-1] == {"role": "user", "content": "prompt"}
            assert kwargs["add_generation_prompt"] is True
            return [1, 2, 3]

        def __call__(self, text, **kwargs):
            assert text == "abcd"
            assert kwargs["return_offsets_mapping"] is True
            return {
                "input_ids": [4, 5],
                "offset_mapping": [(0, 2), (2, 4)],
            }

    input_ids, response_idx, labels = tokenize_ragtruth_sample(
        FakeTokenizer(),
        {
            "prompt": "prompt",
            "response": "abcd",
            "labels": [{"start": 2, "end": 4}],
        },
    )

    assert input_ids.tolist() == [1, 2, 3, 4, 5]
    assert response_idx == 3
    assert labels.tolist() == [0.0, 0.0, 0.0, 0.0, 1.0]


def test_original_attention_entrypoint_exposes_the_ragtruth_cli():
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
    assert "--max-length" not in result.stdout
    assert "--system-prompt" not in result.stdout


def test_missing_selected_layer_attention_stops_on_the_first_sample(
    tmp_path,
    monkeypatch,
):
    _write_jsonl(
        tmp_path / "source_info.jsonl",
        [{"source_id": "s1", "task_type": "QA", "prompt": "question"}],
    )
    _write_jsonl(
        tmp_path / "response.jsonl",
        [
            {
                "id": response_id,
                "source_id": "s1",
                "model": "Llama-2-7B-chat",
                "split": "train",
                "response": "answer",
                "labels": [],
            }
            for response_id in ("r1", "r2")
        ],
    )

    class NoAttentionModule(torch.nn.Module):
        def forward(self, hidden_states, **kwargs):
            del kwargs
            return hidden_states, None

    class NoAttentionLayer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = NoAttentionModule()

        def forward(self, hidden_states, **kwargs):
            hidden_states, _ = self.self_attn(hidden_states, **kwargs)
            return hidden_states

    class FakeBackbone(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList([NoAttentionLayer()])

    class NoAttentionModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = FakeBackbone()
            self.call_count = 0

        def forward(self, input_ids, **kwargs):
            del kwargs
            self.call_count += 1
            return self.model.layers[0](input_ids.float())

    class FakeTokenizer:
        def apply_chat_template(self, messages, **kwargs):
            del messages, kwargs
            return [1, 2]

        def __call__(self, text, **kwargs):
            del text, kwargs
            return {"input_ids": [3], "offset_mapping": [(0, 6)]}

    model = NoAttentionModel()
    args = argparse.Namespace(
        dataset_dir=tmp_path,
        model_path=tmp_path / "model",
        output_dir=tmp_path / "graphs",
        split="train",
        generator_model="llama-2-7b-chat",
        task_type="all",
        attention_layer=0,
        tau=0.05,
        top_k=4,
        device="cpu",
        attn_implementation="sdpa",
        dtype="float32",
        start_index=0,
        max_samples=None,
        overwrite=False,
        fail_fast=False,
    )
    monkeypatch.setattr(ragtruth_builder, "_parse_args", lambda: args)
    monkeypatch.setattr(
        ragtruth_builder,
        "_load_observer",
        lambda *unused: (model, FakeTokenizer()),
    )

    with pytest.raises(RuntimeError, match="selected layer did not return attention"):
        ragtruth_builder.main()

    assert model.call_count == 1
