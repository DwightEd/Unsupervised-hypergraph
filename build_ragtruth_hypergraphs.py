"""Build compact attention hypergraphs directly from the raw RAGTruth files."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import subprocess
from pathlib import Path
from typing import Any

import torch

from attention_cache_numerics import attention_mass_rounding_tolerance


BUILDER_SCHEMA = "original-all-layers-all-heads-full-context-v2"
ATTENTION_CACHE_SCHEMA = "ragtruth-all-layers-all-heads-sparse-response-csr-v1"
INPUT_POLICY = "full_context_no_truncation"
CONSTRUCTION_POLICY = "original_layer_head_response_hyperedges"
ORIGINAL_SYSTEM_PROMPT = "You are a helpful assistant."
QUALITY_POLICY = "official_good_only"
LABEL_POLICY = "all_ragtruth_spans_including_implicit_true"
_ATTENTION_CACHE_BINDING_UNSET = object()


class AttentionCaptureError(RuntimeError):
    """The observer configuration cannot return the requested attention."""


class ContextLengthError(RuntimeError):
    """The complete sample does not fit the observer model context."""


class ArtifactValidationError(RuntimeError):
    """A saved hypergraph does not satisfy its extraction contract."""


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validated_attention_cache_inventory(
    attention_cache_dir: Path,
    *,
    expected_names: list[str],
) -> dict[str, Any]:
    """Return a content-bound inventory only for the exact expected cache set."""

    actual_names = sorted(path.name for path in attention_cache_dir.glob("*.pt"))
    expected_name_set = set(expected_names)
    actual_name_set = set(actual_names)
    if (
        len(expected_name_set) != len(expected_names)
        or actual_name_set != expected_name_set
    ):
        missing = sorted(expected_name_set - actual_name_set)
        unexpected = sorted(actual_name_set - expected_name_set)
        raise ArtifactValidationError(
            "attention cache artifact set mismatch; "
            f"missing={missing}, unexpected={unexpected}"
        )
    return {
        "cache_files": len(actual_names),
        "cache_file_names": actual_names,
        "cache_files_sha256": {
            name: _sha256_file(attention_cache_dir / name) for name in actual_names
        },
    }


def _fingerprint(payload: dict[str, Any]) -> str:
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _git_revision(project_dir: Path) -> str:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=project_dir,
        check=True,
        capture_output=True,
        text=True,
    )
    revision = result.stdout.strip()
    if len(revision) != 40:
        raise RuntimeError("git rev-parse did not return a full commit id")
    return revision


def _atomic_json_dump(payload: dict[str, Any], path: Path) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_torch_save(payload: dict[str, Any], path: Path) -> str:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        torch.save(payload, temporary)
        payload_sha256 = _sha256_file(temporary)
        os.replace(temporary, path)
        return payload_sha256
    finally:
        temporary.unlink(missing_ok=True)


def _normalized_name(value: str) -> str:
    return "".join(character for character in value.casefold() if character.isalnum())


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    records: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            if not isinstance(record, dict):
                raise TypeError(f"{path}:{line_number} is not a JSON object")
            records.append(record)
    return records


def load_ragtruth_samples(
    dataset_dir: Path,
    *,
    split: str,
    generator_model: str,
    task_type: str = "all",
) -> list[dict[str, Any]]:
    """Join RAGTruth responses to source prompts and apply label-free filters."""
    source_records = _read_jsonl(dataset_dir / "source_info.jsonl")
    response_records = _read_jsonl(dataset_dir / "response.jsonl")
    sources = {str(record["source_id"]): record for record in source_records}
    if len(sources) != len(source_records):
        raise ValueError("source_info.jsonl contains duplicate source_id values")
    requested_model = _normalized_name(generator_model)
    requested_task = task_type.casefold()
    requested_split = split.casefold()

    samples: list[dict[str, Any]] = []
    for response in response_records:
        if str(response.get("split", "")).casefold() != requested_split:
            continue
        if _normalized_name(str(response.get("model", ""))) != requested_model:
            continue
        if str(response.get("quality", "")).casefold() != "good":
            continue

        source_id = str(response["source_id"])
        if source_id not in sources:
            raise KeyError(
                f"response {response.get('id')} references missing {source_id}"
            )
        source = sources[source_id]
        source_task = str(source["task_type"])
        if requested_task != "all" and source_task.casefold() != requested_task:
            continue

        samples.append(
            {
                **response,
                "source_id": source_id,
                "prompt": source["prompt"],
                "task_type": source_task,
                "source": source.get("source"),
                "source_info": source.get("source_info"),
            }
        )
    return samples


def labels_from_offsets(
    offsets: list[tuple[int, int]] | list[list[int]],
    annotations: list[dict[str, Any]],
) -> torch.Tensor:
    """Map RAGTruth character spans to response-token binary labels."""
    labels = torch.zeros(len(offsets), dtype=torch.float32)
    hallucination_spans = [
        (int(annotation["start"]), int(annotation["end"])) for annotation in annotations
    ]
    for token_index, (token_start, token_end) in enumerate(offsets):
        if token_start == token_end:
            continue
        if any(
            token_start < annotation_end and token_end > annotation_start
            for annotation_start, annotation_end in hallucination_spans
        ):
            labels[token_index] = 1.0
    return labels


def _token_ids_list(values: Any) -> list[int]:
    if torch.is_tensor(values):
        return [int(value) for value in values.reshape(-1).tolist()]
    if values and isinstance(values[0], list):
        values = values[0]
    return [int(value) for value in values]


def tokenize_ragtruth_sample(
    tokenizer: Any,
    sample: dict[str, Any],
) -> tuple[torch.Tensor, int, torch.Tensor]:
    """Tokenize the original chat prompt plus complete response without truncation."""

    messages = [
        {"role": "system", "content": ORIGINAL_SYSTEM_PROMPT},
        {"role": "user", "content": str(sample["prompt"])},
    ]
    rendered_prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    response_text = str(sample["response"])
    full_text = rendered_prompt + response_text
    encoding = tokenizer(
        full_text,
        add_special_tokens=False,
        return_offsets_mapping=True,
    )
    if "offset_mapping" not in encoding:
        raise RuntimeError("a fast tokenizer with offset mappings is required")
    input_ids = _token_ids_list(encoding["input_ids"])
    offsets = [tuple(map(int, offset)) for offset in encoding["offset_mapping"]]
    if len(input_ids) != len(offsets):
        raise ValueError("token ids and offset mappings must have equal lengths")

    prompt_boundary = len(rendered_prompt)
    response_idx: int | None = None
    response_offsets: list[tuple[int, int]] = []
    for token_index, (token_start, token_end) in enumerate(offsets):
        if token_start < prompt_boundary < token_end:
            raise ValueError(
                "a token crosses the prompt/response boundary; exact response "
                "label alignment is impossible"
            )
        if token_end <= prompt_boundary:
            continue
        if token_start < prompt_boundary:
            raise ValueError("invalid prompt/response token boundary")
        if response_idx is None:
            response_idx = token_index
        response_offsets.append(
            (token_start - prompt_boundary, token_end - prompt_boundary)
        )
    if response_idx is None or response_idx <= 0 or response_idx >= len(input_ids):
        raise ValueError("the complete response produced no aligned response tokens")
    if len(response_offsets) != len(input_ids) - response_idx:
        raise ValueError("response token offsets are not a contiguous suffix")

    response_labels = labels_from_offsets(
        response_offsets,
        sample.get("labels", []),
    )
    return (
        torch.tensor(input_ids, dtype=torch.long),
        response_idx,
        torch.cat(
            [
                torch.zeros(response_idx, dtype=torch.float32),
                response_labels.to(torch.float32),
            ]
        ),
    )


def validate_context_length(model: torch.nn.Module, input_length: int) -> None:
    """Reject an over-limit full sample without modifying its tokens."""
    config = getattr(model, "config", None)
    context_limit = getattr(config, "max_position_embeddings", None)
    if context_limit is None:
        return
    context_limit = int(context_limit)
    if context_limit > 0 and input_length > context_limit:
        raise ContextLengthError(
            f"full input length {input_length} exceeds model context limit "
            f"{context_limit}; input was not truncated"
        )


class OriginalHypergraphCollector:
    """Stream all-layer attentions into the original sparse hypergraph format."""

    def __init__(
        self,
        *,
        response_idx: int,
        token_ids: torch.Tensor,
        y_token: torch.Tensor,
        num_layers: int,
        heads_per_layer: int,
        tau: float,
        cache_dtype: torch.dtype | None = None,
        cache_floor: float | None = None,
        build_graph: bool = True,
    ) -> None:
        if num_layers <= 0 or heads_per_layer <= 0:
            raise ValueError("the observer must expose positive layer/head counts")
        if tau <= 0:
            raise ValueError("tau must be positive for uncapped original construction")
        self.response_idx = int(response_idx)
        self.token_ids = token_ids.detach().cpu().to(torch.long)
        self.y_token = y_token.detach().cpu().to(torch.float32)
        self.num_layers = int(num_layers)
        self.heads_per_layer = int(heads_per_layer)
        self.total_heads = self.num_layers * self.heads_per_layer
        self.tau = float(tau)
        self.cache_dtype = cache_dtype
        self.cache_floor = cache_floor
        self.build_graph = bool(build_graph)
        if self.cache_dtype is not None:
            if self.cache_floor is None or self.cache_floor <= 0:
                raise ValueError(
                    "a positive cache_floor is required when caching attention"
                )
            if self.tau < self.cache_floor:
                raise ValueError("tau must be greater than or equal to cache_floor")
        self.sequence_length = int(self.token_ids.numel())
        self.node_features = (
            torch.empty(
                (self.sequence_length, self.total_heads),
                dtype=torch.float32,
            )
            if self.build_graph
            else None
        )
        self.incidence_nodes: list[torch.Tensor] = []
        self.incidence_edges: list[torch.Tensor] = []
        self.hyperedge_attributes: list[torch.Tensor] = []
        self.hyperedge_marks: list[torch.Tensor] = []
        self.member_counts: list[int] = []
        self.layers_seen: list[int] = []
        self.cached_diagonals: list[torch.Tensor] = []
        self.cached_row_ptr: list[int] = [0]
        self.cached_column_indices: list[torch.Tensor] = []
        self.cached_values: list[torch.Tensor] = []
        self.cached_nnz = 0

    def consume_layer(self, layer_index: int, attention: torch.Tensor) -> None:
        """Consume exactly one [1, H, T, T] attention tensor, then release it."""

        expected_layer = len(self.layers_seen)
        if layer_index != expected_layer:
            raise AttentionCaptureError(
                f"expected attention layer {expected_layer}, got {layer_index}"
            )
        if attention.ndim != 4 or attention.size(0) != 1:
            raise AttentionCaptureError(
                "captured attention must have shape [1, heads, tokens, tokens]"
            )
        if attention.size(1) != self.heads_per_layer:
            raise AttentionCaptureError(
                f"layer {layer_index} returned {attention.size(1)} heads; "
                f"expected {self.heads_per_layer}"
            )
        if (
            attention.size(2) != self.sequence_length
            or attention.size(3) != self.sequence_length
        ):
            raise AttentionCaptureError(
                f"layer {layer_index} attention has token shape "
                f"{tuple(attention.shape[-2:])}; expected "
                f"({self.sequence_length}, {self.sequence_length})"
            )

        layer_attention = attention[0].detach()
        diagonal_by_head = layer_attention.diagonal(dim1=-2, dim2=-1).to(
            device="cpu",
            dtype=torch.float32,
        )
        response_attention = layer_attention[
            :,
            self.response_idx :,
            :,
        ].to(device="cpu")
        self.consume_compact_layer(
            layer_index,
            diagonal_by_head,
            response_attention,
        )

    def consume_compact_layer(
        self,
        layer_index: int,
        diagonal_by_head: torch.Tensor,
        response_attention: torch.Tensor,
    ) -> None:
        """Consume the lossless subset needed by the original construction."""

        expected_layer = len(self.layers_seen)
        if layer_index != expected_layer:
            raise AttentionCaptureError(
                f"expected attention layer {expected_layer}, got {layer_index}"
            )
        expected_diagonal_shape = (self.heads_per_layer, self.sequence_length)
        expected_response_shape = (
            self.heads_per_layer,
            self.sequence_length - self.response_idx,
            self.sequence_length,
        )
        if tuple(diagonal_by_head.shape) != expected_diagonal_shape:
            raise AttentionCaptureError(
                f"layer {layer_index} diagonal has shape "
                f"{tuple(diagonal_by_head.shape)}; expected "
                f"{expected_diagonal_shape}"
            )
        if tuple(response_attention.shape) != expected_response_shape:
            raise AttentionCaptureError(
                f"layer {layer_index} response attention has shape "
                f"{tuple(response_attention.shape)}; expected "
                f"{expected_response_shape}"
            )

        diagonal_by_head = diagonal_by_head.detach().to(
            device="cpu",
            dtype=torch.float32,
        )
        response_attention = response_attention.detach().to(device="cpu")
        feature_start = layer_index * self.heads_per_layer
        if self.build_graph:
            diagonal = diagonal_by_head.transpose(0, 1).clamp(0.0, 1.0)
            self.node_features[
                :, feature_start : feature_start + self.heads_per_layer
            ] = diagonal
        if self.cache_dtype is not None:
            self.cached_diagonals.append(diagonal_by_head.to(dtype=self.cache_dtype))
        if self.cache_dtype is not None and not self.build_graph:
            # Preserve the original row-wise implementation's threshold
            # semantics: half-precision attention is promoted before the
            # strict comparison against the Python float cache floor.
            response_attention = response_attention.to(torch.float32)
            response_length = self.sequence_length - self.response_idx
            centers = torch.arange(
                self.response_idx,
                self.sequence_length,
            ).reshape(1, response_length, 1)
            columns = torch.arange(self.sequence_length).reshape(1, 1, -1)
            cache_mask = (response_attention > self.cache_floor) & (columns < centers)
            row_counts = cache_mask.sum(dim=-1).reshape(-1).to(torch.int64)
            cumulative_counts = row_counts.cumsum(dim=0) + self.cached_nnz
            self.cached_row_ptr.extend(cumulative_counts.tolist())
            nonzero = cache_mask.nonzero(as_tuple=False)
            if nonzero.numel():
                self.cached_column_indices.append(nonzero[:, 2].to(torch.int32))
                self.cached_values.append(
                    response_attention[cache_mask].to(self.cache_dtype)
                )
            self.cached_nnz += int(row_counts.sum().item())
            self.layers_seen.append(layer_index)
            return

        for local_head in range(self.heads_per_layer):
            global_head = feature_start + local_head
            normalized_head = float(global_head) / max(1.0, self.total_heads - 1)
            head_attention = response_attention[local_head].to(torch.float32)
            head_cache_columns: list[torch.Tensor] = []
            head_cache_values: list[torch.Tensor] = []
            for relative_center, row in enumerate(head_attention):
                center = self.response_idx + relative_center
                if self.cache_dtype is not None:
                    cache_selected = torch.nonzero(
                        row[:center] > self.cache_floor,
                        as_tuple=False,
                    ).flatten()
                    if cache_selected.numel():
                        head_cache_columns.append(cache_selected.to(torch.int32))
                        head_cache_values.append(
                            row[cache_selected].to(self.cache_dtype)
                        )
                        self.cached_nnz += int(cache_selected.numel())
                    self.cached_row_ptr.append(self.cached_nnz)
                selected = torch.nonzero(
                    row[:center] > self.tau,
                    as_tuple=False,
                ).flatten()
                if selected.numel() == 0:
                    continue

                members = torch.cat(
                    [selected, selected.new_tensor([center])],
                )
                edge_id = len(self.hyperedge_attributes)
                member_count = int(members.numel())
                self.incidence_nodes.append(members)
                self.incidence_edges.append(
                    torch.full((member_count,), edge_id, dtype=torch.long)
                )

                attention_values = row[members]
                mean_value = float(attention_values.mean().item())
                max_value = float(attention_values.max().item())
                self.hyperedge_attributes.append(
                    torch.tensor(
                        [
                            max(0.0, min(mean_value, 1.0)),
                            max(0.0, min(max_value, 1.0)),
                            max(0.0, min(normalized_head, 1.0)),
                        ],
                        dtype=torch.float32,
                    )
                )
                crosses_prompt = bool((selected < self.response_idx).any().item())
                self.hyperedge_marks.append(
                    torch.tensor(
                        [1.0, 0.0] if crosses_prompt else [0.0, 1.0],
                        dtype=torch.float32,
                    )
                )
                self.member_counts.append(member_count)
            if head_cache_columns:
                self.cached_column_indices.append(torch.cat(head_cache_columns))
                self.cached_values.append(torch.cat(head_cache_values))
            del head_attention

        self.layers_seen.append(layer_index)

    def consume_sparse_layer(
        self,
        layer_index: int,
        diagonal_by_head: torch.Tensor,
        row_ptr: torch.Tensor,
        column_indices: torch.Tensor,
        values: torch.Tensor,
    ) -> None:
        """Consume one layer from the persisted sparse response-row cache."""

        expected_layer = len(self.layers_seen)
        if layer_index != expected_layer:
            raise AttentionCaptureError(
                f"expected attention layer {expected_layer}, got {layer_index}"
            )
        if tuple(diagonal_by_head.shape) != (
            self.heads_per_layer,
            self.sequence_length,
        ):
            raise AttentionCaptureError("cached attention diagonal shape mismatch")
        rows_per_layer = self.heads_per_layer * (
            self.sequence_length - self.response_idx
        )
        if row_ptr.numel() != rows_per_layer + 1:
            raise AttentionCaptureError("cached CSR row pointer shape mismatch")

        diagonal_by_head = diagonal_by_head.to(torch.float32)
        feature_start = layer_index * self.heads_per_layer
        self.node_features[:, feature_start : feature_start + self.heads_per_layer] = (
            diagonal_by_head.transpose(0, 1).clamp(0.0, 1.0)
        )
        response_length = self.sequence_length - self.response_idx

        for local_head in range(self.heads_per_layer):
            global_head = feature_start + local_head
            normalized_head = float(global_head) / max(1.0, self.total_heads - 1)
            for relative_center in range(response_length):
                local_row = local_head * response_length + relative_center
                start = int(row_ptr[local_row].item())
                end = int(row_ptr[local_row + 1].item())
                center = self.response_idx + relative_center
                row_columns = column_indices[start:end].to(torch.long)
                row_values = values[start:end].to(torch.float32)
                keep = row_values > self.tau
                selected = row_columns[keep]
                selected_values = row_values[keep]
                if selected.numel() == 0:
                    continue

                members = torch.cat(
                    [selected, selected.new_tensor([center])],
                )
                edge_id = len(self.hyperedge_attributes)
                member_count = int(members.numel())
                self.incidence_nodes.append(members)
                self.incidence_edges.append(
                    torch.full((member_count,), edge_id, dtype=torch.long)
                )
                center_attention = diagonal_by_head[local_head, center].reshape(1)
                attention_values = torch.cat([selected_values, center_attention])
                mean_value = float(attention_values.mean().item())
                max_value = float(attention_values.max().item())
                self.hyperedge_attributes.append(
                    torch.tensor(
                        [
                            max(0.0, min(mean_value, 1.0)),
                            max(0.0, min(max_value, 1.0)),
                            max(0.0, min(normalized_head, 1.0)),
                        ],
                        dtype=torch.float32,
                    )
                )
                crosses_prompt = bool((selected < self.response_idx).any().item())
                self.hyperedge_marks.append(
                    torch.tensor(
                        [1.0, 0.0] if crosses_prompt else [0.0, 1.0],
                        dtype=torch.float32,
                    )
                )
                self.member_counts.append(member_count)

        self.layers_seen.append(layer_index)

    def attention_cache(self) -> dict[str, Any]:
        if self.cache_dtype is None:
            raise RuntimeError("attention caching was not enabled")
        expected_layers = list(range(self.num_layers))
        if self.layers_seen != expected_layers:
            raise AttentionCaptureError(
                f"captured layers {self.layers_seen}; expected {expected_layers}"
            )
        expected_rows = self.total_heads * (self.sequence_length - self.response_idx)
        if len(self.cached_diagonals) != self.num_layers:
            raise AttentionCaptureError("the attention cache is incomplete")
        if len(self.cached_row_ptr) != expected_rows + 1:
            raise AttentionCaptureError("the sparse attention cache is incomplete")
        if self.cached_column_indices:
            column_indices = torch.cat(self.cached_column_indices)
            values = torch.cat(self.cached_values)
        else:
            column_indices = torch.zeros(0, dtype=torch.int32)
            values = torch.zeros(0, dtype=self.cache_dtype)
        return {
            "attention_diagonal": torch.stack(self.cached_diagonals),
            "response_row_ptr": torch.tensor(
                self.cached_row_ptr,
                dtype=torch.int64,
            ),
            "response_column_indices": column_indices,
            "response_values": values,
            "attention_floor": float(self.cache_floor),
        }

    def finalize(self) -> dict[str, Any]:
        if not self.build_graph:
            raise RuntimeError(
                "graph construction was disabled for this attention collector"
            )
        expected_layers = list(range(self.num_layers))
        if self.layers_seen != expected_layers:
            raise AttentionCaptureError(
                f"captured layers {self.layers_seen}; expected {expected_layers}"
            )
        if self.incidence_nodes:
            incidence_index = torch.stack(
                [
                    torch.cat(self.incidence_nodes),
                    torch.cat(self.incidence_edges),
                ]
            )
            hyperedge_attr = torch.stack(self.hyperedge_attributes)
            hyperedge_mark = torch.stack(self.hyperedge_marks)
        else:
            incidence_index = torch.zeros((2, 0), dtype=torch.long)
            hyperedge_attr = torch.zeros((0, 3), dtype=torch.float32)
            hyperedge_mark = torch.zeros((0, 2), dtype=torch.float32)

        return {
            "response_idx": self.response_idx,
            "token_ids": self.token_ids,
            "x": self.node_features,
            "he_incidence_index": incidence_index,
            "he_attr": hyperedge_attr,
            "he_mark": hyperedge_mark,
            "he_member_counts": torch.tensor(
                self.member_counts,
                dtype=torch.float32,
            ),
            "y_token": self.y_token,
            "num_attention_layers": self.num_layers,
            "num_attention_heads": self.heads_per_layer,
            "num_flattened_attention_heads": self.total_heads,
        }


def extract_original_hypergraph(
    model: torch.nn.Module,
    *,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    response_idx: int,
    token_ids: torch.Tensor,
    y_token: torch.Tensor,
    tau: float,
    attention_cache_dtype: torch.dtype | None = None,
    attention_cache_floor: float | None = None,
) -> dict[str, Any]:
    """Run one full forward while compacting every layer/head immediately."""

    backbone = getattr(model, "model", None)
    layers = getattr(backbone, "layers", None)
    if layers is None or not callable(backbone):
        raise TypeError("model does not expose a callable model.layers backbone")
    config = getattr(model, "config", None)
    expected_layers = int(getattr(config, "num_hidden_layers", len(layers)))
    expected_heads = int(getattr(config, "num_attention_heads", 0))
    if len(layers) != expected_layers:
        raise AttentionCaptureError(
            f"model exposes {len(layers)} layers but config declares "
            f"{expected_layers}"
        )
    if expected_heads <= 0:
        raise AttentionCaptureError("model config has no positive num_attention_heads")
    implementation = getattr(config, "_attn_implementation", "eager")
    if implementation != "eager":
        raise AttentionCaptureError(
            f"exact attention extraction requires eager attention, got "
            f"{implementation!r}"
        )

    collector = OriginalHypergraphCollector(
        response_idx=response_idx,
        token_ids=token_ids,
        y_token=y_token,
        num_layers=expected_layers,
        heads_per_layer=expected_heads,
        tau=tau,
        cache_dtype=attention_cache_dtype,
        cache_floor=attention_cache_floor,
        build_graph=attention_cache_dtype is None,
    )
    handles: list[Any] = []

    def make_hook(layer_index: int):
        def capture_attention(
            _module: torch.nn.Module,
            _inputs: tuple[Any, ...],
            output: Any,
        ) -> Any:
            if not isinstance(output, tuple) or len(output) < 2 or output[1] is None:
                raise AttentionCaptureError(
                    f"layer {layer_index} did not return attention; "
                    "use attn_implementation='eager'"
                )
            collector.consume_layer(layer_index, output[1])
            compact_output = list(output)
            compact_output[1] = None
            return tuple(compact_output)

        return capture_attention

    for layer_index, layer in enumerate(layers):
        self_attention = getattr(layer, "self_attn", None)
        if self_attention is None:
            raise TypeError(f"decoder layer {layer_index} does not expose self_attn")
        handles.append(self_attention.register_forward_hook(make_hook(layer_index)))

    try:
        with torch.inference_mode():
            result = backbone(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_attentions=True,
                use_cache=False,
                return_dict=True,
            )
        del result
    finally:
        for handle in handles:
            handle.remove()

    if attention_cache_dtype is not None:
        return collector.attention_cache()
    return collector.finalize()


def validate_graph_artifact(
    graph: dict[str, Any],
    *,
    expected_fingerprint: str,
    expected_response_id: str,
    expected_layers: int,
    expected_heads: int,
    expected_token_ids: torch.Tensor | None = None,
    expected_y_token: torch.Tensor | None = None,
    expected_response_idx: int | None = None,
    expected_source_id: str | None = None,
    expected_split: str | None = None,
    expected_task_type: str | None = None,
    expected_generator_model: str | None = None,
    expected_tau: float | None = None,
    expected_attention_cache_binding: tuple[str, str] | None | object = (
        _ATTENTION_CACHE_BINDING_UNSET
    ),
    require_edges: bool = True,
) -> None:
    """Validate tensor structure, provenance, and the no-truncation contract."""

    required = {
        "response_idx",
        "response_id",
        "source_id",
        "split",
        "task_type",
        "generator_model",
        "quality",
        "response_label",
        "token_ids",
        "x",
        "he_incidence_index",
        "he_attr",
        "he_mark",
        "he_member_counts",
        "y_token",
        "extraction_fingerprint",
        "attention_cache_fingerprint",
        "attention_cache_sha256",
        "builder_schema",
        "input_policy",
        "construction_policy",
        "quality_policy",
        "label_policy",
        "was_truncated",
        "input_length",
        "original_input_length",
        "prompt_token_count",
        "response_token_count",
        "tau",
        "num_attention_layers",
        "num_attention_heads",
        "num_flattened_attention_heads",
    }
    missing = sorted(required - graph.keys())
    if missing:
        raise ArtifactValidationError("missing graph fields: " + ", ".join(missing))
    if str(graph["response_id"]) != expected_response_id:
        raise ArtifactValidationError(
            f"response_id={graph['response_id']!r}, expected {expected_response_id!r}"
        )
    if graph["extraction_fingerprint"] != expected_fingerprint:
        raise ArtifactValidationError("extraction fingerprint mismatch")
    graph_cache_fingerprint = graph["attention_cache_fingerprint"]
    graph_cache_sha256 = graph["attention_cache_sha256"]
    if graph_cache_fingerprint is None:
        if graph_cache_sha256 is not None:
            raise ArtifactValidationError(
                "direct graph unexpectedly declares an attention cache hash"
            )
    elif not (
        isinstance(graph_cache_fingerprint, str)
        and graph_cache_fingerprint
        and isinstance(graph_cache_sha256, str)
        and len(graph_cache_sha256) == 64
        and all(character in "0123456789abcdef" for character in graph_cache_sha256)
    ):
        raise ArtifactValidationError("graph attention cache binding is invalid")
    if expected_attention_cache_binding is not _ATTENTION_CACHE_BINDING_UNSET:
        if expected_attention_cache_binding is None:
            if graph_cache_fingerprint is not None or graph_cache_sha256 is not None:
                raise ArtifactValidationError(
                    "graph unexpectedly depends on an attention cache"
                )
        elif (
            graph_cache_fingerprint,
            graph_cache_sha256,
        ) != expected_attention_cache_binding:
            raise ArtifactValidationError("graph attention cache SHA-256 mismatch")
    if graph["builder_schema"] != BUILDER_SCHEMA:
        raise ArtifactValidationError("builder schema mismatch")
    if graph["input_policy"] != INPUT_POLICY or bool(graph["was_truncated"]):
        raise ArtifactValidationError("artifact violates the no-truncation policy")
    if graph["construction_policy"] != CONSTRUCTION_POLICY:
        raise ArtifactValidationError("hypergraph construction policy mismatch")
    if graph["quality_policy"] != QUALITY_POLICY:
        raise ArtifactValidationError("quality policy mismatch")
    if graph["label_policy"] != LABEL_POLICY:
        raise ArtifactValidationError("label policy mismatch")
    if str(graph.get("quality", "")).casefold() != "good":
        raise ArtifactValidationError(
            "artifact is not an official good-quality response"
        )
    if expected_source_id is not None and str(graph["source_id"]) != (
        expected_source_id
    ):
        raise ArtifactValidationError("source_id mismatch")
    if expected_split is not None and str(graph["split"]) != expected_split:
        raise ArtifactValidationError("split mismatch")
    if expected_task_type is not None and str(graph["task_type"]) != (
        expected_task_type
    ):
        raise ArtifactValidationError("task_type mismatch")
    if expected_generator_model is not None and _normalized_name(
        str(graph["generator_model"])
    ) != _normalized_name(expected_generator_model):
        raise ArtifactValidationError("generator model mismatch")
    try:
        artifact_tau = float(graph["tau"])
    except (TypeError, ValueError) as error:
        raise ArtifactValidationError("tau is not numeric") from error
    if not math.isfinite(artifact_tau) or artifact_tau <= 0:
        raise ArtifactValidationError("tau must be finite and positive")
    if expected_tau is not None and artifact_tau != float(expected_tau):
        raise ArtifactValidationError("tau mismatch")

    token_ids = torch.as_tensor(graph["token_ids"]).flatten()
    y_token = torch.as_tensor(graph["y_token"]).flatten()
    x = torch.as_tensor(graph["x"])
    incidence = torch.as_tensor(graph["he_incidence_index"])
    edge_attr = torch.as_tensor(graph["he_attr"])
    edge_mark = torch.as_tensor(graph["he_mark"])
    member_counts = torch.as_tensor(graph["he_member_counts"]).flatten()
    num_tokens = int(token_ids.numel())
    response_idx = int(graph["response_idx"])
    expected_flattened_heads = expected_layers * expected_heads

    if not 0 < response_idx < num_tokens:
        raise ArtifactValidationError("response_idx is outside the token sequence")
    if expected_response_idx is not None and response_idx != int(expected_response_idx):
        raise ArtifactValidationError(
            "response_idx differs from fresh full-context tokenization"
        )
    if y_token.numel() != num_tokens:
        raise ArtifactValidationError("token labels do not align with token ids")
    if x.shape != (num_tokens, expected_flattened_heads):
        raise ArtifactValidationError(
            f"x has shape {tuple(x.shape)}, expected "
            f"({num_tokens}, {expected_flattened_heads})"
        )
    if not torch.isfinite(x).all() or not bool(torch.count_nonzero(x).item()):
        raise ArtifactValidationError("node attention features are empty/non-finite")
    if incidence.ndim != 2 or incidence.size(0) != 2:
        raise ArtifactValidationError("incidence index must have shape [2, K]")
    if edge_attr.ndim != 2 or edge_attr.size(1) != 3:
        raise ArtifactValidationError("he_attr must have shape [E, 3]")
    if edge_mark.shape != (edge_attr.size(0), 2):
        raise ArtifactValidationError("he_mark does not align with he_attr")
    if member_counts.numel() != edge_attr.size(0):
        raise ArtifactValidationError("he_member_counts does not align with edges")
    if require_edges and edge_attr.size(0) == 0:
        raise ArtifactValidationError("hypergraph contains no hyperedges")
    if not torch.isfinite(edge_attr).all() or not torch.isfinite(edge_mark).all():
        raise ArtifactValidationError("hyperedge features contain non-finite values")
    if incidence.size(1) != int(member_counts.sum().item()):
        raise ArtifactValidationError("incidence count does not match member counts")
    if incidence.numel():
        nodes, edge_ids = incidence
        if int(nodes.min()) < 0 or int(nodes.max()) >= num_tokens:
            raise ArtifactValidationError("incidence contains an invalid node id")
        if int(edge_ids.min()) != 0 or int(edge_ids.max()) != edge_attr.size(0) - 1:
            raise ArtifactValidationError("hyperedge ids are not contiguous")
        actual_counts = torch.bincount(
            edge_ids.to(torch.long),
            minlength=edge_attr.size(0),
        ).to(member_counts.dtype)
        if not torch.equal(actual_counts, member_counts):
            raise ArtifactValidationError("stored hyperedge member counts are wrong")
    if int(graph["input_length"]) != num_tokens:
        raise ArtifactValidationError("input_length does not match token_ids")
    if int(graph["original_input_length"]) != num_tokens:
        raise ArtifactValidationError("original input length proves truncation")
    if int(graph["prompt_token_count"]) != response_idx:
        raise ArtifactValidationError("prompt_token_count does not match response_idx")
    if int(graph["response_token_count"]) != num_tokens - response_idx:
        raise ArtifactValidationError(
            "response_token_count does not match the full token sequence"
        )
    if int(graph["num_attention_layers"]) != expected_layers:
        raise ArtifactValidationError("attention layer count mismatch")
    if int(graph["num_attention_heads"]) != expected_heads:
        raise ArtifactValidationError("attention head count mismatch")
    if int(graph["num_flattened_attention_heads"]) != expected_flattened_heads:
        raise ArtifactValidationError("flattened attention head count mismatch")
    if expected_token_ids is not None and not torch.equal(
        token_ids.to(torch.long),
        expected_token_ids.detach().cpu().flatten().to(torch.long),
    ):
        raise ArtifactValidationError(
            "saved token ids differ from a fresh full-context tokenization"
        )
    if expected_y_token is not None and not torch.equal(
        y_token.to(torch.float32),
        expected_y_token.detach().cpu().flatten().to(torch.float32),
    ):
        raise ArtifactValidationError(
            "saved labels differ from fresh RAGTruth span alignment"
        )
    expected_response_label = float(y_token[response_idx:].any().item())
    if float(graph.get("response_label", -1.0)) != expected_response_label:
        raise ArtifactValidationError(
            "response_label differs from the response-token labels"
        )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build the original all-layer/all-head attention hypergraphs from "
            "complete RAGTruth prompts and responses without truncation."
        )
    )
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--attention-cache-dir",
        type=Path,
        help=(
            "Save/load one compact attention .pt per sample. Rebuilding "
            "hypergraphs from this directory does not run teacher forcing."
        ),
    )
    parser.add_argument(
        "--attention-cache-dtype",
        choices=("float16", "bfloat16", "float32"),
        default="float16",
    )
    parser.add_argument(
        "--attention-cache-floor",
        type=float,
        help=(
            "Persist attention values strictly above this floor. Cached "
            "hypergraphs may only be rebuilt with tau >= this value. "
            "Defaults to the current --tau."
        ),
    )
    parser.add_argument("--split", choices=("train", "test"), required=True)
    parser.add_argument("--generator-model", default="llama-2-7b-chat")
    parser.add_argument(
        "--task-type",
        choices=("all", "QA", "Summary", "Data2txt"),
        default="all",
    )
    parser.add_argument("--tau", type=float, default=0.01)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--attn-implementation",
        choices=("eager",),
        default="eager",
        help="Exact attention extraction requires the eager backend.",
    )
    parser.add_argument(
        "--dtype",
        choices=("auto", "float16", "bfloat16", "float32"),
        default="auto",
    )
    parser.add_argument(
        "--resume-existing",
        action="store_true",
        help=(
            "Resume only artifacts that pass fingerprint and tensor validation. "
            "Without this flag, any existing .pt file aborts the extraction."
        ),
    )
    return parser.parse_args()


def _resolve_dtype(name: str, device: torch.device) -> torch.dtype:
    if name == "float16":
        return torch.float16
    if name == "bfloat16":
        return torch.bfloat16
    if name == "float32":
        return torch.float32
    if device.type == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.float32


def _resolve_attention_cache_dtype(name: str) -> torch.dtype:
    if name == "float16":
        return torch.float16
    if name == "bfloat16":
        return torch.bfloat16
    if name == "float32":
        return torch.float32
    raise ValueError(f"unsupported attention cache dtype: {name}")


def _load_observer(
    model_path: Path,
    device: torch.device,
    dtype: torch.dtype,
    attn_implementation: str,
):
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as error:
        raise RuntimeError(
            "transformers is required; install requirements-ragtruth.txt"
        ) from error

    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        use_fast=True,
        local_files_only=True,
    )
    if not getattr(tokenizer, "is_fast", False):
        raise RuntimeError("the observer model must provide a fast tokenizer")
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
        attn_implementation=attn_implementation,
        local_files_only=True,
    )
    model.to(device)
    model.eval()
    return model, tokenizer


def _safe_sample_name(response_id: Any) -> str:
    value = str(response_id)
    safe = "".join(
        character if character.isalnum() or character in "-_" else "_"
        for character in value
    )
    return safe or "unknown"


def build_extraction_spec(
    args: argparse.Namespace,
    model: torch.nn.Module,
    tokenizer: Any,
    dtype: torch.dtype,
) -> dict[str, Any]:
    """Build a content-addressed contract for every artifact in one split."""

    model_path = Path(args.model_path).resolve()
    dataset_dir = Path(args.dataset_dir).resolve()
    model_root_files = sorted(path for path in model_path.iterdir() if path.is_file())
    model_files = {path.name: _sha256_file(path) for path in model_root_files}
    weight_paths = [
        path
        for path in model_root_files
        if path.suffix == ".safetensors"
        or (path.name.startswith("pytorch_model") and path.suffix == ".bin")
    ]
    if not weight_paths:
        raise FileNotFoundError(
            f"no *.safetensors or pytorch_model*.bin weights found in {model_path}"
        )
    dataset_files = {
        name: _sha256_file(dataset_dir / name)
        for name in ("source_info.jsonl", "response.jsonl")
    }
    config = getattr(model, "config", None)
    return {
        "builder_schema": BUILDER_SCHEMA,
        "builder_sha256": _sha256_file(Path(__file__)),
        "git_commit": _git_revision(Path(__file__).resolve().parent),
        "input_policy": INPUT_POLICY,
        "construction_policy": CONSTRUCTION_POLICY,
        "quality_policy": QUALITY_POLICY,
        "label_policy": LABEL_POLICY,
        "system_prompt": ORIGINAL_SYSTEM_PROMPT,
        "tokenization_policy": "render_full_chat_then_tokenize_full_response",
        "truncation": False,
        "all_layers": True,
        "all_heads": True,
        "head_aggregation": "none",
        "top_k": None,
        "tau_rule": "strict_greater_than",
        "tau": float(args.tau),
        "attention_source": (
            "sparse_response_attention_cache"
            if getattr(args, "attention_cache_dir", None) is not None
            else "direct_model_forward"
        ),
        "attention_cache_dtype": (
            getattr(args, "attention_cache_dtype", "float16")
            if getattr(args, "attention_cache_dir", None) is not None
            else None
        ),
        "attention_cache_floor": (
            float(
                getattr(args, "attention_cache_floor", None)
                if getattr(args, "attention_cache_floor", None) is not None
                else args.tau
            )
            if getattr(args, "attention_cache_dir", None) is not None
            else None
        ),
        "dataset_dir": str(dataset_dir),
        "dataset_files_sha256": dataset_files,
        "model_path": str(model_path),
        "model_files_sha256": model_files,
        "model_class": (f"{model.__class__.__module__}.{model.__class__.__qualname__}"),
        "tokenizer_class": (
            f"{tokenizer.__class__.__module__}." f"{tokenizer.__class__.__qualname__}"
        ),
        "transformers_version": importlib.metadata.version("transformers"),
        "tokenizers_version": importlib.metadata.version("tokenizers"),
        "num_hidden_layers": int(config.num_hidden_layers),
        "num_attention_heads": int(config.num_attention_heads),
        "max_position_embeddings": int(config.max_position_embeddings),
        "split": args.split,
        "generator_model": args.generator_model,
        "task_type": args.task_type,
        "dtype": str(dtype),
        "attn_implementation": args.attn_implementation,
        "torch_version": torch.__version__,
    }


def build_attention_cache_spec(
    extraction_spec: dict[str, Any],
    cache_dtype: torch.dtype,
    attention_floor: float,
) -> dict[str, Any]:
    """Fingerprint model replay independently of downstream graph rules."""

    replay_keys = (
        "input_policy",
        "quality_policy",
        "label_policy",
        "system_prompt",
        "tokenization_policy",
        "truncation",
        "all_layers",
        "all_heads",
        "dataset_dir",
        "dataset_files_sha256",
        "model_path",
        "model_files_sha256",
        "model_class",
        "tokenizer_class",
        "transformers_version",
        "tokenizers_version",
        "num_hidden_layers",
        "num_attention_heads",
        "max_position_embeddings",
        "split",
        "generator_model",
        "task_type",
        "dtype",
        "attn_implementation",
        "torch_version",
    )
    return {
        "attention_cache_schema": ATTENTION_CACHE_SCHEMA,
        "cache_dtype": str(cache_dtype),
        "attention_floor": float(attention_floor),
        **{key: extraction_spec[key] for key in replay_keys},
    }


def _complete_graph_metadata(
    graph: dict[str, Any],
    sample: dict[str, Any],
    *,
    response_idx: int,
    token_labels: torch.Tensor,
    input_length: int,
    tau: float,
    extraction_fingerprint: str,
    attention_cache_fingerprint: str | None,
    attention_cache_sha256: str | None,
) -> dict[str, Any]:
    graph.update(
        {
            "source_id": str(sample["source_id"]),
            "response_id": str(sample["id"]),
            "split": str(sample["split"]),
            "task_type": str(sample["task_type"]),
            "generator_model": str(sample["model"]),
            "quality": sample.get("quality"),
            "response_label": float(token_labels[response_idx:].any().item()),
            "extraction_fingerprint": extraction_fingerprint,
            "attention_cache_fingerprint": attention_cache_fingerprint,
            "attention_cache_sha256": attention_cache_sha256,
            "builder_schema": BUILDER_SCHEMA,
            "input_policy": INPUT_POLICY,
            "construction_policy": CONSTRUCTION_POLICY,
            "quality_policy": QUALITY_POLICY,
            "label_policy": LABEL_POLICY,
            "was_truncated": False,
            "input_length": input_length,
            "original_input_length": input_length,
            "prompt_token_count": response_idx,
            "response_token_count": input_length - response_idx,
            "tau": float(tau),
        }
    )
    return graph


def _attention_cache_payload(
    compact_attention: dict[str, Any],
    sample: dict[str, Any],
    *,
    input_ids: torch.Tensor,
    response_idx: int,
    token_labels: torch.Tensor,
    attention_cache_fingerprint: str,
    cache_dtype: torch.dtype,
) -> dict[str, Any]:
    diagonal = compact_attention["attention_diagonal"]
    return {
        "attention_cache_schema": ATTENTION_CACHE_SCHEMA,
        "attention_cache_fingerprint": attention_cache_fingerprint,
        "cache_dtype": str(cache_dtype),
        "source_id": str(sample["source_id"]),
        "response_id": str(sample["id"]),
        "split": str(sample["split"]),
        "task_type": str(sample["task_type"]),
        "generator_model": str(sample["model"]),
        "quality": sample.get("quality"),
        "input_policy": INPUT_POLICY,
        "was_truncated": False,
        "token_ids": input_ids.detach().cpu().to(torch.long),
        "y_token": token_labels.detach().cpu().to(torch.float32),
        "response_idx": int(response_idx),
        "num_attention_layers": int(diagonal.size(0)),
        "num_attention_heads": int(diagonal.size(1)),
        "attention_diagonal": diagonal,
        "response_row_ptr": compact_attention["response_row_ptr"],
        "response_column_indices": compact_attention["response_column_indices"],
        "response_values": compact_attention["response_values"],
        "attention_floor": float(compact_attention["attention_floor"]),
    }


def validate_attention_cache(
    cache: dict[str, Any],
    *,
    expected_fingerprint: str,
    expected_cache_dtype: torch.dtype,
    sample: dict[str, Any],
    input_ids: torch.Tensor,
    response_idx: int,
    token_labels: torch.Tensor,
    expected_layers: int,
    expected_heads: int,
    expected_attention_floor: float,
) -> None:
    """Fail closed if a cached replay tensor is stale or misaligned."""

    required = {
        "attention_cache_schema",
        "attention_cache_fingerprint",
        "cache_dtype",
        "source_id",
        "response_id",
        "split",
        "task_type",
        "generator_model",
        "quality",
        "input_policy",
        "was_truncated",
        "token_ids",
        "y_token",
        "response_idx",
        "num_attention_layers",
        "num_attention_heads",
        "attention_diagonal",
        "response_row_ptr",
        "response_column_indices",
        "response_values",
        "attention_floor",
    }
    missing = sorted(required - cache.keys())
    if missing:
        raise ArtifactValidationError(
            "attention cache is missing fields: " + ", ".join(missing)
        )
    if cache["attention_cache_schema"] != ATTENTION_CACHE_SCHEMA:
        raise ArtifactValidationError("attention cache schema mismatch")
    if cache["attention_cache_fingerprint"] != expected_fingerprint:
        raise ArtifactValidationError("attention cache fingerprint mismatch")
    if str(cache["cache_dtype"]) != str(expected_cache_dtype):
        raise ArtifactValidationError("attention cache configured dtype mismatch")
    if str(cache["response_id"]) != str(sample["id"]):
        raise ArtifactValidationError("attention cache response_id mismatch")
    if str(cache["source_id"]) != str(sample["source_id"]):
        raise ArtifactValidationError("attention cache source_id mismatch")
    if str(cache["split"]) != str(sample["split"]):
        raise ArtifactValidationError("attention cache split mismatch")
    if str(cache["generator_model"]) != str(sample["model"]):
        raise ArtifactValidationError("attention cache generator_model mismatch")
    if str(cache["task_type"]) != str(sample["task_type"]):
        raise ArtifactValidationError("attention cache task_type mismatch")
    if cache["quality"] != sample.get("quality"):
        raise ArtifactValidationError("attention cache quality mismatch")
    if cache["input_policy"] != INPUT_POLICY or bool(cache["was_truncated"]):
        raise ArtifactValidationError("attention cache violates full-context policy")
    cached_token_ids = torch.as_tensor(cache["token_ids"]).flatten().to(torch.long)
    cached_labels = torch.as_tensor(cache["y_token"]).flatten().to(torch.float32)
    if not torch.equal(cached_token_ids, input_ids.detach().cpu().to(torch.long)):
        raise ArtifactValidationError("attention cache token ids are stale")
    if not torch.equal(
        cached_labels,
        token_labels.detach().cpu().to(torch.float32),
    ):
        raise ArtifactValidationError("attention cache token labels are stale")
    if int(cache["response_idx"]) != int(response_idx):
        raise ArtifactValidationError("attention cache response_idx mismatch")
    if int(cache["num_attention_layers"]) != expected_layers:
        raise ArtifactValidationError("attention cache layer count mismatch")
    if int(cache["num_attention_heads"]) != expected_heads:
        raise ArtifactValidationError("attention cache head count mismatch")
    if float(cache["attention_floor"]) != float(expected_attention_floor):
        raise ArtifactValidationError("attention cache floor mismatch")

    num_tokens = int(input_ids.numel())
    response_tokens = num_tokens - int(response_idx)
    diagonal = torch.as_tensor(cache["attention_diagonal"])
    row_ptr = torch.as_tensor(cache["response_row_ptr"]).flatten()
    column_indices = torch.as_tensor(cache["response_column_indices"]).flatten()
    values = torch.as_tensor(cache["response_values"]).flatten()
    if tuple(diagonal.shape) != (
        expected_layers,
        expected_heads,
        num_tokens,
    ):
        raise ArtifactValidationError("attention cache diagonal shape mismatch")
    expected_rows = expected_layers * expected_heads * response_tokens
    if row_ptr.numel() != expected_rows + 1:
        raise ArtifactValidationError("attention cache CSR row count mismatch")
    if (
        int(row_ptr[0].item()) != 0
        or bool((row_ptr[1:] < row_ptr[:-1]).any().item())
        or int(row_ptr[-1].item()) != values.numel()
    ):
        raise ArtifactValidationError("attention cache CSR row pointers are invalid")
    if column_indices.numel() != values.numel():
        raise ArtifactValidationError("attention cache CSR arrays do not align")
    if column_indices.numel() and (
        int(column_indices.min().item()) < 0
        or int(column_indices.max().item()) >= num_tokens
    ):
        raise ArtifactValidationError("attention cache column index is invalid")
    if str(diagonal.dtype) != str(cache["cache_dtype"]) or str(values.dtype) != str(
        cache["cache_dtype"]
    ):
        raise ArtifactValidationError("attention cache tensor dtype mismatch")
    if values.dtype not in {torch.float16, torch.bfloat16, torch.float32}:
        raise ArtifactValidationError("attention cache tensor dtype mismatch")
    if not torch.isfinite(diagonal).all() or not torch.isfinite(values).all():
        raise ArtifactValidationError("attention cache contains non-finite values")
    if bool(((diagonal < 0.0) | (diagonal > 1.0)).any().item()) or bool(
        ((values < 0.0) | (values > 1.0)).any().item()
    ):
        raise ArtifactValidationError("attention cache values are outside [0, 1] range")

    quantized_floor = torch.tensor(
        float(cache["attention_floor"]),
        dtype=values.dtype,
        device=values.device,
    )
    if values.numel() and bool((values < quantized_floor).any().item()):
        raise ArtifactValidationError(
            "attention cache contains a value below the quantized attention floor"
        )

    row_counts = (row_ptr[1:] - row_ptr[:-1]).to(torch.int64)
    row_indices = torch.repeat_interleave(
        torch.arange(expected_rows, device=values.device),
        row_counts.to(device=values.device),
    )
    cached_columns = column_indices.to(device=values.device, dtype=torch.int64)
    centers = int(response_idx) + row_indices.remainder(response_tokens)
    if cached_columns.numel() and bool((cached_columns >= centers).any().item()):
        raise ArtifactValidationError("attention cache columns violate causal ordering")
    same_row = row_indices[1:] == row_indices[:-1]
    if bool((same_row & (cached_columns[1:] <= cached_columns[:-1])).any().item()):
        raise ArtifactValidationError(
            "attention cache columns must be unique and sorted within each row"
        )
    retained_mass = torch.zeros(
        expected_rows,
        dtype=torch.float64,
        device=values.device,
    )
    retained_mass.scatter_add_(0, row_indices, values.to(torch.float64))
    response_diagonal = (
        diagonal[:, :, int(response_idx) :]
        .reshape(-1)
        .to(device=values.device, dtype=torch.float64)
    )
    rounding_tolerance = attention_mass_rounding_tolerance(
        row_counts.to(device=values.device),
        storage_dtype=values.dtype,
    )
    total_mass = retained_mass + response_diagonal
    violations = total_mass > 1.0 + rounding_tolerance
    if bool(violations.any().item()):
        excess = total_mass - 1.0 - rounding_tolerance
        worst_row = int(torch.argmax(excess).item())
        raise ArtifactValidationError(
            "attention cache retained row mass plus diagonal exceeds one beyond "
            "supported rounding; "
            f"row={worst_row}, total_mass={float(total_mass[worst_row]):.9g}, "
            f"allowed_excess={float(rounding_tolerance[worst_row]):.9g}, "
            f"storage_dtype={values.dtype}"
        )


def _load_validated_attention_cache(
    attention_cache_path: Path,
    *,
    expected_fingerprint: str,
    expected_cache_dtype: torch.dtype,
    sample: dict[str, Any],
    input_ids: torch.Tensor,
    response_idx: int,
    token_labels: torch.Tensor,
    expected_layers: int,
    expected_heads: int,
    expected_attention_floor: float,
) -> tuple[dict[str, Any], str]:
    """Load one persisted cache and return its validated content and file hash."""

    if not attention_cache_path.is_file():
        raise ArtifactValidationError(
            f"expected attention cache is missing: {attention_cache_path}"
        )
    sha256_before_load = _sha256_file(attention_cache_path)
    cache = torch.load(
        attention_cache_path,
        map_location="cpu",
        weights_only=True,
    )
    if not isinstance(cache, dict):
        raise ArtifactValidationError(
            f"{attention_cache_path} is not an attention cache dictionary"
        )
    validate_attention_cache(
        cache,
        expected_fingerprint=expected_fingerprint,
        expected_cache_dtype=expected_cache_dtype,
        sample=sample,
        input_ids=input_ids,
        response_idx=response_idx,
        token_labels=token_labels,
        expected_layers=expected_layers,
        expected_heads=expected_heads,
        expected_attention_floor=expected_attention_floor,
    )
    sha256_after_validation = _sha256_file(attention_cache_path)
    if sha256_before_load != sha256_after_validation:
        raise ArtifactValidationError(
            "attention cache changed while it was being validated"
        )
    return cache, sha256_after_validation


def hypergraph_from_attention_cache(
    cache: dict[str, Any],
    *,
    tau: float,
) -> dict[str, Any]:
    """Rebuild the original hypergraph without another model forward."""

    attention_floor = float(cache["attention_floor"])
    if tau < attention_floor:
        raise ArtifactValidationError(
            f"requested tau={tau} is below cached attention floor "
            f"{attention_floor}; create a lower-floor cache with teacher forcing"
        )
    collector = OriginalHypergraphCollector(
        response_idx=int(cache["response_idx"]),
        token_ids=torch.as_tensor(cache["token_ids"]),
        y_token=torch.as_tensor(cache["y_token"]),
        num_layers=int(cache["num_attention_layers"]),
        heads_per_layer=int(cache["num_attention_heads"]),
        tau=tau,
    )
    diagonal = torch.as_tensor(cache["attention_diagonal"])
    row_ptr = torch.as_tensor(cache["response_row_ptr"]).to(torch.int64)
    column_indices = torch.as_tensor(cache["response_column_indices"])
    values = torch.as_tensor(cache["response_values"])
    rows_per_layer = int(cache["num_attention_heads"]) * (
        diagonal.size(2) - int(cache["response_idx"])
    )
    for layer_index in range(int(cache["num_attention_layers"])):
        row_start = layer_index * rows_per_layer
        row_end = row_start + rows_per_layer
        value_start = int(row_ptr[row_start].item())
        value_end = int(row_ptr[row_end].item())
        layer_row_ptr = row_ptr[row_start : row_end + 1] - value_start
        collector.consume_sparse_layer(
            layer_index,
            diagonal[layer_index],
            layer_row_ptr,
            column_indices[value_start:value_end],
            values[value_start:value_end],
        )
    return collector.finalize()


def _validate_graph_matches_attention_cache(
    graph: dict[str, Any],
    cache: dict[str, Any],
    *,
    tau: float,
) -> None:
    """Require an existing graph to equal an exact replay of its cache."""

    replay = hypergraph_from_attention_cache(cache, tau=tau)
    replay_fields = (
        "response_idx",
        "token_ids",
        "x",
        "he_incidence_index",
        "he_attr",
        "he_mark",
        "he_member_counts",
        "y_token",
        "num_attention_layers",
        "num_attention_heads",
        "num_flattened_attention_heads",
    )
    for field in replay_fields:
        actual = graph.get(field)
        expected = replay[field]
        if torch.is_tensor(expected):
            matches = (
                torch.is_tensor(actual)
                and actual.dtype == expected.dtype
                and actual.device.type == expected.device.type
                and torch.equal(actual, expected)
            )
        else:
            matches = actual == expected
        if not matches:
            raise ArtifactValidationError(
                f"graph field {field} does not match attention cache replay"
            )


def build_sample_hypergraph(
    model: torch.nn.Module,
    tokenizer: Any,
    sample: dict[str, Any],
    *,
    device: torch.device,
    tau: float,
    extraction_fingerprint: str,
    pretokenized: tuple[torch.Tensor, int, torch.Tensor] | None = None,
) -> dict[str, Any]:
    input_ids, response_idx, token_labels = (
        pretokenized
        if pretokenized is not None
        else tokenize_ragtruth_sample(tokenizer, sample)
    )
    validate_context_length(model, input_ids.numel())
    model_input = input_ids.unsqueeze(0).to(device)
    attention_mask = torch.ones_like(model_input)
    graph = extract_original_hypergraph(
        model,
        input_ids=model_input,
        attention_mask=attention_mask,
        response_idx=response_idx,
        token_ids=input_ids,
        y_token=token_labels,
        tau=tau,
    )
    input_length = int(input_ids.numel())
    return _complete_graph_metadata(
        graph,
        sample,
        response_idx=response_idx,
        token_labels=token_labels,
        input_length=input_length,
        tau=tau,
        extraction_fingerprint=extraction_fingerprint,
        attention_cache_fingerprint=None,
        attention_cache_sha256=None,
    )


def build_sample_hypergraph_with_attention_cache(
    model: torch.nn.Module,
    tokenizer: Any,
    sample: dict[str, Any],
    *,
    device: torch.device,
    tau: float,
    extraction_fingerprint: str,
    attention_cache_path: Path,
    attention_cache_fingerprint: str,
    attention_cache_dtype: torch.dtype,
    attention_cache_floor: float,
    expected_layers: int,
    expected_heads: int,
    pretokenized: tuple[torch.Tensor, int, torch.Tensor] | None = None,
) -> tuple[dict[str, Any], bool, str]:
    """Load cached attention or create it once, then build the hypergraph."""

    input_ids, response_idx, token_labels = (
        pretokenized
        if pretokenized is not None
        else tokenize_ragtruth_sample(tokenizer, sample)
    )
    validate_context_length(model, input_ids.numel())
    cache_hit = attention_cache_path.is_file()
    if cache_hit:
        cache, attention_cache_sha256 = _load_validated_attention_cache(
            attention_cache_path,
            expected_fingerprint=attention_cache_fingerprint,
            expected_cache_dtype=attention_cache_dtype,
            sample=sample,
            input_ids=input_ids,
            response_idx=response_idx,
            token_labels=token_labels,
            expected_layers=expected_layers,
            expected_heads=expected_heads,
            expected_attention_floor=attention_cache_floor,
        )
        graph = hypergraph_from_attention_cache(cache, tau=tau)
    else:
        model_input = input_ids.unsqueeze(0).to(device)
        attention_mask = torch.ones_like(model_input)
        compact_attention = extract_original_hypergraph(
            model,
            input_ids=model_input,
            attention_mask=attention_mask,
            response_idx=response_idx,
            token_ids=input_ids,
            y_token=token_labels,
            tau=tau,
            attention_cache_dtype=attention_cache_dtype,
            attention_cache_floor=attention_cache_floor,
        )
        cache = _attention_cache_payload(
            compact_attention,
            sample,
            input_ids=input_ids,
            response_idx=response_idx,
            token_labels=token_labels,
            attention_cache_fingerprint=attention_cache_fingerprint,
            cache_dtype=attention_cache_dtype,
        )
        validate_attention_cache(
            cache,
            expected_fingerprint=attention_cache_fingerprint,
            expected_cache_dtype=attention_cache_dtype,
            sample=sample,
            input_ids=input_ids,
            response_idx=response_idx,
            token_labels=token_labels,
            expected_layers=expected_layers,
            expected_heads=expected_heads,
            expected_attention_floor=attention_cache_floor,
        )
        saved_cache_sha256 = _atomic_torch_save(cache, attention_cache_path)
        persisted_cache, attention_cache_sha256 = _load_validated_attention_cache(
            attention_cache_path,
            expected_fingerprint=attention_cache_fingerprint,
            expected_cache_dtype=attention_cache_dtype,
            sample=sample,
            input_ids=input_ids,
            response_idx=response_idx,
            token_labels=token_labels,
            expected_layers=expected_layers,
            expected_heads=expected_heads,
            expected_attention_floor=attention_cache_floor,
        )
        if saved_cache_sha256 != attention_cache_sha256:
            raise ArtifactValidationError("attention cache changed after atomic save")
        # Build from the persisted representation on the first run too, so
        # every later offline rebuild is byte-for-byte governed by one cache.
        graph = hypergraph_from_attention_cache(persisted_cache, tau=tau)

    input_length = int(input_ids.numel())
    return (
        _complete_graph_metadata(
            graph,
            sample,
            response_idx=response_idx,
            token_labels=token_labels,
            input_length=input_length,
            tau=tau,
            extraction_fingerprint=extraction_fingerprint,
            attention_cache_fingerprint=attention_cache_fingerprint,
            attention_cache_sha256=attention_cache_sha256,
        ),
        cache_hit,
        attention_cache_sha256,
    )


def main() -> None:
    args = _parse_args()
    if args.tau <= 0:
        raise ValueError("tau must be positive")
    requested_cache_floor = getattr(args, "attention_cache_floor", None)
    if requested_cache_floor is not None:
        if requested_cache_floor <= 0:
            raise ValueError("attention-cache-floor must be positive")
        if args.tau < requested_cache_floor:
            raise ValueError(
                "tau must be greater than or equal to attention-cache-floor"
            )
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")

    samples = load_ragtruth_samples(
        args.dataset_dir,
        split=args.split,
        generator_model=args.generator_model,
        task_type=args.task_type,
    )
    if not samples:
        raise RuntimeError(
            "no RAGTruth responses matched the requested split, generator, and task"
        )
    raw_source_records = len(_read_jsonl(args.dataset_dir / "source_info.jsonl"))
    raw_response_records = len(_read_jsonl(args.dataset_dir / "response.jsonl"))

    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    expected_names = [
        f"hypergraph_{_safe_sample_name(sample['id'])}.pt" for sample in samples
    ]
    if len(expected_names) != len(set(expected_names)):
        raise RuntimeError("RAGTruth response ids collide after filename sanitization")
    existing_paths = sorted(output_dir.glob("*.pt"))
    if existing_paths and not args.resume_existing:
        raise RuntimeError(
            f"fresh extraction requires an empty output directory, but found "
            f"{len(existing_paths)} .pt files in {output_dir}; use a new "
            "EXTRACTION_TAG or explicitly pass --resume-existing"
        )

    dtype = _resolve_dtype(args.dtype, device)
    model, tokenizer = _load_observer(
        args.model_path,
        device,
        dtype,
        args.attn_implementation,
    )
    try:
        from tqdm import tqdm
    except ImportError as error:
        raise RuntimeError(
            "tqdm is required; install requirements-ragtruth.txt"
        ) from error

    extraction_spec = build_extraction_spec(args, model, tokenizer, dtype)
    extraction_fingerprint = _fingerprint(extraction_spec)
    expected_layers = int(extraction_spec["num_hidden_layers"])
    expected_heads = int(extraction_spec["num_attention_heads"])
    attention_cache_dir = (
        Path(args.attention_cache_dir).resolve()
        if getattr(args, "attention_cache_dir", None) is not None
        else None
    )
    attention_cache_dtype = _resolve_attention_cache_dtype(
        getattr(args, "attention_cache_dtype", "float16")
    )
    attention_cache_floor = (
        float(requested_cache_floor)
        if requested_cache_floor is not None
        else float(args.tau)
    )
    attention_cache_spec = build_attention_cache_spec(
        extraction_spec,
        attention_cache_dtype,
        attention_cache_floor,
    )
    attention_cache_fingerprint = _fingerprint(attention_cache_spec)
    attention_manifest_path: Path | None = None
    expected_cache_names = [
        f"attention_{_safe_sample_name(sample['id'])}.pt" for sample in samples
    ]
    if attention_cache_dir is not None:
        attention_cache_dir.mkdir(parents=True, exist_ok=True)
        attention_manifest_path = attention_cache_dir / "manifest.json"
        _atomic_json_dump(
            {
                "state": "in_progress",
                "attention_cache_dir": str(attention_cache_dir),
                "attention_cache_fingerprint": attention_cache_fingerprint,
                "attention_cache_spec": attention_cache_spec,
                "matched_samples": len(samples),
                "expected_files": expected_cache_names,
                "saved": 0,
                "reused": 0,
            },
            attention_manifest_path,
        )
    manifest_path = output_dir / "manifest.json"
    manifest: dict[str, Any] = {
        "state": "in_progress",
        "output_dir": str(output_dir),
        "extraction_fingerprint": extraction_fingerprint,
        "extraction_spec": extraction_spec,
        "matched_samples": len(samples),
        "raw_source_records": raw_source_records,
        "raw_response_records": raw_response_records,
        "response_ids": [str(sample["id"]) for sample in samples],
        "expected_files": expected_names,
        "saved": 0,
        "resumed_valid": 0,
        "attention_cache_dir": (
            str(attention_cache_dir) if attention_cache_dir is not None else None
        ),
        "attention_cache_fingerprint": (
            attention_cache_fingerprint if attention_cache_dir is not None else None
        ),
        "attention_cache_saved": 0,
        "attention_cache_reused": 0,
        "failed": 0,
    }
    _atomic_json_dump(manifest, manifest_path)
    print(
        json.dumps(
            {
                "state": manifest["state"],
                "output_dir": manifest["output_dir"],
                "extraction_fingerprint": extraction_fingerprint,
                "matched_samples": len(samples),
                "raw_source_records": raw_source_records,
                "raw_response_records": raw_response_records,
                "input_policy": INPUT_POLICY,
                "construction_policy": CONSTRUCTION_POLICY,
                "num_attention_layers": expected_layers,
                "num_attention_heads": expected_heads,
                "flattened_attention_heads": expected_layers * expected_heads,
                "attention_cache_dir": (
                    str(attention_cache_dir)
                    if attention_cache_dir is not None
                    else None
                ),
            },
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )

    saved = 0
    resumed = 0
    cache_saved = 0
    cache_reused = 0
    cache_hashes_seen: dict[str, str] = {}
    active_response_id = ""
    try:
        for sample in tqdm(samples, desc=f"RAGTruth {args.split}"):
            active_response_id = str(sample["id"])
            sample_name = _safe_sample_name(active_response_id)
            output_path = output_dir / f"hypergraph_{sample_name}.pt"
            attention_cache_path = (
                attention_cache_dir / f"attention_{sample_name}.pt"
                if attention_cache_dir is not None
                else None
            )
            (
                expected_token_ids,
                expected_response_idx,
                expected_y_token,
            ) = tokenize_ragtruth_sample(
                tokenizer,
                sample,
            )
            validate_context_length(model, expected_token_ids.numel())
            if output_path.exists():
                graph = torch.load(
                    output_path,
                    map_location="cpu",
                    weights_only=True,
                )
                if not isinstance(graph, dict):
                    raise ArtifactValidationError(
                        f"{output_path} is not a hypergraph dictionary"
                    )
                cache: dict[str, Any] | None = None
                if attention_cache_path is None:
                    expected_cache_binding = None
                else:
                    cache, cache_sha256 = _load_validated_attention_cache(
                        attention_cache_path,
                        expected_fingerprint=attention_cache_fingerprint,
                        expected_cache_dtype=attention_cache_dtype,
                        sample=sample,
                        input_ids=expected_token_ids,
                        response_idx=expected_response_idx,
                        token_labels=expected_y_token,
                        expected_layers=expected_layers,
                        expected_heads=expected_heads,
                        expected_attention_floor=attention_cache_floor,
                    )
                    expected_cache_binding = (
                        attention_cache_fingerprint,
                        cache_sha256,
                    )
                validate_graph_artifact(
                    graph,
                    expected_fingerprint=extraction_fingerprint,
                    expected_response_id=active_response_id,
                    expected_layers=expected_layers,
                    expected_heads=expected_heads,
                    expected_token_ids=expected_token_ids,
                    expected_y_token=expected_y_token,
                    expected_response_idx=expected_response_idx,
                    expected_source_id=str(sample["source_id"]),
                    expected_split=str(sample["split"]),
                    expected_task_type=str(sample["task_type"]),
                    expected_generator_model=str(sample["model"]),
                    expected_tau=args.tau,
                    expected_attention_cache_binding=expected_cache_binding,
                )
                if cache is not None:
                    _validate_graph_matches_attention_cache(
                        graph,
                        cache,
                        tau=args.tau,
                    )
                    cache_hashes_seen[attention_cache_path.name] = cache_sha256
                    cache_reused += 1
                resumed += 1
                continue

            if attention_cache_dir is None:
                graph = build_sample_hypergraph(
                    model,
                    tokenizer,
                    sample,
                    device=device,
                    tau=args.tau,
                    extraction_fingerprint=extraction_fingerprint,
                    pretokenized=(
                        expected_token_ids,
                        expected_response_idx,
                        expected_y_token,
                    ),
                )
                expected_cache_binding = None
            else:
                graph, cache_hit, cache_sha256 = (
                    build_sample_hypergraph_with_attention_cache(
                        model,
                        tokenizer,
                        sample,
                        device=device,
                        tau=args.tau,
                        extraction_fingerprint=extraction_fingerprint,
                        attention_cache_path=attention_cache_path,
                        attention_cache_fingerprint=attention_cache_fingerprint,
                        attention_cache_dtype=attention_cache_dtype,
                        attention_cache_floor=attention_cache_floor,
                        expected_layers=expected_layers,
                        expected_heads=expected_heads,
                        pretokenized=(
                            expected_token_ids,
                            expected_response_idx,
                            expected_y_token,
                        ),
                    )
                )
                expected_cache_binding = (
                    attention_cache_fingerprint,
                    cache_sha256,
                )
                if cache_hit:
                    cache_reused += 1
                else:
                    cache_saved += 1
            validate_graph_artifact(
                graph,
                expected_fingerprint=extraction_fingerprint,
                expected_response_id=active_response_id,
                expected_layers=expected_layers,
                expected_heads=expected_heads,
                expected_token_ids=expected_token_ids,
                expected_y_token=expected_y_token,
                expected_response_idx=expected_response_idx,
                expected_source_id=str(sample["source_id"]),
                expected_split=str(sample["split"]),
                expected_task_type=str(sample["task_type"]),
                expected_generator_model=str(sample["model"]),
                expected_tau=args.tau,
                expected_attention_cache_binding=expected_cache_binding,
            )
            if attention_cache_path is not None:
                cache_hashes_seen[attention_cache_path.name] = cache_sha256
            _atomic_torch_save(graph, output_path)
            saved += 1
            manifest.update(
                {
                    "saved": saved,
                    "resumed_valid": resumed,
                    "attention_cache_saved": cache_saved,
                    "attention_cache_reused": cache_reused,
                }
            )
            _atomic_json_dump(manifest, manifest_path)
            if attention_manifest_path is not None:
                _atomic_json_dump(
                    {
                        "state": "in_progress",
                        "attention_cache_dir": str(attention_cache_dir),
                        "attention_cache_fingerprint": (attention_cache_fingerprint),
                        "attention_cache_spec": attention_cache_spec,
                        "matched_samples": len(samples),
                        "saved": cache_saved,
                        "reused": cache_reused,
                    },
                    attention_manifest_path,
                )
    except BaseException as error:
        manifest.update(
            {
                "state": "failed",
                "saved": saved,
                "resumed_valid": resumed,
                "attention_cache_saved": cache_saved,
                "attention_cache_reused": cache_reused,
                "failed": 1,
                "failed_response_id": active_response_id,
                "error": f"{type(error).__name__}: {error}",
            }
        )
        _atomic_json_dump(manifest, manifest_path)
        raise

    try:
        actual_names = {path.name for path in output_dir.glob("*.pt")}
        expected_name_set = set(expected_names)
        if actual_names != expected_name_set:
            missing = sorted(expected_name_set - actual_names)
            unexpected = sorted(actual_names - expected_name_set)
            raise ArtifactValidationError(
                f"artifact set mismatch; missing={missing}, unexpected={unexpected}"
            )
        if saved + resumed != len(samples):
            raise ArtifactValidationError(
                f"completed {saved + resumed}/{len(samples)} matched samples"
            )
        graph_hashes = {
            name: _sha256_file(output_dir / name) for name in sorted(actual_names)
        }
        cache_inventory: dict[str, Any] | None = None
        if attention_manifest_path is not None:
            cache_inventory = _validated_attention_cache_inventory(
                attention_cache_dir,
                expected_names=expected_cache_names,
            )
            if cache_inventory["cache_files_sha256"] != cache_hashes_seen:
                raise ArtifactValidationError(
                    "attention cache files changed after per-sample validation"
                )
        elif cache_hashes_seen:
            raise ArtifactValidationError(
                "direct extraction unexpectedly recorded attention cache hashes"
            )
        manifest.update(
            {
                "state": "complete",
                "saved": saved,
                "resumed_valid": resumed,
                "attention_cache_saved": cache_saved,
                "attention_cache_reused": cache_reused,
                "failed": 0,
                "graph_files": len(actual_names),
                "graph_files_sha256": graph_hashes,
                "attention_cache_files_sha256": (
                    dict(sorted(cache_hashes_seen.items()))
                    if cache_inventory is not None
                    else None
                ),
                "complete_no_truncation": True,
            }
        )
        manifest.pop("failed_response_id", None)
        manifest.pop("error", None)
        _atomic_json_dump(manifest, manifest_path)
        if attention_manifest_path is not None and cache_inventory is not None:
            _atomic_json_dump(
                {
                    "state": "complete",
                    "attention_cache_dir": str(attention_cache_dir),
                    "attention_cache_fingerprint": attention_cache_fingerprint,
                    "attention_cache_spec": attention_cache_spec,
                    "matched_samples": len(samples),
                    **cache_inventory,
                    "saved": cache_saved,
                    "reused": cache_reused,
                },
                attention_manifest_path,
            )
    except BaseException as error:
        manifest.update(
            {
                "state": "failed",
                "saved": saved,
                "resumed_valid": resumed,
                "attention_cache_saved": cache_saved,
                "attention_cache_reused": cache_reused,
                "failed": 1,
                "error": f"{type(error).__name__}: {error}",
            }
        )
        _atomic_json_dump(manifest, manifest_path)
        raise
    print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
