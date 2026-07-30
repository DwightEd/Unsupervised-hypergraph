"""Build compact attention hypergraphs directly from the raw RAGTruth files."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch


class AttentionCaptureError(RuntimeError):
    """The observer configuration cannot return the requested attention."""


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
    requested_model = _normalized_name(generator_model)
    requested_task = task_type.casefold()
    requested_split = split.casefold()

    samples: list[dict[str, Any]] = []
    for response in response_records:
        if str(response.get("split", "")).casefold() != requested_split:
            continue
        if _normalized_name(str(response.get("model", ""))) != requested_model:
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
        (int(annotation["start"]), int(annotation["end"]))
        for annotation in annotations
        if not bool(annotation.get("implicit_true", False))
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


def truncate_prompt_response(
    prompt_ids: list[int],
    response_ids: list[int],
    response_labels: torch.Tensor,
    *,
    max_length: int,
) -> tuple[torch.Tensor, int, torch.Tensor]:
    """Keep a complete response and the most recent prompt tokens."""
    if max_length <= 1:
        raise ValueError("max_length must be greater than one")
    if len(response_ids) != response_labels.numel():
        raise ValueError("response labels must align with response token ids")
    if len(response_ids) >= max_length:
        raise ValueError("response is too long to retain prompt context")

    prompt_budget = max_length - len(response_ids)
    kept_prompt = prompt_ids[-prompt_budget:]
    input_ids = torch.tensor(kept_prompt + response_ids, dtype=torch.long)
    response_idx = len(kept_prompt)
    token_labels = torch.cat(
        [
            torch.zeros(response_idx, dtype=torch.float32),
            response_labels.to(torch.float32),
        ]
    )
    return input_ids, response_idx, token_labels


def _token_ids_list(values: Any) -> list[int]:
    if torch.is_tensor(values):
        return [int(value) for value in values.reshape(-1).tolist()]
    if values and isinstance(values[0], list):
        values = values[0]
    return [int(value) for value in values]


def tokenize_ragtruth_sample(
    tokenizer: Any,
    sample: dict[str, Any],
    *,
    max_length: int,
    system_prompt: str,
) -> tuple[torch.Tensor, int, torch.Tensor]:
    """Create an exact prompt/response boundary and aligned response labels."""
    messages: list[dict[str, str]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": str(sample["prompt"])})
    prompt_ids = _token_ids_list(
        tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
        )
    )
    response_encoding = tokenizer(
        str(sample["response"]),
        add_special_tokens=False,
        return_offsets_mapping=True,
    )
    if "offset_mapping" not in response_encoding:
        raise RuntimeError("a fast tokenizer with offset mappings is required")
    response_ids = _token_ids_list(response_encoding["input_ids"])
    offsets = [tuple(offset) for offset in response_encoding["offset_mapping"]]
    response_labels = labels_from_offsets(offsets, sample.get("labels", []))
    return truncate_prompt_response(
        prompt_ids,
        response_ids,
        response_labels,
        max_length=max_length,
    )


def extract_selected_layer_attention(
    model: torch.nn.Module,
    *,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    attention_layer: int,
) -> torch.Tensor:
    """Capture one self-attention module without retaining every layer's weights."""
    backbone = getattr(model, "model", None)
    layers = getattr(backbone, "layers", None)
    if layers is None:
        raise TypeError("model does not expose decoder layers at model.layers")
    layer_count = len(layers)
    resolved_layer = (
        attention_layer if attention_layer >= 0 else layer_count + attention_layer
    )
    if not 0 <= resolved_layer < layer_count:
        raise IndexError(
            f"attention layer {attention_layer} is outside {layer_count} layers"
        )

    selected_layer = layers[resolved_layer]
    selected_attention = getattr(selected_layer, "self_attn", None)
    if selected_attention is None:
        raise TypeError(
            f"decoder layer {resolved_layer} does not expose a self_attn module"
        )
    original_forward = selected_attention.forward
    had_instance_forward = "forward" in selected_attention.__dict__
    previous_instance_forward = selected_attention.__dict__.get("forward")
    captured: dict[str, torch.Tensor] = {}

    def forward_with_attention(*args: Any, **kwargs: Any) -> Any:
        kwargs["output_attentions"] = True
        outputs = original_forward(*args, **kwargs)
        if not isinstance(outputs, tuple) or len(outputs) < 2 or outputs[1] is None:
            raise AttentionCaptureError(
                "selected layer did not return attention; load the model with "
                "attn_implementation='eager'"
            )
        captured["attention"] = outputs[1]
        return outputs

    selected_attention.forward = forward_with_attention
    try:
        with torch.inference_mode():
            model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_attentions=False,
                use_cache=False,
            )
    finally:
        if had_instance_forward:
            selected_attention.forward = previous_instance_forward
        else:
            del selected_attention.forward

    if "attention" not in captured:
        raise AttentionCaptureError("selected layer attention was not captured")
    attention = captured["attention"]
    if attention.ndim != 4 or attention.size(0) != 1:
        raise AttentionCaptureError(
            "captured attention must have shape [1, heads, tokens, tokens]"
        )
    return attention[0].detach()


def attention_to_hypergraph(
    attention: torch.Tensor,
    *,
    response_idx: int,
    token_ids: torch.Tensor,
    y_token: torch.Tensor,
    tau: float = 0.05,
    top_k: int = 16,
    min_history_members: int = 1,
) -> dict[str, Any]:
    """Compact one layer of multi-head causal attention into a sparse hypergraph."""
    if attention.ndim != 3 or attention.size(1) != attention.size(2):
        raise ValueError("attention must have shape [heads, tokens, tokens]")
    num_heads, sequence_length, _ = attention.shape
    if token_ids.numel() != sequence_length or y_token.numel() != sequence_length:
        raise ValueError("token ids and labels must align with attention")
    if not 0 < response_idx < sequence_length:
        raise ValueError("response_idx must split prompt and response tokens")
    if top_k <= 0 or min_history_members <= 0:
        raise ValueError("top_k and min_history_members must be positive")
    if tau < 0:
        raise ValueError("tau must be non-negative")

    attention = attention.detach().to(dtype=torch.float32)
    diagonal = torch.arange(sequence_length, device=attention.device)
    node_features = attention[:, diagonal, diagonal].transpose(0, 1).contiguous().cpu()
    mean_attention = attention.mean(dim=0).cpu()

    incidence_nodes: list[torch.Tensor] = []
    incidence_edges: list[torch.Tensor] = []
    hyperedge_attributes: list[torch.Tensor] = []
    hyperedge_marks: list[torch.Tensor] = []
    member_counts: list[int] = []

    for center in range(response_idx, sequence_length):
        history_scores = mean_attention[center, :center]
        positive = torch.nonzero(history_scores > 0, as_tuple=False).flatten()
        if positive.numel() < min_history_members:
            continue

        candidates = torch.nonzero(history_scores > tau, as_tuple=False).flatten()
        if candidates.numel() < min_history_members:
            candidates = positive
        keep = min(top_k, candidates.numel())
        candidate_scores = history_scores[candidates]
        selected = candidates[torch.topk(candidate_scores, keep).indices]
        if selected.numel() < min_history_members:
            continue

        members = torch.unique(
            torch.cat([selected, selected.new_tensor([center])]),
            sorted=True,
        )
        edge_id = len(hyperedge_attributes)
        incidence_nodes.append(members)
        incidence_edges.append(
            torch.full((members.numel(),), edge_id, dtype=torch.long)
        )

        selected_scores = history_scores[selected]
        probability = selected_scores / selected_scores.sum().clamp_min(1e-12)
        if probability.numel() > 1:
            entropy = float(
                (
                    -(probability * probability.clamp_min(1e-12).log()).sum()
                    / torch.log(torch.tensor(float(probability.numel())))
                ).item()
            )
        else:
            entropy = 0.0
        hyperedge_attributes.append(
            torch.tensor(
                [
                    float(selected_scores.mean().item()),
                    float(selected_scores.max().item()),
                    entropy,
                ],
                dtype=torch.float32,
            )
        )
        crosses_prompt = bool((selected < response_idx).any())
        hyperedge_marks.append(
            torch.tensor(
                [1.0, 0.0] if crosses_prompt else [0.0, 1.0],
                dtype=torch.float32,
            )
        )
        member_counts.append(members.numel())

    if incidence_nodes:
        incidence_index = torch.stack(
            [torch.cat(incidence_nodes), torch.cat(incidence_edges)]
        )
        hyperedge_attr = torch.stack(hyperedge_attributes)
        hyperedge_mark = torch.stack(hyperedge_marks)
    else:
        incidence_index = torch.zeros((2, 0), dtype=torch.long)
        hyperedge_attr = torch.zeros((0, 3), dtype=torch.float32)
        hyperedge_mark = torch.zeros((0, 2), dtype=torch.float32)

    return {
        "response_idx": response_idx,
        "token_ids": token_ids.detach().cpu().to(torch.long),
        "x": node_features,
        "he_incidence_index": incidence_index,
        "he_attr": hyperedge_attr,
        "he_mark": hyperedge_mark,
        "he_member_counts": torch.tensor(member_counts, dtype=torch.float32),
        "y_token": y_token.detach().cpu().to(torch.float32),
        "num_attention_heads": num_heads,
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build compact attention hypergraphs from raw RAGTruth responses "
            "using a local observer LLM."
        )
    )
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "test"), required=True)
    parser.add_argument("--generator-model", default="llama-2-7b-chat")
    parser.add_argument(
        "--task-type",
        choices=("all", "QA", "Summary", "Data2txt"),
        default="all",
    )
    parser.add_argument("--attention-layer", type=int, default=14)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--tau", type=float, default=0.05)
    parser.add_argument("--top-k", type=int, default=16)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--attn-implementation",
        choices=("sdpa", "eager"),
        default="eager",
        help=(
            "Attention backend. Use eager when attention weights are required; "
            "SDPA support depends on the installed model implementation."
        ),
    )
    parser.add_argument(
        "--dtype",
        choices=("auto", "float16", "bfloat16", "float32"),
        default="auto",
    )
    parser.add_argument(
        "--system-prompt",
        default="You are a helpful assistant.",
    )
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--fail-fast", action="store_true")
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


def build_sample_hypergraph(
    model: torch.nn.Module,
    tokenizer: Any,
    sample: dict[str, Any],
    *,
    device: torch.device,
    max_length: int,
    system_prompt: str,
    attention_layer: int,
    tau: float,
    top_k: int,
) -> dict[str, Any]:
    input_ids, response_idx, token_labels = tokenize_ragtruth_sample(
        tokenizer,
        sample,
        max_length=max_length,
        system_prompt=system_prompt,
    )
    model_input = input_ids.unsqueeze(0).to(device)
    attention_mask = torch.ones_like(model_input)
    attention = extract_selected_layer_attention(
        model,
        input_ids=model_input,
        attention_mask=attention_mask,
        attention_layer=attention_layer,
    )
    graph = attention_to_hypergraph(
        attention,
        response_idx=response_idx,
        token_ids=input_ids,
        y_token=token_labels,
        tau=tau,
        top_k=top_k,
    )
    graph.update(
        {
            "source_id": str(sample["source_id"]),
            "response_id": str(sample["id"]),
            "split": str(sample["split"]),
            "task_type": str(sample["task_type"]),
            "generator_model": str(sample["model"]),
            "quality": sample.get("quality"),
            "attention_layer": attention_layer,
            "response_label": float(token_labels[response_idx:].any().item()),
        }
    )
    return graph


def main() -> None:
    args = _parse_args()
    if args.start_index < 0:
        raise ValueError("start-index must be non-negative")
    if args.max_samples is not None and args.max_samples <= 0:
        raise ValueError("max-samples must be positive")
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
    samples = samples[args.start_index :]
    if args.max_samples is not None:
        samples = samples[: args.max_samples]
    if not samples:
        raise RuntimeError("start-index is beyond the matched samples")

    args.output_dir.mkdir(parents=True, exist_ok=True)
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

    saved = 0
    skipped = 0
    failures: list[dict[str, str]] = []
    for sample in tqdm(samples, desc=f"RAGTruth {args.split}"):
        sample_name = _safe_sample_name(sample["id"])
        output_path = args.output_dir / f"hypergraph_{sample_name}.pt"
        if output_path.exists() and not args.overwrite:
            skipped += 1
            continue
        try:
            graph = build_sample_hypergraph(
                model,
                tokenizer,
                sample,
                device=device,
                max_length=args.max_length,
                system_prompt=args.system_prompt,
                attention_layer=args.attention_layer,
                tau=args.tau,
                top_k=args.top_k,
            )
            torch.save(graph, output_path)
            saved += 1
        except torch.cuda.OutOfMemoryError:
            raise
        except AttentionCaptureError:
            raise
        except (RuntimeError, ValueError, IndexError) as error:
            if args.fail_fast:
                raise
            failures.append({"response_id": str(sample["id"]), "error": str(error)})
            print(f"[skip {sample['id']}] {error}", file=sys.stderr)

    manifest = {
        "dataset_dir": str(args.dataset_dir),
        "model_path": str(args.model_path),
        "split": args.split,
        "generator_model": args.generator_model,
        "task_type": args.task_type,
        "attention_layer": args.attention_layer,
        "max_length": args.max_length,
        "tau": args.tau,
        "top_k": args.top_k,
        "dtype": str(dtype),
        "attn_implementation": args.attn_implementation,
        "matched_samples": len(samples),
        "saved": saved,
        "skipped_existing": skipped,
        "failed": len(failures),
    }
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    with (args.output_dir / "failures.jsonl").open(
        "w",
        encoding="utf-8",
    ) as handle:
        for failure in failures:
            handle.write(json.dumps(failure, ensure_ascii=False) + "\n")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    if saved == 0 and skipped == 0:
        raise RuntimeError("no hypergraphs were produced; inspect failures.jsonl")


if __name__ == "__main__":
    main()
