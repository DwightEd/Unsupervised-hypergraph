"""Extract response and token embeddings from a frozen hypergraph encoder."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .batch import collate_graphs
from .model import WeightedHypergraphEncoder
from .store import PreparedGraphStore


@dataclass(frozen=True)
class EmbeddingSet:
    partition: str
    response_ids: tuple[str, ...]
    response: torch.Tensor
    response_anchor: torch.Tensor
    token: torch.Tensor
    token_anchor: torch.Tensor
    token_ptr: torch.Tensor

    def __post_init__(self) -> None:
        samples = len(self.response_ids)
        if self.response.ndim != 2 or self.response.size(0) != samples:
            raise ValueError("response embeddings do not align with response ids")
        if self.response_anchor.shape != (samples,):
            raise ValueError("response anchors do not align")
        if self.token.ndim != 2 or self.token_anchor.shape != (self.token.size(0),):
            raise ValueError("token embeddings and anchors do not align")
        if self.token_ptr.shape != (samples + 1,):
            raise ValueError("token_ptr does not align with responses")
        if int(self.token_ptr[0]) != 0 or int(self.token_ptr[-1]) != self.token.size(0):
            raise ValueError("token_ptr boundaries are invalid")


def extract_embedding_set(
    model: WeightedHypergraphEncoder,
    store: PreparedGraphStore,
    *,
    partition: str,
    device: torch.device,
    batch_size: int,
    max_batch_incidences: int | None,
) -> EmbeddingSet:
    model.eval()
    model.to(device)
    response_ids: list[str] = []
    response_embeddings = []
    response_anchors = []
    token_embeddings = []
    token_anchors = []
    token_counts: list[int] = []
    with torch.no_grad():
        batches = store.iter_batches(
            partition,
            batch_size=batch_size,
            max_batch_incidences=max_batch_incidences,
            shuffle=False,
            seed=0,
        )
        for raw_graphs in batches:
            batch = collate_graphs(raw_graphs).to(device)
            encoded = model.encode(batch)
            response_ids.extend(batch.response_ids)
            response_embeddings.append(encoded.graph.detach().cpu())
            response_anchors.append(batch.response_self_reliance.detach().cpu())
            token_embeddings.append(encoded.response_token.detach().cpu())
            token_anchors.append(batch.token_self_reliance.detach().cpu())
            counts = torch.bincount(
                batch.node_graph[batch.response_mask],
                minlength=batch.num_graphs,
            )
            token_counts.extend(int(value) for value in counts.cpu())
    if not response_embeddings:
        raise RuntimeError(f"no embeddings extracted for {partition}")
    token_ptr = torch.cat(
        [
            torch.zeros(1, dtype=torch.long),
            torch.tensor(token_counts, dtype=torch.long).cumsum(0),
        ]
    )
    return EmbeddingSet(
        partition=partition,
        response_ids=tuple(response_ids),
        response=torch.cat(response_embeddings),
        response_anchor=torch.cat(response_anchors),
        token=torch.cat(token_embeddings),
        token_anchor=torch.cat(token_anchors),
        token_ptr=token_ptr,
    )


__all__ = ["EmbeddingSet", "extract_embedding_set"]
