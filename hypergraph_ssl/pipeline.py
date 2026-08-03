"""Compose frozen embeddings, free-proportion mixtures, and predictions."""

from __future__ import annotations

from typing import Any

import numpy as np

from .embedding import EmbeddingSet
from .mixture import (
    OrientedDiagonalGMM,
    fit_oriented_diagonal_gmm,
    score_oriented_diagonal_gmm,
    scores_to_segments,
)


MIXTURE_SCHEMA = "hypergraph-ssl-behavior-mixture-v1"


def fit_mixture_bundle(
    embeddings: EmbeddingSet,
    *,
    seed: int,
    n_init: int = 10,
    reg_covar: float = 1e-5,
    max_fit_tokens: int | None = 200_000,
) -> dict[str, Any]:
    if embeddings.partition != "train":
        raise ValueError("behavior mixtures must be fitted on the train partition")
    token_values = embeddings.token.numpy()
    token_anchors = embeddings.token_anchor.numpy()
    if max_fit_tokens is not None:
        if max_fit_tokens < 2:
            raise ValueError("max_fit_tokens must be at least two")
        if token_values.shape[0] > max_fit_tokens:
            indices = np.random.default_rng(seed).choice(
                token_values.shape[0],
                size=max_fit_tokens,
                replace=False,
            )
            token_values = token_values[indices]
            token_anchors = token_anchors[indices]
    response_model = fit_oriented_diagonal_gmm(
        embeddings.response.numpy(),
        embeddings.response_anchor.numpy(),
        seed=seed,
        n_init=n_init,
        reg_covar=reg_covar,
    )
    token_model = fit_oriented_diagonal_gmm(
        token_values,
        token_anchors,
        seed=seed + 1,
        n_init=n_init,
        reg_covar=reg_covar,
    )
    return {
        "schema": MIXTURE_SCHEMA,
        "fit_partition": "train",
        "seed": seed,
        "n_init": n_init,
        "reg_covar": reg_covar,
        "response_samples": len(embeddings.response_ids),
        "token_fit_samples": int(token_values.shape[0]),
        "response": response_model.to_dict(),
        "token": token_model.to_dict(),
    }


def score_embedding_set(
    bundle: dict[str, Any],
    embeddings: EmbeddingSet,
    *,
    threshold: float = 0.5,
) -> list[dict[str, Any]]:
    if bundle.get("schema") != MIXTURE_SCHEMA:
        raise ValueError("unsupported behavior mixture bundle")
    response_model = OrientedDiagonalGMM.from_dict(bundle["response"])
    token_model = OrientedDiagonalGMM.from_dict(bundle["token"])
    response_scores = score_oriented_diagonal_gmm(
        response_model,
        embeddings.response.numpy(),
    )
    token_scores = score_oriented_diagonal_gmm(
        token_model,
        embeddings.token.numpy(),
    )
    rows = []
    for index, response_id in enumerate(embeddings.response_ids):
        start = int(embeddings.token_ptr[index])
        end = int(embeddings.token_ptr[index + 1])
        scores = token_scores[start:end].tolist()
        rows.append(
            {
                "response_id": response_id,
                "partition": embeddings.partition,
                "response_score": float(response_scores[index]),
                "response_cluster": int(response_scores[index] >= threshold),
                "token_scores": scores,
                "segments": scores_to_segments(scores, threshold=threshold),
            }
        )
    return rows


__all__ = ["MIXTURE_SCHEMA", "fit_mixture_bundle", "score_embedding_set"]
