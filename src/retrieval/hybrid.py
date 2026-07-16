"""Hybrid retrieval via Reciprocal Rank Fusion (BM25 + dense)."""

from __future__ import annotations

from collections import defaultdict
from typing import Protocol

from src import DEFAULT_RRF_K, DEFAULT_TOP_K


class Retriever(Protocol):
    def search(self, query: str, top_k: int = 50) -> list[tuple[str, float]]: ...

    def search_many(self, queries: list[str], top_k: int = 50) -> list[list[tuple[str, float]]]: ...


def reciprocal_rank_fusion(
    ranked_lists: list[list[tuple[str, float]]],
    *,
    k: int = DEFAULT_RRF_K,
    top_k: int = DEFAULT_TOP_K,
) -> list[tuple[str, float]]:
    """
    RRF score(d) = sum_i 1 / (k + rank_i(d))
    Ranks are 1-based. Higher is better.
    """
    scores: dict[str, float] = defaultdict(float)
    for ranked in ranked_lists:
        for rank, (doc_id, _) in enumerate(ranked, start=1):
            scores[doc_id] += 1.0 / (k + rank)
    fused = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return fused[:top_k]


class HybridRetriever:
    """Fuse BM25 + dense rankings with RRF."""

    def __init__(
        self,
        bm25: Retriever,
        dense: Retriever,
        *,
        rrf_k: int = DEFAULT_RRF_K,
        candidate_k: int | None = None,
    ):
        self.bm25 = bm25
        self.dense = dense
        self.rrf_k = rrf_k
        # Pull a wider candidate pool from each retriever before fusing
        self.candidate_k = candidate_k

    def search(self, query: str, top_k: int = 50) -> list[tuple[str, float]]:
        return self.search_many([query], top_k=top_k)[0]

    def search_many(self, queries: list[str], top_k: int = 50) -> list[list[tuple[str, float]]]:
        cand_k = self.candidate_k or max(top_k, 50)
        bm25_runs = self.bm25.search_many(queries, top_k=cand_k)
        dense_runs = self.dense.search_many(queries, top_k=cand_k)
        return [
            reciprocal_rank_fusion([b, d], k=self.rrf_k, top_k=top_k)
            for b, d in zip(bm25_runs, dense_runs, strict=True)
        ]
