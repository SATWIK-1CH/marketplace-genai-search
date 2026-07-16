"""Cross-encoder reranking over retrieved candidates."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import pandas as pd
from rich.console import Console
from sentence_transformers import CrossEncoder

from src import DEFAULT_RERANK_CANDIDATES, DEFAULT_RERANKER_MODEL

console = Console()


@dataclass
class LatencyStats:
    n_queries: int = 0
    total_s: float = 0.0
    retrieve_s: float = 0.0
    rerank_s: float = 0.0

    def record(self, *, retrieve_s: float = 0.0, rerank_s: float = 0.0) -> None:
        self.n_queries += 1
        self.retrieve_s += retrieve_s
        self.rerank_s += rerank_s
        self.total_s += retrieve_s + rerank_s

    def summary(self) -> dict[str, float]:
        n = max(self.n_queries, 1)
        return {
            "n_queries": float(self.n_queries),
            "avg_total_ms": 1000.0 * self.total_s / n,
            "avg_retrieve_ms": 1000.0 * self.retrieve_s / n,
            "avg_rerank_ms": 1000.0 * self.rerank_s / n,
            "total_s": self.total_s,
        }


@dataclass
class RerankTrace:
    query: str
    candidates: list[tuple[str, float]] = field(default_factory=list)
    reranked: list[tuple[str, float]] = field(default_factory=list)
    justifications: dict[str, str] = field(default_factory=dict)


class CrossEncoderReranker:
    def __init__(
        self,
        products: pd.DataFrame,
        model_name: str = DEFAULT_RERANKER_MODEL,
        *,
        max_length: int = 256,
        batch_size: int = 32,
    ):
        self.model_name = model_name
        self.batch_size = batch_size
        console.print(f"[bold]Loading reranker[/bold] {model_name}...")
        self.model = CrossEncoder(model_name, max_length=max_length)
        self._pid_to_text: dict[str, str] = {}
        for row in products.itertuples(index=False):
            pid = str(row.product_id)
            title = str(getattr(row, "product_title", "") or "")
            brand = str(getattr(row, "product_brand", "") or "")
            # Keep pairs short for CPU speed
            self._pid_to_text[pid] = f"{title} {brand}".strip()[:400]

    def rerank(
        self,
        query: str,
        candidates: list[tuple[str, float]],
        *,
        top_k: int | None = None,
    ) -> list[tuple[str, float]]:
        if not candidates:
            return []
        pairs = [(query, self._pid_to_text.get(pid, pid)) for pid, _ in candidates]
        scores = self.model.predict(pairs, batch_size=self.batch_size, show_progress_bar=False)
        rescored = [(pid, float(score)) for (pid, _), score in zip(candidates, scores, strict=True)]
        rescored.sort(key=lambda x: x[1], reverse=True)
        if top_k is not None:
            return rescored[:top_k]
        return rescored


class RerankRetriever:
    """Retrieve candidates from a base retriever, then cross-encoder rerank."""

    def __init__(
        self,
        base,
        reranker: CrossEncoderReranker,
        *,
        candidate_k: int = DEFAULT_RERANK_CANDIDATES,
        llm_justifier=None,
        justify_top_n: int = 0,
    ):
        self.base = base
        self.reranker = reranker
        self.candidate_k = candidate_k
        self.llm_justifier = llm_justifier
        self.justify_top_n = justify_top_n
        self.latency = LatencyStats()
        self.last_traces: list[RerankTrace] = []

    def search(self, query: str, top_k: int = 50) -> list[tuple[str, float]]:
        return self.search_many([query], top_k=top_k)[0]

    def search_many(self, queries: list[str], top_k: int = 50) -> list[list[tuple[str, float]]]:
        self.last_traces = []
        out: list[list[tuple[str, float]]] = []

        t0 = time.perf_counter()
        candidates_list = self.base.search_many(queries, top_k=self.candidate_k)
        retrieve_s = time.perf_counter() - t0
        retrieve_each = retrieve_s / max(len(queries), 1)

        for query, candidates in zip(queries, candidates_list, strict=True):
            t1 = time.perf_counter()
            reranked = self.reranker.rerank(query, candidates, top_k=top_k)
            rerank_s = time.perf_counter() - t1
            self.latency.record(retrieve_s=retrieve_each, rerank_s=rerank_s)

            justifications: dict[str, str] = {}
            if self.llm_justifier is not None and self.justify_top_n > 0:
                justifications = self.llm_justifier.justify(
                    query, reranked[: self.justify_top_n], self.reranker._pid_to_text
                )

            self.last_traces.append(
                RerankTrace(
                    query=query,
                    candidates=candidates,
                    reranked=reranked,
                    justifications=justifications,
                )
            )
            out.append(reranked)
        return out
