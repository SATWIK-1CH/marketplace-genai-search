"""Lazy-loaded search pipeline for the demo API."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Literal

import pandas as pd
from rich.console import Console

from src import DEFAULT_RERANK_CANDIDATES, PROCESSED_DIR
from src.llm.query_understanding import QueryUnderstandingService
from src.retrieval.bm25 import BM25Retriever
from src.retrieval.dense import DenseRetriever
from src.retrieval.hybrid import HybridRetriever
from src.retrieval.rerank import CrossEncoderReranker, RerankRetriever
from src.retrieval.rewritten import RewrittenRetriever

console = Console()

Mode = Literal["bm25", "hybrid", "hybrid_rerank", "full"]


@dataclass
class PipelineState:
    products: pd.DataFrame
    bm25: BM25Retriever
    dense: DenseRetriever | None
    hybrid: HybridRetriever | None
    reranker: CrossEncoderReranker | None
    qu: QueryUnderstandingService
    ready: bool = False
    load_error: str | None = None


_STATE: PipelineState | None = None


def get_state() -> PipelineState:
    global _STATE
    if _STATE is None:
        raise RuntimeError("Pipeline not loaded. Call load_pipeline() first.")
    return _STATE


def load_pipeline(*, with_dense: bool = True, with_reranker: bool = True) -> PipelineState:
    global _STATE
    console.print("[bold]Loading search pipeline...[/bold]")
    products = pd.read_parquet(PROCESSED_DIR / "products.parquet")
    bm25 = BM25Retriever.load()
    dense = None
    hybrid = None
    reranker = None
    err = None
    try:
        if with_dense:
            dense = DenseRetriever.load()
            hybrid = HybridRetriever(bm25, dense)
        if with_reranker:
            reranker = CrossEncoderReranker(products)
    except Exception as exc:  # noqa: BLE001
        err = str(exc)
        console.print(f"[yellow]Partial load:[/yellow] {exc}")

    _STATE = PipelineState(
        products=products,
        bm25=bm25,
        dense=dense,
        hybrid=hybrid,
        reranker=reranker,
        qu=QueryUnderstandingService(backend="heuristic"),
        ready=True,
        load_error=err,
    )
    console.print(
        f"[green]Pipeline ready[/green] — {len(products):,} products "
        f"(dense={'yes' if dense else 'no'}, rerank={'yes' if reranker else 'no'})"
    )
    return _STATE


def _product_card(pid: str, score: float, products: pd.DataFrame, id_to_idx: dict[str, int]) -> dict[str, Any]:
    idx = id_to_idx.get(pid)
    if idx is None:
        return {"product_id": pid, "score": score, "title": "", "brand": ""}
    row = products.iloc[idx]
    return {
        "product_id": pid,
        "score": round(float(score), 4),
        "title": str(row.get("product_title", "") or ""),
        "brand": str(row.get("product_brand", "") or ""),
    }


def search(
    query: str,
    *,
    mode: Mode = "full",
    top_k: int = 10,
    candidate_k: int = DEFAULT_RERANK_CANDIDATES,
) -> dict[str, Any]:
    state = get_state()
    products = state.products
    id_to_idx = {str(pid): i for i, pid in enumerate(products["product_id"].astype(str))}

    t0 = time.perf_counter()
    trace: dict[str, Any] = {"mode": mode, "original_query": query}

    understanding = state.qu.understand(query)
    rewritten = understanding.retrieval_query()
    trace["query_understanding"] = {
        "rewritten_query": rewritten,
        "brand": understanding.brand,
        "attributes": understanding.attributes,
        "price_min": understanding.price_min,
        "price_max": understanding.price_max,
        "backend": understanding.backend,
    }

    retrieve_query = rewritten if mode in ("full",) else query
    # For hybrid_rerank without rewrite, use original; full uses rewritten
    if mode == "bm25":
        hits = state.bm25.search(query, top_k=top_k)
        stages = ["bm25"]
    elif mode == "hybrid":
        if state.hybrid is None:
            raise RuntimeError("Dense/hybrid index not available")
        hits = state.hybrid.search(query, top_k=top_k)
        stages = ["bm25", "dense", "rrf"]
    elif mode == "hybrid_rerank":
        if state.hybrid is None or state.reranker is None:
            raise RuntimeError("Hybrid+rerank not available")
        retriever = RerankRetriever(state.hybrid, state.reranker, candidate_k=candidate_k)
        hits = retriever.search(query, top_k=top_k)
        stages = ["bm25", "dense", "rrf", "cross_encoder"]
        if retriever.last_traces:
            trace["rerank"] = {
                "candidates": len(retriever.last_traces[0].candidates),
                "top_score": hits[0][1] if hits else None,
            }
    elif mode == "full":
        if state.hybrid is None or state.reranker is None:
            raise RuntimeError("Full pipeline not available")
        rewritten_ret = RewrittenRetriever(state.hybrid, state.qu, products=products)
        retriever = RerankRetriever(rewritten_ret, state.reranker, candidate_k=candidate_k)
        hits = retriever.search(query, top_k=top_k)
        stages = ["query_understanding", "bm25", "dense", "rrf", "cross_encoder"]
        if rewritten_ret.last_traces:
            trace["rewrite_applied"] = rewritten_ret.last_traces[0]
        if retriever.last_traces:
            trace["rerank"] = {
                "candidates": len(retriever.last_traces[0].candidates),
                "top_score": hits[0][1] if hits else None,
            }
    else:
        raise ValueError(f"Unknown mode: {mode}")

    elapsed_ms = (time.perf_counter() - t0) * 1000
    results = [_product_card(pid, score, products, id_to_idx) for pid, score in hits]
    trace["stages"] = stages
    trace["latency_ms"] = round(elapsed_ms, 1)
    trace["retrieve_query"] = retrieve_query if mode != "full" else rewritten

    return {
        "query": query,
        "mode": mode,
        "top_k": top_k,
        "results": results,
        "trace": trace,
    }
