"""Offline ranking metrics against ESCI judgments."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from ranx import Qrels, Run, evaluate
from rich.console import Console
from rich.table import Table

from src import DEFAULT_RERANK_CANDIDATES, DEFAULT_TOP_K, ESCI_TO_RELEVANCE, INDEX_DIR, PROCESSED_DIR, RESULTS_DIR
from src.eval.slices import assign_slices
from src.llm.justifier import LLMJustifier
from src.llm.query_understanding import QueryUnderstandingService
from src.retrieval.bm25 import BM25Retriever, build_bm25_from_processed
from src.retrieval.dense import DenseRetriever, build_dense_from_processed
from src.retrieval.hybrid import HybridRetriever
from src.retrieval.rerank import CrossEncoderReranker, RerankRetriever
from src.retrieval.rewritten import RewrittenRetriever

console = Console()

METRICS = ["ndcg@10", "mrr@10", "recall@50", "map@10"]
SLICE_NAMES = ["short", "long", "attribute_heavy", "noisy", "standard"]


def load_qrels(judgments: pd.DataFrame) -> Qrels:
    qrels_dict: dict[str, dict[str, int]] = defaultdict(dict)
    for row in judgments.itertuples(index=False):
        label = str(row.esci_label).upper()[:1]
        rel = ESCI_TO_RELEVANCE.get(label, 0)
        if rel <= 0:
            continue
        qid = str(row.query_id)
        pid = str(row.product_id)
        qrels_dict[qid][pid] = max(qrels_dict[qid].get(pid, 0), rel)
    return Qrels(qrels_dict)


def run_from_ranked(
    query_ids: list[str],
    ranked_lists: list[list[tuple[str, float]]],
) -> Run:
    run_dict: dict[str, dict[str, float]] = {}
    for qid, ranked in zip(query_ids, ranked_lists, strict=True):
        run_dict[str(qid)] = {pid: float(score) for pid, score in ranked}
    return Run(run_dict)


def evaluate_retriever(
    name: str,
    retriever: Any,
    queries: pd.DataFrame,
    judgments: pd.DataFrame,
    top_k: int = DEFAULT_TOP_K,
) -> dict[str, float]:
    qrels = load_qrels(judgments)
    valid_qids = set(qrels.qrels.keys())
    q_eval = queries[queries["query_id"].astype(str).isin(valid_qids)].copy()
    if q_eval.empty:
        return {m: 0.0 for m in METRICS}
    query_ids = q_eval["query_id"].astype(str).tolist()
    texts = q_eval["query"].astype(str).tolist()

    console.print(f"[bold]Searching[/bold] {len(texts)} queries with [cyan]{name}[/cyan] (top_k={top_k})...")
    ranked = retriever.search_many(texts, top_k=top_k)
    run = run_from_ranked(query_ids, ranked)
    # Restrict qrels to evaluated queries so slice metrics aren't diluted
    qrels_subset = Qrels({qid: qrels.qrels[qid] for qid in query_ids if qid in qrels.qrels})
    scores = evaluate(qrels_subset, run, METRICS)
    return {m: float(scores[m]) for m in METRICS}


def print_scores(name: str, scores: dict[str, float]) -> None:
    table = Table(title=f"Results — {name}")
    table.add_column("Metric")
    table.add_column("Score", justify="right")
    for m, v in scores.items():
        table.add_row(m, f"{v:.4f}")
    console.print(table)


def print_comparison(all_scores: dict[str, dict[str, float]]) -> None:
    table = Table(title="Retrieval comparison")
    table.add_column("Metric")
    for name in all_scores:
        table.add_column(name, justify="right")
    for metric in METRICS:
        row = [metric] + [f"{all_scores[name].get(metric, float('nan')):.4f}" for name in all_scores]
        table.add_row(*row)
    console.print(table)


def save_results(name: str, scores: dict[str, float], extra: dict | None = None) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "name": name,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "metrics": scores,
        "extra": extra or {},
    }
    out = RESULTS_DIR / f"{name}.json"
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out


def write_comparison_md(
    all_scores: dict[str, dict[str, float]],
    *,
    slice_scores: dict[str, dict[str, dict[str, float]]] | None = None,
    rewrite_examples: list[dict] | None = None,
) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    names = list(all_scores.keys())
    lines = [
        "# Retrieval comparison",
        "",
        f"Generated: {datetime.now(timezone.utc).isoformat()}",
        "",
        "| Metric | " + " | ".join(names) + " |",
        "|--------|" + "|".join(["------:" for _ in names]) + "|",
    ]
    for metric in METRICS:
        vals = " | ".join(f"{all_scores[n][metric]:.4f}" for n in names)
        lines.append(f"| {metric} | {vals} |")
    lines.append("")

    if "bm25_baseline" in all_scores and "hybrid_rrf" in all_scores:
        lines += ["## Hybrid vs BM25 delta", "", "| Metric | Delta |", "|--------|------:|"]
        for metric in METRICS:
            delta = all_scores["hybrid_rrf"][metric] - all_scores["bm25_baseline"][metric]
            lines.append(f"| {metric} | {delta:+.4f} |")
        lines.append("")

    if "hybrid_rrf" in all_scores and "hybrid_rewrite" in all_scores:
        lines += ["## Rewrite vs hybrid delta", "", "| Metric | Delta |", "|--------|------:|"]
        for metric in METRICS:
            delta = all_scores["hybrid_rewrite"][metric] - all_scores["hybrid_rrf"][metric]
            lines.append(f"| {metric} | {delta:+.4f} |")
        lines.append("")

    if "hybrid_rrf" in all_scores and "hybrid_rerank" in all_scores:
        lines += ["## Rerank vs hybrid delta", "", "| Metric | Delta |", "|--------|------:|"]
        for metric in METRICS:
            delta = all_scores["hybrid_rerank"][metric] - all_scores["hybrid_rrf"][metric]
            lines.append(f"| {metric} | {delta:+.4f} |")
        lines.append("")

    if slice_scores:
        lines += ["## Hard-slice NDCG@10", "", "| Slice | " + " | ".join(names) + " | n |"]
        lines.append("|-------|" + "|".join(["------:" for _ in names]) + "|---:|")
        for slice_name, methods in slice_scores.items():
            n = methods.get("_n", {}).get("n", 0)
            vals = " | ".join(
                f"{methods[m]['ndcg@10']:.4f}" if m in methods and "ndcg@10" in methods[m] else "—"
                for m in names
            )
            lines.append(f"| {slice_name} | {vals} | {n} |")
        lines.append("")

    if rewrite_examples:
        lines += ["## Rewrite examples", ""]
        for ex in rewrite_examples:
            lines.append(f"- `{ex['original']}` → `{ex['rewritten']}` ({ex.get('backend', '')})")
        lines.append("")

    out = RESULTS_DIR / "comparison.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


def write_final_md(
    all_scores: dict[str, dict[str, float]],
    latency: dict[str, dict[str, float]] | None = None,
) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    names = list(all_scores.keys())
    lines = [
        "# Final pipeline results",
        "",
        f"Generated: {datetime.now(timezone.utc).isoformat()}",
        "",
        "## Quality",
        "",
        "| Metric | " + " | ".join(names) + " |",
        "|--------|" + "|".join(["------:" for _ in names]) + "|",
    ]
    for metric in METRICS:
        vals = " | ".join(f"{all_scores[n][metric]:.4f}" for n in names)
        lines.append(f"| {metric} | {vals} |")
    lines.append("")

    if "bm25_baseline" in all_scores:
        best_name = max(all_scores, key=lambda n: all_scores[n]["ndcg@10"])
        lines += [
            "## Uplift vs BM25 baseline",
            "",
            f"Best system by NDCG@10: **{best_name}**",
            "",
            "| System | Δ NDCG@10 | Δ MRR@10 | Δ Recall@50 |",
            "|--------|----------:|---------:|------------:|",
        ]
        base = all_scores["bm25_baseline"]
        for name, scores in all_scores.items():
            if name == "bm25_baseline":
                continue
            lines.append(
                f"| {name} | {scores['ndcg@10'] - base['ndcg@10']:+.4f} | "
                f"{scores['mrr@10'] - base['mrr@10']:+.4f} | "
                f"{scores['recall@50'] - base['recall@50']:+.4f} |"
            )
        lines.append("")

    if latency:
        lines += [
            "## Latency (CPU)",
            "",
            "| System | avg total ms | avg retrieve ms | avg rerank ms |",
            "|--------|-------------:|----------------:|--------------:|",
        ]
        for name, stats in latency.items():
            lines.append(
                f"| {name} | {stats.get('avg_total_ms', 0):.1f} | "
                f"{stats.get('avg_retrieve_ms', 0):.1f} | "
                f"{stats.get('avg_rerank_ms', 0):.1f} |"
            )
        lines.append("")
        lines.append(
            "Cost: cross-encoder rerank is local/free. "
            "LLM justifications (optional) cost ~1 chat call per query when enabled."
        )
        lines.append("")

    out = RESULTS_DIR / "final.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


def _load_bm25(rebuild: bool) -> BM25Retriever:
    meta = INDEX_DIR / "bm25" / "meta.json"
    if rebuild or not meta.exists():
        return build_bm25_from_processed()
    try:
        return BM25Retriever.load()
    except Exception:
        return build_bm25_from_processed()


def _load_dense(rebuild: bool, backend: str) -> DenseRetriever:
    meta = INDEX_DIR / "dense" / "meta.json"
    if rebuild or not meta.exists():
        return build_dense_from_processed(backend=backend)
    try:
        return DenseRetriever.load()
    except Exception:
        return build_dense_from_processed(backend=backend)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate retrieval methods on ESCI subsample")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--rebuild-index", action="store_true", help="Rebuild BM25 and/or dense indexes")
    parser.add_argument(
        "--embed-backend",
        choices=["cloud", "local"],
        default="local",
        help="Where to compute product embeddings when building the dense index",
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["bm25", "hybrid", "hybrid_rerank"],
        choices=["bm25", "dense", "hybrid", "hybrid_rewrite", "hybrid_rerank", "full"],
        help="Which retrievers to evaluate (full = rewrite + rerank)",
    )
    parser.add_argument(
        "--qu-backend",
        choices=["auto", "llm", "heuristic"],
        default="heuristic",
        help="Query understanding backend (heuristic works offline; llm needs API key)",
    )
    parser.add_argument("--slices", action="store_true", help="Also evaluate hard-query slices")
    parser.add_argument("--rewrite-examples", type=int, default=8)
    parser.add_argument("--rerank-candidates", type=int, default=DEFAULT_RERANK_CANDIDATES)
    parser.add_argument(
        "--llm-justify",
        type=int,
        default=0,
        help="If >0, ask LLM to justify top-N reranked hits (needs API key)",
    )
    args = parser.parse_args()

    products_path = PROCESSED_DIR / "products.parquet"
    queries_path = PROCESSED_DIR / "queries.parquet"
    judgments_path = PROCESSED_DIR / "judgments.parquet"
    for p in (products_path, queries_path, judgments_path):
        if not p.exists():
            raise FileNotFoundError(f"Missing {p}. Run: python -m src.data.prepare_esci")

    products = pd.read_parquet(products_path)
    queries = pd.read_parquet(queries_path)
    judgments = pd.read_parquet(judgments_path)

    need_bm25 = any(
        m in args.methods for m in ("bm25", "hybrid", "hybrid_rewrite", "hybrid_rerank", "full")
    )
    need_dense = any(
        m in args.methods for m in ("dense", "hybrid", "hybrid_rewrite", "hybrid_rerank", "full")
    )
    need_rerank = any(m in args.methods for m in ("hybrid_rerank", "full"))

    bm25 = _load_bm25(args.rebuild_index) if need_bm25 else None
    dense = _load_dense(args.rebuild_index, args.embed_backend) if need_dense else None
    reranker = CrossEncoderReranker(products) if need_rerank else None
    justifier = LLMJustifier() if args.llm_justify > 0 else None

    qu = QueryUnderstandingService(backend=args.qu_backend)

    retrievers: dict[str, Any] = {}
    if "bm25" in args.methods and bm25 is not None:
        retrievers["bm25_baseline"] = bm25
    if "dense" in args.methods and dense is not None:
        retrievers["dense_bge"] = dense
    if "hybrid" in args.methods and bm25 is not None and dense is not None:
        retrievers["hybrid_rrf"] = HybridRetriever(bm25, dense)
    if "hybrid_rewrite" in args.methods and bm25 is not None and dense is not None:
        hybrid = HybridRetriever(bm25, dense)
        retrievers["hybrid_rewrite"] = RewrittenRetriever(hybrid, qu, products=products)
    if "hybrid_rerank" in args.methods and bm25 is not None and dense is not None and reranker is not None:
        hybrid = HybridRetriever(bm25, dense)
        retrievers["hybrid_rerank"] = RerankRetriever(
            hybrid,
            reranker,
            candidate_k=args.rerank_candidates,
            llm_justifier=justifier,
            justify_top_n=args.llm_justify,
        )
    if "full" in args.methods and bm25 is not None and dense is not None and reranker is not None:
        hybrid = HybridRetriever(bm25, dense)
        rewritten = RewrittenRetriever(hybrid, qu, products=products)
        retrievers["full_pipeline"] = RerankRetriever(
            rewritten,
            reranker,
            candidate_k=args.rerank_candidates,
            llm_justifier=justifier,
            justify_top_n=args.llm_justify,
        )

    all_scores: dict[str, dict[str, float]] = {}
    latency: dict[str, dict[str, float]] = {}
    for name, retriever in retrievers.items():
        scores = evaluate_retriever(name, retriever, queries, judgments, top_k=args.top_k)
        print_scores(name, scores)
        extra = {
            "top_k": args.top_k,
            "n_queries": len(queries),
            "n_judgments": len(judgments),
            "qu_backend": args.qu_backend if ("rewrite" in name or name == "full_pipeline") else None,
        }
        if hasattr(retriever, "latency"):
            lat = retriever.latency.summary()
            latency[name] = lat
            extra["latency"] = lat
            console.print(
                f"[dim]{name} latency:[/dim] "
                f"avg {lat['avg_total_ms']:.0f} ms/query "
                f"(retrieve {lat['avg_retrieve_ms']:.0f} + rerank {lat['avg_rerank_ms']:.0f})"
            )
        save_results(name, scores, extra=extra)
        all_scores[name] = scores

    slice_scores: dict[str, dict[str, dict[str, float]]] | None = None
    if args.slices and retrievers:
        slice_scores = {}
        sliced = assign_slices(queries)
        for slice_name in SLICE_NAMES:
            subset = sliced[sliced["slices"].apply(lambda xs, sn=slice_name: sn in xs)]
            if subset.empty:
                continue
            console.print(f"[bold]Slice[/bold] {slice_name} ({len(subset)} queries)")
            slice_scores[slice_name] = {"_n": {"n": int(len(subset))}}
            for name, retriever in retrievers.items():
                slice_scores[slice_name][name] = evaluate_retriever(
                    f"{name}/{slice_name}", retriever, subset, judgments, top_k=args.top_k
                )

    rewrite_examples: list[dict] = []
    sample_qs = queries["query"].astype(str).head(max(args.rewrite_examples * 3, 20)).tolist()
    for q in sample_qs:
        u = qu.understand(q)
        if u.rewritten_query.lower() != q.lower() or u.attributes or u.brand:
            rewrite_examples.append(
                {
                    "original": u.original_query,
                    "rewritten": u.retrieval_query(),
                    "backend": u.backend,
                }
            )
        if len(rewrite_examples) >= args.rewrite_examples:
            break

    if all_scores:
        print_comparison(all_scores)
        md = write_comparison_md(
            all_scores, slice_scores=slice_scores, rewrite_examples=rewrite_examples
        )
        console.print(f"[green]Saved[/green] {md}")
        final = write_final_md(all_scores, latency=latency or None)
        console.print(f"[green]Saved[/green] {final}")

    if "bm25_baseline" in all_scores:
        lines = [
            "# bm25_baseline",
            "",
            f"Generated: {datetime.now(timezone.utc).isoformat()}",
            "",
            "| Metric | Score |",
            "|--------|------:|",
        ]
        for m, v in all_scores["bm25_baseline"].items():
            lines.append(f"| {m} | {v:.4f} |")
        lines.append("")
        (RESULTS_DIR / "baseline.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
