"""Download and subsample Amazon ESCI into local parquet files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from datasets import load_dataset
from rich.console import Console

from src import (
    DEFAULT_LOCALE,
    DEFAULT_MAX_EVAL_QUERIES,
    DEFAULT_MAX_PRODUCTS,
    HF_DATASET,
    PROCESSED_DIR,
    RAW_DIR,
)

console = Console()


def _ensure_dirs() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


def load_esci_frames(cache_dir: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load ESCI queries + products from Hugging Face (cached after first download)."""
    kwargs = {}
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        kwargs["cache_dir"] = str(cache_dir)

    console.print("[bold]Loading ESCI queries (train)...[/bold]")
    queries = load_dataset(HF_DATASET, name="queries", split="train", **kwargs)
    console.print("[bold]Loading ESCI products (train)...[/bold]")
    products = load_dataset(HF_DATASET, name="products", split="train", **kwargs)

    q_df = queries.to_pandas()
    p_df = products.to_pandas()
    return q_df, p_df


def subsample_esci(
    queries: pd.DataFrame,
    products: pd.DataFrame,
    *,
    locale: str = DEFAULT_LOCALE,
    max_products: int = DEFAULT_MAX_PRODUCTS,
    max_eval_queries: int = DEFAULT_MAX_EVAL_QUERIES,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Build a laptop-friendly subset:
    - English (us) locale
    - Prefer small_version queries when available
    - Cap products and eval queries
    """
    q = queries.copy()
    p = products.copy()

    # Normalize column names that sometimes include extras
    for df in (q, p):
        drop_cols = [c for c in df.columns if c.startswith("__index")]
        if drop_cols:
            df.drop(columns=drop_cols, inplace=True)

    q = q[q["product_locale"].astype(str).str.lower() == locale.lower()].copy()
    p = p[p["product_locale"].astype(str).str.lower() == locale.lower()].copy()

    if "small_version" in q.columns:
        small = q[q["small_version"] == 1]
        if len(small) >= max_eval_queries:
            q = small

    # Sample queries first, then keep only products that appear in those judgments
    query_ids = (
        q[["query_id", "query"]]
        .drop_duplicates("query_id")
        .sample(n=min(max_eval_queries, q["query_id"].nunique()), random_state=seed)
    )
    q_sub = q[q["query_id"].isin(query_ids["query_id"])].copy()

    needed_pids = set(q_sub["product_id"].astype(str))
    p["product_id"] = p["product_id"].astype(str)

    # Always keep judged products; fill up to max_products with random extras for retrieval distractors
    judged = p[p["product_id"].isin(needed_pids)]
    remaining = p[~p["product_id"].isin(needed_pids)]
    n_extra = max(0, max_products - len(judged))
    if n_extra > 0 and len(remaining) > 0:
        extra = remaining.sample(n=min(n_extra, len(remaining)), random_state=seed)
        p_sub = pd.concat([judged, extra], ignore_index=True)
    else:
        p_sub = judged.head(max_products).copy()

    # Drop judgments whose products were dropped
    keep_pids = set(p_sub["product_id"].astype(str))
    q_sub = q_sub[q_sub["product_id"].astype(str).isin(keep_pids)].copy()

    # Build a clean products table for indexing
    text_cols = [
        c
        for c in [
            "product_title",
            "product_description",
            "product_bullet_point",
            "product_brand",
            "product_color",
        ]
        if c in p_sub.columns
    ]
    for c in text_cols:
        p_sub[c] = p_sub[c].fillna("").astype(str)

    p_sub["search_text"] = (
        p_sub.get("product_title", "")
        + " "
        + p_sub.get("product_brand", "")
        + " "
        + p_sub.get("product_color", "")
        + " "
        + p_sub.get("product_bullet_point", "").str.slice(0, 500)
        + " "
        + p_sub.get("product_description", "").str.slice(0, 800)
    ).str.replace(r"\s+", " ", regex=True).str.strip()

    products_out = p_sub[
        ["product_id", "product_title", "product_brand", "product_color", "search_text"]
        + [c for c in ["product_locale"] if c in p_sub.columns]
    ].drop_duplicates("product_id")

    judgments = q_sub[["query_id", "query", "product_id", "esci_label"]].copy()
    judgments["product_id"] = judgments["product_id"].astype(str)
    queries_out = judgments[["query_id", "query"]].drop_duplicates("query_id")

    return products_out.reset_index(drop=True), queries_out.reset_index(drop=True), judgments.reset_index(drop=True)


def save_processed(
    products: pd.DataFrame,
    queries: pd.DataFrame,
    judgments: pd.DataFrame,
    meta: dict,
) -> None:
    _ensure_dirs()
    products.to_parquet(PROCESSED_DIR / "products.parquet", index=False)
    queries.to_parquet(PROCESSED_DIR / "queries.parquet", index=False)
    judgments.to_parquet(PROCESSED_DIR / "judgments.parquet", index=False)
    (PROCESSED_DIR / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    console.print(f"[green]Wrote[/green] {PROCESSED_DIR / 'products.parquet'} ({len(products):,} products)")
    console.print(f"[green]Wrote[/green] {PROCESSED_DIR / 'queries.parquet'} ({len(queries):,} queries)")
    console.print(f"[green]Wrote[/green] {PROCESSED_DIR / 'judgments.parquet'} ({len(judgments):,} judgments)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare ESCI subsample for marketplace Gen AI search")
    parser.add_argument("--locale", default=DEFAULT_LOCALE)
    parser.add_argument("--max-products", type=int, default=DEFAULT_MAX_PRODUCTS)
    parser.add_argument("--max-eval-queries", type=int, default=DEFAULT_MAX_EVAL_QUERIES)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    _ensure_dirs()
    cache_dir = RAW_DIR / "hf_cache"
    queries, products = load_esci_frames(cache_dir=cache_dir)
    console.print(f"Raw queries: {len(queries):,} | Raw products: {len(products):,}")

    products_out, queries_out, judgments = subsample_esci(
        queries,
        products,
        locale=args.locale,
        max_products=args.max_products,
        max_eval_queries=args.max_eval_queries,
        seed=args.seed,
    )
    meta = {
        "locale": args.locale,
        "max_products": args.max_products,
        "max_eval_queries": args.max_eval_queries,
        "seed": args.seed,
        "n_products": len(products_out),
        "n_queries": len(queries_out),
        "n_judgments": len(judgments),
        "source": HF_DATASET,
    }
    save_processed(products_out, queries_out, judgments, meta)
    console.print("[bold green]Data prep complete.[/bold green]")


if __name__ == "__main__":
    main()
