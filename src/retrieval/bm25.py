"""BM25 keyword retrieval over the product catalog."""

from __future__ import annotations

import json
from pathlib import Path

import bm25s
import numpy as np
import pandas as pd
import Stemmer

from src import INDEX_DIR, PROCESSED_DIR


class BM25Retriever:
    def __init__(self, products: pd.DataFrame, stemmer_lang: str = "english"):
        self.products = products.reset_index(drop=True)
        self.product_ids = self.products["product_id"].astype(str).tolist()
        self.id_to_idx = {pid: i for i, pid in enumerate(self.product_ids)}
        self.stemmer = Stemmer.Stemmer(stemmer_lang)
        corpus = self.products["search_text"].fillna("").astype(str).tolist()
        corpus_tokens = bm25s.tokenize(corpus, stopwords="en", stemmer=self.stemmer)
        self.retriever = bm25s.BM25()
        self.retriever.index(corpus_tokens)

    def search(self, query: str, top_k: int = 50) -> list[tuple[str, float]]:
        query_tokens = bm25s.tokenize([query], stopwords="en", stemmer=self.stemmer)
        docs, scores = self.retriever.retrieve(query_tokens, k=min(top_k, len(self.product_ids)))
        # docs/scores shape: (1, k)
        results: list[tuple[str, float]] = []
        for doc_idx, score in zip(docs[0], scores[0], strict=True):
            results.append((self.product_ids[int(doc_idx)], float(score)))
        return results

    def search_many(self, queries: list[str], top_k: int = 50) -> list[list[tuple[str, float]]]:
        if not queries:
            return []
        k = min(top_k, len(self.product_ids))
        query_tokens = bm25s.tokenize(queries, stopwords="en", stemmer=self.stemmer)
        docs, scores = self.retriever.retrieve(query_tokens, k=k)
        results: list[list[tuple[str, float]]] = []
        for doc_row, score_row in zip(docs, scores, strict=True):
            results.append(
                [(self.product_ids[int(doc_idx)], float(score)) for doc_idx, score in zip(doc_row, score_row, strict=True)]
            )
        return results

    def save(self, path: Path | None = None) -> None:
        path = path or (INDEX_DIR / "bm25")
        path.mkdir(parents=True, exist_ok=True)
        self.retriever.save(str(path / "index"))
        meta = {"product_ids": self.product_ids}
        (path / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
        self.products.to_parquet(path / "products.parquet", index=False)

    @classmethod
    def load(cls, path: Path | None = None) -> "BM25Retriever":
        path = path or (INDEX_DIR / "bm25")
        products = pd.read_parquet(path / "products.parquet")
        obj = cls.__new__(cls)
        obj.products = products.reset_index(drop=True)
        obj.product_ids = obj.products["product_id"].astype(str).tolist()
        obj.id_to_idx = {pid: i for i, pid in enumerate(obj.product_ids)}
        obj.stemmer = Stemmer.Stemmer("english")
        obj.retriever = bm25s.BM25.load(str(path / "index"), load_corpus=False)
        return obj


def build_bm25_from_processed() -> BM25Retriever:
    products_path = PROCESSED_DIR / "products.parquet"
    if not products_path.exists():
        raise FileNotFoundError(
            f"Missing {products_path}. Run: python -m src.data.prepare_esci"
        )
    products = pd.read_parquet(products_path)
    retriever = BM25Retriever(products)
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    retriever.save()
    return retriever


if __name__ == "__main__":
    r = build_bm25_from_processed()
    demo = r.search("wireless earbuds noise cancelling", top_k=5)
    print("Demo hits:")
    for pid, score in demo:
        title = r.products.loc[r.id_to_idx[pid], "product_title"]
        print(f"  {score:8.3f}  {pid}  {title[:80]}")
