"""Dense (embedding) retrieval with FAISS — local or cloud embeddings."""

from __future__ import annotations

import json
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
from rich.console import Console

from src import BGE_QUERY_PREFIX, DEFAULT_EMBEDDING_MODEL, INDEX_DIR, PROCESSED_DIR

console = Console()


class DenseRetriever:
    def __init__(
        self,
        products: pd.DataFrame,
        embeddings: np.ndarray,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        *,
        backend: str = "local",
        embedder=None,
    ):
        self.products = products.reset_index(drop=True)
        self.product_ids = self.products["product_id"].astype(str).tolist()
        self.id_to_idx = {pid: i for i, pid in enumerate(self.product_ids)}
        self.model_name = model_name
        self.backend = backend
        self._embedder = embedder
        self._local_model = None
        self.embeddings = np.asarray(embeddings, dtype=np.float32)
        if self.embeddings.ndim != 2 or self.embeddings.shape[0] != len(self.product_ids):
            raise ValueError(
                f"embeddings shape {self.embeddings.shape} does not match "
                f"{len(self.product_ids)} products"
            )
        faiss.normalize_L2(self.embeddings)
        self.index = faiss.IndexFlatIP(self.embeddings.shape[1])
        self.index.add(self.embeddings)

    def _encode_queries(self, queries: list[str]) -> np.ndarray:
        if self.backend == "cloud":
            if self._embedder is None:
                from src.retrieval.cloud_embed import HuggingFaceCloudEmbedder

                self._embedder = HuggingFaceCloudEmbedder(self.model_name)
            return self._embedder.embed_queries(queries)

        # Local sentence-transformers path
        if self._local_model is None:
            from sentence_transformers import SentenceTransformer

            console.print(f"[bold]Loading local embedding model[/bold] {self.model_name}...")
            self._local_model = SentenceTransformer(self.model_name)
        texts = [f"{BGE_QUERY_PREFIX}{q}" for q in queries]
        vectors = self._local_model.encode(
            texts,
            batch_size=32,
            show_progress_bar=len(queries) > 32,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        return np.asarray(vectors, dtype=np.float32)

    def search(self, query: str, top_k: int = 50) -> list[tuple[str, float]]:
        return self.search_many([query], top_k=top_k)[0]

    def search_many(self, queries: list[str], top_k: int = 50) -> list[list[tuple[str, float]]]:
        if not queries:
            return []
        k = min(top_k, len(self.product_ids))
        q_vecs = self._encode_queries(queries)
        faiss.normalize_L2(q_vecs)
        scores, indices = self.index.search(q_vecs, k)
        results: list[list[tuple[str, float]]] = []
        for row_scores, row_idxs in zip(scores, indices, strict=True):
            hits: list[tuple[str, float]] = []
            for score, idx in zip(row_scores, row_idxs, strict=True):
                if int(idx) < 0:
                    continue
                hits.append((self.product_ids[int(idx)], float(score)))
            results.append(hits)
        return results

    def save(self, path: Path | None = None) -> None:
        path = path or (INDEX_DIR / "dense")
        path.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(path / "faiss.index"))
        np.save(path / "embeddings.npy", self.embeddings)
        self.products.to_parquet(path / "products.parquet", index=False)
        meta = {
            "model_name": self.model_name,
            "backend": self.backend,
            "product_ids": self.product_ids,
            "dim": int(self.embeddings.shape[1]),
        }
        (path / "meta.json").write_text(json.dumps(meta), encoding="utf-8")

    @classmethod
    def load(cls, path: Path | None = None) -> "DenseRetriever":
        path = path or (INDEX_DIR / "dense")
        products = pd.read_parquet(path / "products.parquet")
        embeddings = np.load(path / "embeddings.npy")
        meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))
        backend = meta.get("backend", "local")
        embedder = None
        if backend == "cloud":
            from src.retrieval.cloud_embed import HuggingFaceCloudEmbedder

            embedder = HuggingFaceCloudEmbedder(meta["model_name"])
        obj = cls(
            products,
            embeddings,
            model_name=meta["model_name"],
            backend=backend,
            embedder=embedder,
        )
        faiss_path = path / "faiss.index"
        if faiss_path.exists():
            obj.index = faiss.read_index(str(faiss_path))
        return obj


def build_dense_from_processed(
    model_name: str = DEFAULT_EMBEDDING_MODEL,
    *,
    backend: str = "cloud",
    batch_size: int = 64,
) -> DenseRetriever:
    products_path = PROCESSED_DIR / "products.parquet"
    if not products_path.exists():
        raise FileNotFoundError(f"Missing {products_path}. Run: python -m src.data.prepare_esci")

    products = pd.read_parquet(products_path)
    texts = products["search_text"].fillna("").astype(str).tolist()

    if backend == "cloud":
        from src.retrieval.cloud_embed import HuggingFaceCloudEmbedder

        embedder = HuggingFaceCloudEmbedder(model_name, batch_size=min(batch_size, 16))
        embeddings = embedder.embed_documents(texts)
        retriever = DenseRetriever(
            products, embeddings, model_name=model_name, backend="cloud", embedder=embedder
        )
    else:
        from sentence_transformers import SentenceTransformer

        console.print(f"[bold]Embedding locally[/bold] {len(texts):,} products with {model_name}...")
        model = SentenceTransformer(model_name)
        embeddings = model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        retriever = DenseRetriever(products, embeddings, model_name=model_name, backend="local")

    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    retriever.save()
    console.print(f"[green]Saved dense index →[/green] {INDEX_DIR / 'dense'} (backend={backend})")
    return retriever


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=["cloud", "local"], default="cloud")
    args = parser.parse_args()
    dense = build_dense_from_processed(backend=args.backend)
    for pid, score in dense.search("gift for someone who runs", top_k=5):
        title = dense.products.loc[dense.id_to_idx[pid], "product_title"]
        print(f"{score:.3f}  {str(title)[:80]}")
