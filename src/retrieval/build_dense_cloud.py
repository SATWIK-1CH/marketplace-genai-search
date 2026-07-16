"""Faster cloud embedding via concurrent HF Inference requests + optional resume."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
from rich.console import Console
from rich.progress import Progress

from src import DEFAULT_EMBEDDING_MODEL, INDEX_DIR, PROCESSED_DIR
from src.retrieval.cloud_embed import HuggingFaceCloudEmbedder, _l2_normalize
from src.retrieval.dense import DenseRetriever

console = Console()


def embed_documents_concurrent(
    texts: list[str],
    embedder: HuggingFaceCloudEmbedder,
    *,
    workers: int = 8,
    checkpoint_every: int = 500,
    checkpoint_path=None,
) -> np.ndarray:
    """Embed many texts with a thread pool; optionally resume from checkpoint."""
    n = len(texts)
    dim = None
    vectors = [None] * n
    start_i = 0

    if checkpoint_path is not None and checkpoint_path.exists():
        partial = np.load(checkpoint_path)
        start_i = int(partial.shape[0])
        dim = int(partial.shape[1])
        for i in range(start_i):
            vectors[i] = partial[i]
        console.print(f"[cyan]Resuming[/cyan] from checkpoint at {start_i:,}/{n:,}")

    def work(i: int) -> tuple[int, np.ndarray]:
        return i, embedder._embed_one(texts[i][:8000])

    with Progress() as progress:
        task = progress.add_task("Cloud embed", total=n, completed=start_i)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for batch_start in range(start_i, n, checkpoint_every):
                batch_end = min(batch_start + checkpoint_every, n)
                futures = [pool.submit(work, i) for i in range(batch_start, batch_end)]
                for fut in as_completed(futures):
                    i, vec = fut.result()
                    if dim is None:
                        dim = int(vec.shape[0])
                    vectors[i] = vec
                    progress.advance(task)
                # checkpoint
                if checkpoint_path is not None:
                    done = np.vstack(vectors[:batch_end])
                    np.save(checkpoint_path, done)
                    console.print(f"[green]Checkpoint[/green] {batch_end:,}/{n:,} → {checkpoint_path}")

    arr = _l2_normalize(np.vstack(vectors))
    return arr


def main() -> None:
    parser = argparse.ArgumentParser(description="Build dense FAISS index using HF cloud embeddings")
    parser.add_argument("--model", default=DEFAULT_EMBEDDING_MODEL)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--checkpoint-every", type=int, default=500)
    args = parser.parse_args()

    products = pd.read_parquet(PROCESSED_DIR / "products.parquet")
    texts = products["search_text"].fillna("").astype(str).tolist()
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    ckpt = INDEX_DIR / "dense" / "embeddings.partial.npy"
    ckpt.parent.mkdir(parents=True, exist_ok=True)

    embedder = HuggingFaceCloudEmbedder(args.model, batch_size=1)
    embeddings = embed_documents_concurrent(
        texts,
        embedder,
        workers=args.workers,
        checkpoint_every=args.checkpoint_every,
        checkpoint_path=ckpt,
    )
    retriever = DenseRetriever(
        products, embeddings, model_name=args.model, backend="cloud", embedder=embedder
    )
    retriever.save()
    if ckpt.exists():
        ckpt.unlink()
    console.print(f"[bold green]Done.[/bold green] Dense index at {INDEX_DIR / 'dense'}")


if __name__ == "__main__":
    main()
