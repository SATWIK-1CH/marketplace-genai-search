"""Cloud embedding clients (Hugging Face Inference API)."""

from __future__ import annotations

import os
import time
from typing import Sequence

import numpy as np
from dotenv import load_dotenv
from huggingface_hub import InferenceClient
from rich.console import Console

from src import BGE_QUERY_PREFIX, DEFAULT_EMBEDDING_MODEL, ROOT

load_dotenv(ROOT / ".env")

console = Console()


def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
    vectors = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.clip(norms, 1e-12, None)
    return vectors / norms


def _to_vector(raw) -> np.ndarray:
    """Normalize HF feature-extraction response shapes to 1D float32."""
    arr = np.asarray(raw, dtype=np.float32)
    if arr.ndim == 1:
        return arr
    if arr.ndim == 2:
        # Some servers return token-level features → mean pool
        return arr.mean(axis=0)
    if arr.ndim == 3:
        return arr[0].mean(axis=0)
    raise ValueError(f"Unexpected embedding shape: {arr.shape}")


class HuggingFaceCloudEmbedder:
    """
    Embed text via Hugging Face Inference API (no local GPU/CPU model load).
    Requires HF_TOKEN or a cached `huggingface-cli login` token.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        *,
        batch_size: int = 16,
        max_retries: int = 5,
        sleep_s: float = 1.0,
    ):
        self.model_name = model_name
        self.batch_size = batch_size
        self.max_retries = max_retries
        self.sleep_s = sleep_s
        token = os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN") or True
        self.client = InferenceClient(model=model_name, token=token)

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        return self._embed_many(list(texts), is_query=False)

    def embed_queries(self, texts: Sequence[str]) -> np.ndarray:
        prefixed = [f"{BGE_QUERY_PREFIX}{t}" for t in texts]
        return self._embed_many(prefixed, is_query=True)

    def _embed_one(self, text: str) -> np.ndarray:
        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                raw = self.client.feature_extraction(text)
                return _to_vector(raw)
            except Exception as exc:  # noqa: BLE001 — retry transient HF errors
                last_err = exc
                wait = self.sleep_s * (2**attempt)
                console.print(
                    f"[yellow]HF embed retry {attempt + 1}/{self.max_retries}[/yellow] "
                    f"after {type(exc).__name__}: {exc} (sleep {wait:.1f}s)"
                )
                time.sleep(wait)
        raise RuntimeError(f"HF embedding failed after retries: {last_err}")

    def _embed_many(self, texts: list[str], *, is_query: bool) -> np.ndarray:
        label = "queries" if is_query else "documents"
        console.print(
            f"[bold]Cloud-embedding[/bold] {len(texts):,} {label} via HF "
            f"([cyan]{self.model_name}[/cyan])..."
        )
        vectors: list[np.ndarray] = []
        for start in range(0, len(texts), self.batch_size):
            chunk = texts[start : start + self.batch_size]
            for text in chunk:
                # Truncate extremely long product text to keep request size sane
                vectors.append(self._embed_one(text[:8000]))
            done = min(start + self.batch_size, len(texts))
            if done % max(self.batch_size * 5, 1) == 0 or done == len(texts):
                console.print(f"  … {done:,}/{len(texts):,}")
            # gentle rate limit between chunks
            time.sleep(0.05)
        return _l2_normalize(np.vstack(vectors))
