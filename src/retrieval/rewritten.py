"""Retriever wrapper that rewrites queries before calling a base retriever."""

from __future__ import annotations

from src.llm.query_understanding import QueryUnderstandingService


class RewrittenRetriever:
    """
    Runs query understanding, then searches with the rewritten retrieval query.
    Optionally brand-boosts results that mention the extracted brand in title/text.
    """

    def __init__(
        self,
        base,
        understanding: QueryUnderstandingService | None = None,
        *,
        products=None,
        brand_boost: float = 0.15,
    ):
        self.base = base
        self.understanding = understanding or QueryUnderstandingService(backend="auto")
        self.products = products
        self.brand_boost = brand_boost
        self.last_traces: list[dict] = []

        self._pid_to_text: dict[str, str] = {}
        if products is not None:
            for row in products.itertuples(index=False):
                pid = str(row.product_id)
                title = str(getattr(row, "product_title", "") or "")
                brand = str(getattr(row, "product_brand", "") or "")
                self._pid_to_text[pid] = f"{title} {brand}".lower()

    def search(self, query: str, top_k: int = 50) -> list[tuple[str, float]]:
        return self.search_many([query], top_k=top_k)[0]

    def search_many(self, queries: list[str], top_k: int = 50) -> list[list[tuple[str, float]]]:
        understandings = self.understanding.understand_many(queries)
        rewritten = [u.retrieval_query() for u in understandings]
        ranked = self.base.search_many(rewritten, top_k=top_k)

        self.last_traces = []
        out: list[list[tuple[str, float]]] = []
        for u, hits in zip(understandings, ranked, strict=True):
            boosted = self._maybe_boost_brand(hits, u.brand)
            out.append(boosted)
            self.last_traces.append(
                {
                    "original": u.original_query,
                    "rewritten": u.retrieval_query(),
                    "brand": u.brand,
                    "attributes": u.attributes,
                    "backend": u.backend,
                }
            )
        return out

    def _maybe_boost_brand(
        self, hits: list[tuple[str, float]], brand: str
    ) -> list[tuple[str, float]]:
        if not brand or not self._pid_to_text:
            return hits
        b = brand.lower()
        rescored: list[tuple[str, float]] = []
        for pid, score in hits:
            text = self._pid_to_text.get(pid, "")
            if b in text:
                score = float(score) * (1.0 + self.brand_boost)
            rescored.append((pid, score))
        rescored.sort(key=lambda x: x[1], reverse=True)
        return rescored
