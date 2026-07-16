"""Optional LLM rerank justifications for top results (demo / UI)."""

from __future__ import annotations

import json

from src.llm.client import LLMClient

SYSTEM = """You explain marketplace search rankings briefly.
Return ONLY JSON: {"items":[{"product_id":"...","reason":"one short sentence"}]}
Reasons must be grounded in the product title vs the query. No hype."""


class LLMJustifier:
    def __init__(self, provider: str | None = None, model: str | None = None):
        self.client = LLMClient(provider=provider, model=model)

    def justify(
        self,
        query: str,
        ranked: list[tuple[str, float]],
        pid_to_text: dict[str, str],
    ) -> dict[str, str]:
        payload = [
            {"product_id": pid, "title": pid_to_text.get(pid, "")[:180], "score": round(score, 4)}
            for pid, score in ranked
        ]
        user = f"Query: {query}\nResults: {json.dumps(payload)}"
        try:
            raw = self.client.chat_json(SYSTEM, user)
            data = json.loads(raw)
            items = data.get("items") or []
            return {
                str(it.get("product_id")): str(it.get("reason") or "").strip()
                for it in items
                if it.get("product_id")
            }
        except Exception:  # noqa: BLE001
            return {}
