"""Marketplace query understanding: structured intent + rewrite."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from functools import lru_cache

from rich.console import Console

console = Console()

SYSTEM_PROMPT = """You are a marketplace search query understanding engine.
Given a shopper query, return ONLY valid JSON with this schema:
{
  "rewritten_query": "clean keyword query for product search",
  "brand": "brand name or empty string",
  "category": "product category guess or empty string",
  "attributes": ["color", "size", "material", "..."],
  "price_min": null,
  "price_max": null,
  "intent": "short phrase describing what user wants"
}
Rules:
- Fix typos in rewritten_query when obvious.
- Keep product-critical tokens (brand, model, size).
- Do not invent brands not implied by the query.
- price_min/price_max are numbers in the query's currency units, or null.
"""


@dataclass
class QueryUnderstanding:
    original_query: str
    rewritten_query: str
    brand: str = ""
    category: str = ""
    attributes: list[str] = field(default_factory=list)
    price_min: float | None = None
    price_max: float | None = None
    intent: str = ""
    backend: str = "heuristic"

    def retrieval_query(self) -> str:
        """Query string passed to BM25/dense retrievers."""
        parts = [self.rewritten_query or self.original_query]
        if self.brand and self.brand.lower() not in parts[0].lower():
            parts.append(self.brand)
        for attr in self.attributes:
            if attr and attr.lower() not in parts[0].lower():
                parts.append(attr)
        return " ".join(parts).strip()

    def to_dict(self) -> dict:
        return asdict(self)


_COLOR = {
    "black",
    "white",
    "red",
    "blue",
    "green",
    "yellow",
    "pink",
    "purple",
    "orange",
    "brown",
    "grey",
    "gray",
    "silver",
    "gold",
}
_SIZE = {"xs", "s", "m", "l", "xl", "xxl", "small", "medium", "large"}
_TYPO_MAP = {
    "earbud": "earbuds",
    "ear buds": "earbuds",
    "head phone": "headphones",
    "head phones": "headphones",
    "iphone charger": "iphone charger cable",
    "wireles": "wireless",
    "wirless": "wireless",
    "nois": "noise",
    "canceling": "cancelling",
    "sneeker": "sneaker",
    "sneekers": "sneakers",
    "runing": "running",
    "runnung": "running",
}

# Marketplace filler / shipping noise that hurts lexical match
_NOISE_PHRASES = [
    r"\bwithout paying for delivery\b",
    r"\bfree shipping\b",
    r"\bfast delivery\b",
    r"\bprime\b",
    r"\bbuy online\b",
    r"\bbest seller\b",
]

_UNIT_EXPAND = [
    (r"\b(\d+)\s*gal\b", r"\1 gallon"),
    (r"\b(\d+)\s*oz\b", r"\1 ounce"),
    (r"\b(\d+)\s*in\b", r"\1 inch"),
    (r"\b(\d+)\s*ft\b", r"\1 foot"),
    (r"\b(\d+)\s*pk\b", r"\1 pack"),
    (r"\b(\d+)\s*ct\b", r"\1 count"),
]


def _heuristic_understand(query: str) -> QueryUnderstanding:
    original = query
    q = " ".join(query.strip().lower().split())
    for bad, good in _TYPO_MAP.items():
        q = re.sub(rf"\b{re.escape(bad)}\b", good, q)
    for pat in _NOISE_PHRASES:
        q = re.sub(pat, " ", q)
    for pat, repl in _UNIT_EXPAND:
        q = re.sub(pat, repl, q)
    q = re.sub(r"\s+", " ", q).strip()

    tokens = re.findall(r"[a-z0-9]+", q)
    attributes: list[str] = []
    for t in tokens:
        if t in _COLOR or t in _SIZE:
            attributes.append(t)
        if re.fullmatch(r"\d{2,4}", t):
            attributes.append(t)

    price_min = price_max = None
    m = re.search(r"(?:under|below|less than)\s*\$?\s*(\d+(?:\.\d+)?)", q)
    if m:
        price_max = float(m.group(1))
    m = re.search(r"(?:over|above|more than)\s*\$?\s*(\d+(?:\.\d+)?)", q)
    if m:
        price_min = float(m.group(1))
    m = re.search(r"\$?\s*(\d+(?:\.\d+)?)\s*[-–to]+\s*\$?\s*(\d+(?:\.\d+)?)", q)
    if m:
        price_min, price_max = float(m.group(1)), float(m.group(2))
    # leading $13 style budget cue
    m = re.match(r"^\$?\s*(\d+(?:\.\d+)?)\b", original.strip())
    if m and price_max is None:
        price_max = float(m.group(1))

    brand = ""
    for raw in original.split():
        if raw[:1].isupper() and raw.isalpha() and len(raw) > 2:
            brand = raw
            break

    # Synonym / attribute expansion into retrieval string
    expanded = q
    if "wireless" in tokens and "bluetooth" not in tokens:
        expanded = f"{expanded} bluetooth"
    if any(t in {"earbud", "earbuds"} for t in tokens) and "headphones" not in tokens:
        expanded = f"{expanded} earbuds"
    if "tank" in tokens or "tanks" in tokens:
        expanded = f"{expanded} aquarium"

    return QueryUnderstanding(
        original_query=original,
        rewritten_query=expanded.strip(),
        brand=brand,
        category="",
        attributes=sorted(set(attributes)),
        price_min=price_min,
        price_max=price_max,
        intent="product_search",
        backend="heuristic",
    )


def _parse_llm_json(query: str, raw: str) -> QueryUnderstanding:
    data = json.loads(raw)
    attrs = data.get("attributes") or []
    if isinstance(attrs, str):
        attrs = [attrs]
    return QueryUnderstanding(
        original_query=query,
        rewritten_query=str(data.get("rewritten_query") or query).strip(),
        brand=str(data.get("brand") or "").strip(),
        category=str(data.get("category") or "").strip(),
        attributes=[str(a).strip() for a in attrs if str(a).strip()],
        price_min=_as_float(data.get("price_min")),
        price_max=_as_float(data.get("price_max")),
        intent=str(data.get("intent") or "").strip(),
        backend="llm",
    )


def _as_float(v) -> float | None:
    if v is None or v == "":
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


class QueryUnderstandingService:
    def __init__(self, *, backend: str = "auto", provider: str | None = None, model: str | None = None):
        """
        backend: auto | llm | heuristic
        auto tries LLM, falls back to heuristic on failure.
        """
        self.backend = backend
        self.provider = provider
        self.model = model
        self._llm = None
        self._cache: dict[str, QueryUnderstanding] = {}

    def _get_llm(self):
        if self._llm is None:
            from src.llm.client import LLMClient

            self._llm = LLMClient(provider=self.provider, model=self.model)
        return self._llm

    def understand(self, query: str) -> QueryUnderstanding:
        key = query.strip()
        if key in self._cache:
            return self._cache[key]

        if self.backend == "heuristic":
            result = _heuristic_understand(query)
        elif self.backend == "llm":
            result = self._understand_llm(query)
        else:
            try:
                result = self._understand_llm(query)
            except Exception as exc:  # noqa: BLE001
                console.print(f"[yellow]LLM understand failed[/yellow] ({exc}); using heuristic")
                result = _heuristic_understand(query)

        self._cache[key] = result
        return result

    def _understand_llm(self, query: str) -> QueryUnderstanding:
        llm = self._get_llm()
        raw = llm.chat_json(SYSTEM_PROMPT, f"Query: {query}")
        result = _parse_llm_json(query, raw)
        result.backend = f"llm:{llm.config.provider}/{llm.config.model}"
        return result

    def understand_many(self, queries: list[str]) -> list[QueryUnderstanding]:
        return [self.understand(q) for q in queries]


@lru_cache(maxsize=1)
def default_service() -> QueryUnderstandingService:
    return QueryUnderstandingService(backend="auto")
