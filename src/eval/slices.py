"""Hard-query slices for Phase 3 eval."""

from __future__ import annotations

import re

import pandas as pd


def assign_slices(queries: pd.DataFrame) -> pd.DataFrame:
    """Add a `slices` column (list[str]) for hard-query analysis."""
    rows = []
    for row in queries.itertuples(index=False):
        q = str(row.query)
        tokens = re.findall(r"[a-z0-9]+", q.lower())
        labels: list[str] = []
        if len(tokens) <= 2:
            labels.append("short")
        if len(tokens) >= 6:
            labels.append("long")
        if any(t.isdigit() for t in tokens) or any(
            t in {"black", "white", "red", "blue", "xl", "small", "large", "wireless"} for t in tokens
        ):
            labels.append("attribute_heavy")
        # crude typo / noisy: repeated chars or very rare short tokens with digits mixed
        if re.search(r"(.)\1{2,}", q.lower()) or re.search(r"[a-z]{1,2}\d|\d[a-z]{1,2}", q.lower()):
            labels.append("noisy")
        if not labels:
            labels.append("standard")
        rows.append(labels)
    out = queries.copy()
    out["slices"] = rows
    return out


def filter_by_slice(queries: pd.DataFrame, slice_name: str) -> pd.DataFrame:
    q = assign_slices(queries)
    return q[q["slices"].apply(lambda xs: slice_name in xs)].copy()
