# Retrieval comparison

Generated: 2026-07-16T19:54:35.566209+00:00

| Metric | bm25_baseline | hybrid_rrf | hybrid_rerank | full_pipeline |
|--------|------:|------:|------:|------:|
| ndcg@10 | 0.6800 | 0.7200 | 0.7275 | 0.7275 |
| mrr@10 | 0.8722 | 0.8880 | 0.8719 | 0.8719 |
| recall@50 | 0.8325 | 0.8817 | 0.8651 | 0.8649 |
| map@10 | 0.5001 | 0.5373 | 0.5474 | 0.5474 |

## Hybrid vs BM25 delta

| Metric | Delta |
|--------|------:|
| ndcg@10 | +0.0400 |
| mrr@10 | +0.0159 |
| recall@50 | +0.0492 |
| map@10 | +0.0373 |

## Rerank vs hybrid delta

| Metric | Delta |
|--------|------:|
| ndcg@10 | +0.0076 |
| mrr@10 | -0.0162 |
| recall@50 | -0.0166 |
| map@10 | +0.0100 |

## Rewrite examples

- `$13 fidget toys without paying for delivery` → `$13 fidget toys` (heuristic)
- `1 dollar items free shipping` → `1 dollar items` (heuristic)
- `1 large white silk gardenia without stem` → `1 large white silk gardenia without stem` (heuristic)
- `10 by 6 inch vent cover` → `10 by 6 inch vent cover` (heuristic)
- `10gal white trash can without lid` → `10 gallon white trash can without lid` (heuristic)
- `10k gold ring without stones` → `10k gold ring without stones` (heuristic)
- `11 oz stainless steel shaker without strainer` → `11 ounce stainless steel shaker without strainer` (heuristic)
- `400 whetstone` → `400 whetstone` (heuristic)
