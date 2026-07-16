# Final pipeline results

Generated: 2026-07-16T19:54:35.569634+00:00

## Quality

| Metric | bm25_baseline | hybrid_rrf | hybrid_rerank | full_pipeline |
|--------|------:|------:|------:|------:|
| ndcg@10 | 0.6800 | 0.7200 | 0.7275 | 0.7275 |
| mrr@10 | 0.8722 | 0.8880 | 0.8719 | 0.8719 |
| recall@50 | 0.8325 | 0.8817 | 0.8651 | 0.8649 |
| map@10 | 0.5001 | 0.5373 | 0.5474 | 0.5474 |

## Uplift vs BM25 baseline

Best system by NDCG@10: **hybrid_rerank**

| System | Δ NDCG@10 | Δ MRR@10 | Δ Recall@50 |
|--------|----------:|---------:|------------:|
| hybrid_rrf | +0.0400 | +0.0159 | +0.0492 |
| hybrid_rerank | +0.0475 | -0.0003 | +0.0327 |
| full_pipeline | +0.0475 | -0.0003 | +0.0324 |

## Latency (CPU)

| System | avg total ms | avg retrieve ms | avg rerank ms |
|--------|-------------:|----------------:|--------------:|
| hybrid_rerank | 947.1 | 12.5 | 934.6 |
| full_pipeline | 948.4 | 18.6 | 929.8 |

Cost: cross-encoder rerank is local/free. LLM justifications (optional) cost ~1 chat call per query when enabled.
