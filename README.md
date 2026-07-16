# Marketplace Gen AI Search

Improve marketplace product search with hybrid retrieval and Gen AI — and **measure** the uplift on Amazon ESCI.

## Pipeline

```
User query
   ↓
Query understanding (rewrite / attributes)     [Phase 3]
   ↓
Hybrid retrieval: BM25 + dense vectors (RRF) [Phase 1–2]
   ↓
Cross-encoder rerank                         [Phase 4]
   ↓
Ranked products + pipeline trace             [Phase 5 demo]
```

## Results (5k products, 353 eval queries)

From `results/final.md`:

| System | NDCG@10 | MRR@10 | Recall@50 |
|--------|--------:|-------:|----------:|
| BM25 baseline | 0.680 | 0.872 | 0.833 |
| Hybrid (BM25+dense RRF) | 0.720 | 0.888 | 0.882 |
| Hybrid + cross-encoder | **0.728** | 0.872 | 0.865 |
| Full (rewrite + rerank) | **0.728** | 0.872 | 0.865 |

**Best NDCG@10:** hybrid + rerank (**+0.048** vs BM25).  
Rerank latency on this laptop ≈ **0.9–1.0 s/query** (CPU, free).

## Setup

```bash
cd marketplace-genai-search
python -m venv .venv

# Windows PowerShell
.\.venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

Optional `.env` (see `.env.example`):

```env
HF_TOKEN=...
GROQ_API_KEY=...          # for --qu-backend llm
LLM_PROVIDER=groq
```

## Run the demo UI

Requires Phase 1–2 indexes already built (`data/processed/`, `data/indexes/bm25`, `data/indexes/dense`).

```bash
.\.venv\Scripts\python.exe -m uvicorn src.api.app:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000 — first startup loads embedding + reranker models (can take 1–2 minutes).

## Reproduce eval

```bash
# Data (once)
python -m src.data.prepare_esci --max-products 5000 --max-eval-queries 500

# BM25 + dense + hybrid (+ rewrite / rerank)
python -m src.eval.evaluate --methods bm25 hybrid hybrid_rerank full --qu-backend heuristic --embed-backend local
```

## Project layout

```
src/
  data/         # ESCI download & subsample
  retrieval/    # BM25, dense, hybrid RRF, rewrite, rerank
  llm/          # query understanding + optional justifications
  eval/         # NDCG / MRR / Recall + slices
  api/          # FastAPI demo
ui/             # search UI
data/           # raw + processed + indexes (gitignored)
results/        # eval tables
```

## Failure taxonomy (what still breaks)

| Failure mode | Example | What helps / what doesn’t |
|--------------|---------|---------------------------|
| Exact keyword miss | rare SKU / model string | BM25 helps; rewrite rarely invents SKUs |
| Semantic / gift intent | “gift for someone who runs” | Dense helps; BM25 alone weak |
| Shipping / promo noise | “without paying for delivery” | Heuristic rewrite strips filler |
| Unit shorthand | `10gal`, `11 oz` | Heuristic expands units |
| Hard negatives in top-10 | close substitutes | Cross-encoder usually helps NDCG |
| Slow CPU rerank | ~1s/query | Expected on laptop; skip rerank mode for snappy demos |

## Hardware note

Designed for ~16GB RAM / CPU-only. Default demo catalog is **5k products**. Prefer cloud LLM APIs (Groq/OpenAI) over local LLMs.
