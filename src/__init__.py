"""Project paths and default config."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
INDEX_DIR = DATA_DIR / "indexes"
RESULTS_DIR = ROOT / "results"

# Subsample defaults tuned for a 16GB laptop
DEFAULT_LOCALE = "us"
DEFAULT_MAX_PRODUCTS = 15_000
DEFAULT_MAX_EVAL_QUERIES = 500
DEFAULT_TOP_K = 50
DEFAULT_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
DEFAULT_RRF_K = 60
DEFAULT_RERANK_CANDIDATES = 50
# BGE asymmetric retrieval: prefix queries (not documents)
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

# ESCI label → graded relevance for NDCG
ESCI_TO_RELEVANCE = {
    "E": 3,  # Exact
    "S": 2,  # Substitute
    "C": 1,  # Complement
    "I": 0,  # Irrelevant
}

HF_DATASET = "milistu/amazon-esci-data"
