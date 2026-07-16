"""FastAPI app for marketplace GenAI search demo."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src import ROOT
from src.api import pipeline as pipe

UI_DIR = ROOT / "ui"


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load indexes/models once at startup (first request stays fast)
    pipe.load_pipeline(with_dense=True, with_reranker=True)
    yield


app = FastAPI(
    title="Marketplace GenAI Search",
    description="BM25 + dense hybrid + query rewrite + cross-encoder rerank",
    version="0.1.0",
    lifespan=lifespan,
)


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=500)
    mode: Literal["bm25", "hybrid", "hybrid_rerank", "full"] = "full"
    top_k: int = Field(10, ge=1, le=50)


@app.get("/api/health")
def health():
    try:
        state = pipe.get_state()
        return {
            "status": "ok" if state.ready else "starting",
            "n_products": len(state.products),
            "dense": state.dense is not None,
            "reranker": state.reranker is not None,
            "load_error": state.load_error,
        }
    except RuntimeError:
        return {"status": "starting", "n_products": 0}


@app.get("/api/search")
def search_get(
    q: str = Query(..., min_length=1, max_length=500),
    mode: Literal["bm25", "hybrid", "hybrid_rerank", "full"] = "full",
    top_k: int = Query(10, ge=1, le=50),
):
    try:
        return pipe.search(q, mode=mode, top_k=top_k)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/search")
def search_post(body: SearchRequest):
    try:
        return pipe.search(body.query, mode=body.mode, top_k=body.top_k)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/")
def index():
    index_path = UI_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="UI not found")
    return FileResponse(index_path)


if UI_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(UI_DIR)), name="static")
