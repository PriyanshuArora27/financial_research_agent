"""FastAPI async endpoint for the research pipeline."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any, AsyncGenerator

from fastapi import FastAPI, HTTPException
from loguru import logger
from pydantic import BaseModel

from .agents.base import OllamaGenerationClient
from .config import get_settings
from .graph import run_pipeline
from .ingestion.embedder import OllamaEmbeddingClient
from .ingestion.store import ChromaDocumentStore
from .report import ResearchReport

# ---------------------------------------------------------------------------
# App state
# ---------------------------------------------------------------------------

_gen_client: OllamaGenerationClient | None = None
_embedder: OllamaEmbeddingClient | None = None
_store: ChromaDocumentStore | None = None


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Initialise clients on startup and validate network policy."""
    global _gen_client, _embedder, _store

    settings = get_settings()
    _gen_client = OllamaGenerationClient(
        base_url=settings.ollama.base_url,
        model=settings.ollama.gen_model,
        temperature=settings.ollama.temperature,
        timeout=settings.ollama.timeout_seconds,
    )
    _embedder = OllamaEmbeddingClient(
        base_url=settings.ollama.base_url,
        model=settings.ollama.embed_model,
        timeout=settings.ollama.timeout_seconds,
    )
    _store = ChromaDocumentStore(persist_dir=settings.data.chroma_dir)
    logger.info(
        f"Server started. Docs indexed: {_store.count()}. Model: {settings.ollama.gen_model}."
    )
    yield
    logger.info("Server shutting down.")


app = FastAPI(
    title="Financial Research Agent",
    description="Offline multi-agent deep research pipeline for financial documents.",
    version="0.1.0",
    lifespan=lifespan,
)

# ---------------------------------------------------------------------------
# Request / response schemas
# ---------------------------------------------------------------------------


class ResearchRequest(BaseModel):
    query: str


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@app.post("/research", response_model=ResearchReport)
async def research(request: ResearchRequest) -> ResearchReport:
    """Run the full research pipeline and return a structured report."""
    if _gen_client is None or _embedder is None or _store is None:
        raise HTTPException(status_code=503, detail="Service not initialised.")
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="Query must not be empty.")

    settings = get_settings()
    try:
        report = run_pipeline(
            query=request.query,
            gen_client=_gen_client,
            store=_store,
            embedder=_embedder,
            settings=settings,
        )
    except Exception as exc:
        logger.exception(f"Pipeline error: {exc}")
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return report


@app.get("/health")
async def health() -> dict[str, Any]:
    """Return service health and index statistics."""
    settings = get_settings()
    docs_indexed = _store.count() if _store is not None else 0
    return {
        "status": "ok",
        "model": settings.ollama.gen_model,
        "docs_indexed": docs_indexed,
    }


@app.get("/docs_indexed")
async def docs_indexed() -> list[str]:
    """Return the list of ingested document names."""
    if _store is None:
        return []
    return _store.list_documents()
