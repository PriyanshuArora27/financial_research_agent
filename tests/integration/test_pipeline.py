"""Integration tests — require a live Ollama instance on localhost:11434."""

from __future__ import annotations

import pytest

from financial_research_agent.agents.base import OllamaGenerationClient
from financial_research_agent.config import get_settings
from financial_research_agent.graph import run_pipeline
from financial_research_agent.ingestion.embedder import OllamaEmbeddingClient
from financial_research_agent.ingestion.store import ChromaDocumentStore


@pytest.fixture(scope="module")
def settings():  # type: ignore[return]
    return get_settings()


@pytest.fixture(scope="module")
def gen_client(settings):  # type: ignore[return]
    return OllamaGenerationClient(
        base_url=settings.ollama.base_url,
        model=settings.ollama.gen_model,
        temperature=settings.ollama.temperature,
        timeout=settings.ollama.timeout_seconds,
    )


@pytest.fixture(scope="module")
def embedder(settings):  # type: ignore[return]
    return OllamaEmbeddingClient(
        base_url=settings.ollama.base_url,
        model=settings.ollama.embed_model,
        timeout=settings.ollama.timeout_seconds,
    )


@pytest.fixture(scope="module")
def store(settings):  # type: ignore[return]
    return ChromaDocumentStore(persist_dir=settings.data.chroma_dir)


@pytest.mark.integration
def test_ollama_health(gen_client: OllamaGenerationClient) -> None:
    """Verify Ollama responds to a basic generation request."""
    response = gen_client.generate([{"role": "user", "content": "Say 'hello'"}])
    assert isinstance(response, str)
    assert len(response) > 0


@pytest.mark.integration
def test_embedding_shape(embedder: OllamaEmbeddingClient) -> None:
    """Embedding should return a non-empty float vector."""
    emb = embedder.embed_one("test embedding query")
    assert isinstance(emb, list)
    assert len(emb) > 0
    assert all(isinstance(x, float) for x in emb)


@pytest.mark.integration
def test_full_pipeline(
    gen_client: OllamaGenerationClient,
    store: ChromaDocumentStore,
    embedder: OllamaEmbeddingClient,
    settings: object,
) -> None:
    """End-to-end pipeline smoke test (requires ingested documents)."""
    if store.count() == 0:
        pytest.skip("No documents indexed — run 'make ingest' first.")

    report = run_pipeline(
        query="What were the key financial highlights?",
        gen_client=gen_client,
        store=store,
        embedder=embedder,
        settings=settings,  # type: ignore[arg-type]
    )
    assert report.query == "What were the key financial highlights?"
    assert report.agent_calls > 0
    assert report.latency_seconds > 0
