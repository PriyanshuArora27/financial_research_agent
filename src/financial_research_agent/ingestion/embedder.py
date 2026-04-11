"""Ollama embedding client."""

from __future__ import annotations

import httpx

from ..network_guard import NetworkGuard


class OllamaEmbeddingClient:
    """Generate text embeddings via the Ollama /api/embeddings endpoint."""

    def __init__(self, base_url: str, model: str, timeout: int = 120) -> None:
        NetworkGuard.validate_url(base_url)
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout

    def embed_one(self, text: str) -> list[float]:
        """Return the embedding vector for a single text string."""
        response = httpx.post(
            f"{self.base_url}/api/embeddings",
            json={"model": self.model, "prompt": text},
            timeout=self.timeout,
        )
        response.raise_for_status()
        data: dict[str, object] = response.json()
        embedding = data.get("embedding")
        if not isinstance(embedding, list):
            raise ValueError(f"Unexpected embedding response: {data}")
        return [float(x) for x in embedding]

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Return embedding vectors for a list of texts."""
        return [self.embed_one(text) for text in texts]
