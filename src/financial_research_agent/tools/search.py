"""search_documents tool implementation."""

from __future__ import annotations

from typing import Any

from ..ingestion.embedder import OllamaEmbeddingClient
from ..ingestion.store import ChromaDocumentStore


def _get_meta(chunk: dict[str, Any], key: str) -> Any:
    """Safely retrieve a key from the chunk's metadata dict."""
    meta = chunk.get("metadata")
    if isinstance(meta, dict):
        return meta.get(key)
    return None


SEARCH_TOOL_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "query": {
            "type": "string",
            "description": "Search query to find relevant financial document passages.",
        },
        "top_k": {
            "type": "integer",
            "description": "Maximum number of results to return.",
            "default": 4,
        },
        "doc_filter": {
            "type": "string",
            "description": "Optional document name substring to restrict search.",
        },
    },
    "required": ["query"],
}


def make_search_fn(
    store: ChromaDocumentStore,
    embedder: OllamaEmbeddingClient,
    mmr_lambda: float = 0.5,
) -> Any:
    """Return a search_documents callable bound to the given store and embedder."""

    def search_documents(
        query: str,
        top_k: int = 4,
        doc_filter: str | None = None,
    ) -> list[dict[str, Any]]:
        """Search the financial document corpus for passages relevant to a query."""
        query_emb = embedder.embed_one(query)
        chunks = store.mmr_query(
            query_embedding=query_emb,
            top_k=top_k,
            mmr_lambda=mmr_lambda,
        )
        if doc_filter:
            chunks = [
                c for c in chunks if doc_filter.lower() in str(_get_meta(c, "source")).lower()
            ]
        return [
            {
                "chunk_id": str(c["id"]),
                "text": str(c["document"]),
                "source": str(_get_meta(c, "source")),
                "page": int(_get_meta(c, "page") or 0),
                "score": float(1.0 - float(str(c.get("distance", 0.0)))),
            }
            for c in chunks
        ]

    return search_documents
