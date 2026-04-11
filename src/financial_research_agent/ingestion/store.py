"""ChromaDB document store with MMR re-ranking."""

from __future__ import annotations

from typing import Any, cast

import chromadb
from chromadb.config import Settings as ChromaSettings
from loguru import logger

try:
    import numpy as np
    from numpy.typing import NDArray

    _HAS_NUMPY = True
except ImportError:  # pragma: no cover
    _HAS_NUMPY = False


class ChromaDocumentStore:
    """Persistent Chroma collection that never pulls onnxruntime/CUDA."""

    def __init__(
        self,
        persist_dir: str,
        collection_name: str = "documents",
    ) -> None:
        self._client = chromadb.PersistentClient(
            path=persist_dir,
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self._collection = self._client.get_or_create_collection(
            name=collection_name,
            embedding_function=None,  # prevent onnxruntime pull
        )

    # ------------------------------------------------------------------
    # Write
    # ------------------------------------------------------------------

    def add(
        self,
        ids: list[str],
        embeddings: list[list[float]],
        documents: list[str],
        metadatas: list[dict[str, object]],
    ) -> None:
        """Insert documents with pre-computed embeddings."""
        self._collection.add(
            ids=ids,
            embeddings=cast(Any, embeddings),
            documents=documents,
            metadatas=cast(Any, metadatas),
        )
        logger.debug(f"Stored {len(ids)} chunks into ChromaDB.")

    # ------------------------------------------------------------------
    # Read
    # ------------------------------------------------------------------

    def count(self) -> int:
        """Return number of chunks in the collection."""
        return self._collection.count()

    def list_documents(self) -> list[str]:
        """Return sorted list of unique source document names."""
        if self._collection.count() == 0:
            return []
        results = self._collection.get(include=["metadatas"])
        doc_names: set[str] = set()
        for meta in results["metadatas"] or []:
            source = meta.get("source")
            if isinstance(source, str):
                doc_names.add(source)
        return sorted(doc_names)

    def query(
        self,
        query_embedding: list[float],
        top_k: int = 4,
    ) -> list[dict[str, object]]:
        """Return top_k nearest chunks by cosine similarity."""
        n = min(top_k, self._collection.count())
        if n == 0:
            return []
        results = self._collection.query(
            query_embeddings=[query_embedding],
            n_results=n,
            include=["documents", "metadatas", "distances", "embeddings"],
        )
        ids = (results.get("ids") or [[]])[0]
        docs = (results.get("documents") or [[]])[0]
        metas = (results.get("metadatas") or [[]])[0]
        dists = (results.get("distances") or [[]])[0]
        embs = (results.get("embeddings") or [[]])[0]

        chunks: list[dict[str, object]] = []
        for i, chunk_id in enumerate(ids):
            chunks.append(
                {
                    "id": chunk_id,
                    "document": docs[i],
                    "metadata": metas[i],
                    "distance": dists[i],
                    "embedding": list(embs[i]) if len(embs) > i else None,
                }
            )
        return chunks

    def mmr_query(
        self,
        query_embedding: list[float],
        top_k: int = 4,
        mmr_lambda: float = 0.5,
        fetch_k: int = 20,
    ) -> list[dict[str, object]]:
        """MMR re-ranked query for diversity + relevance."""
        if not _HAS_NUMPY:
            return self.query(query_embedding, top_k)

        fetch_k = min(fetch_k, self._collection.count())
        if fetch_k == 0:
            return []

        candidates = self.query(query_embedding, top_k=fetch_k)
        if len(candidates) <= top_k:
            return candidates

        import numpy as np  # noqa: PLC0415

        q_vec: NDArray[np.float64] = np.array(query_embedding, dtype=np.float64)
        q_norm = np.linalg.norm(q_vec) + 1e-9

        selected: list[int] = []
        for _ in range(top_k):
            best_idx = -1
            best_score = -float("inf")
            for i, cand in enumerate(candidates):
                if i in selected:
                    continue
                emb = cand.get("embedding")
                c_vec: NDArray[np.float64] = (
                    np.array(emb, dtype=np.float64) if emb is not None else np.zeros_like(q_vec)
                )
                c_norm = np.linalg.norm(c_vec) + 1e-9
                relevance = float(np.dot(q_vec, c_vec) / (q_norm * c_norm))

                if selected:
                    redundancy = max(
                        (
                            float(
                                np.dot(
                                    c_vec,
                                    np.array(candidates[j]["embedding"], dtype=np.float64),
                                )
                                / (
                                    c_norm
                                    * (
                                        np.linalg.norm(
                                            np.array(candidates[j]["embedding"], dtype=np.float64)
                                        )
                                        + 1e-9
                                    )
                                )
                            )
                            for j in selected
                            if candidates[j].get("embedding") is not None
                        ),
                        default=0.0,
                    )
                else:
                    redundancy = 0.0

                score = mmr_lambda * relevance - (1 - mmr_lambda) * redundancy
                if score > best_score:
                    best_score = score
                    best_idx = i

            if best_idx >= 0:
                selected.append(best_idx)

        return [candidates[i] for i in selected]
