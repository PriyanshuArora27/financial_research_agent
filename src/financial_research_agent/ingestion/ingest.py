"""Ingestion script: load, split, embed, and store documents into ChromaDB."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

from loguru import logger

from ..config import get_settings
from ..ingestion.embedder import OllamaEmbeddingClient
from ..ingestion.loaders import load_file
from ..ingestion.splitter import RecursiveCharacterTextSplitter
from ..ingestion.store import ChromaDocumentStore


def ingest_corpus(
    corpus_dir: Path,
    chroma_dir: Path,
    embedder: OllamaEmbeddingClient,
    chunk_size: int = 400,
    chunk_overlap: int = 60,
    max_docs: int | None = None,
    max_chunks: int | None = None,
) -> int:
    """Ingest all supported files from corpus_dir into ChromaDB.

    Returns the total number of chunks stored.
    """
    store = ChromaDocumentStore(persist_dir=str(chroma_dir))
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)

    supported = {".pdf", ".txt", ".md"}
    files = sorted(p for p in corpus_dir.iterdir() if p.is_file() and p.suffix.lower() in supported)
    if not files:
        logger.warning(f"No supported files found in {corpus_dir}")
        return 0

    if max_docs is not None:
        files = files[:max_docs]

    total_chunks = 0
    for file_path in files:
        logger.info(f"Loading {file_path.name}...")
        docs = load_file(file_path)
        if not docs:
            logger.warning(f"No content extracted from {file_path.name}")
            continue

        texts = [d.content for d in docs]
        metadatas = [d.metadata for d in docs]
        chunks = splitter.split_documents(texts, metadatas)  # type: ignore[arg-type]

        if max_chunks is not None:
            chunks = chunks[: max_chunks - total_chunks]
            if not chunks:
                break

        ids: list[str] = []
        embeddings: list[list[float]] = []
        documents: list[str] = []
        chunk_metadatas: list[dict[str, object]] = []

        for chunk in chunks:
            chunk_hash = hashlib.sha256(
                (str(chunk.metadata.get("source", "")) + chunk.text).encode()
            ).hexdigest()[:16]
            chunk_id = f"{chunk.metadata.get('source', 'doc')}_{chunk_hash}"
            ids.append(chunk_id)
            documents.append(chunk.text)
            chunk_metadatas.append(chunk.metadata)

        logger.info(f"Embedding {len(ids)} chunks from {file_path.name}...")
        embeddings = embedder.embed_batch([c.text for c in chunks])

        store.add(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=chunk_metadatas,
        )
        total_chunks += len(ids)
        logger.info(f"Stored {len(ids)} chunks from {file_path.name}.")

    logger.info(f"Ingestion complete. Total chunks stored: {total_chunks}")
    return total_chunks


def main() -> None:
    """Entry point for ``make ingest``."""
    settings = get_settings()

    smoke = settings.smoke_test.enabled
    max_docs = settings.smoke_test.max_docs if smoke else None
    max_chunks = settings.smoke_test.max_chunks if smoke else None

    corpus_dir = Path(settings.data.corpus_dir)
    chroma_dir = Path(settings.data.chroma_dir)

    if not corpus_dir.exists():
        print(f"Corpus directory {corpus_dir} does not exist. Run 'make generate' first.")
        sys.exit(1)

    embedder = OllamaEmbeddingClient(
        base_url=settings.ollama.base_url,
        model=settings.ollama.embed_model,
        timeout=settings.ollama.timeout_seconds,
    )

    total = ingest_corpus(
        corpus_dir=corpus_dir,
        chroma_dir=chroma_dir,
        embedder=embedder,
        chunk_size=settings.retrieval.chunk_size,
        chunk_overlap=settings.retrieval.chunk_overlap,
        max_docs=max_docs,
        max_chunks=max_chunks,
    )
    print(f"Ingested {total} chunks into ChromaDB at {chroma_dir}/")


if __name__ == "__main__":
    main()
