"""Evaluation harness: retrieval precision, claim grounding, and latency."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from loguru import logger

from .agents.base import OllamaGenerationClient
from .config import get_settings
from .graph import run_pipeline
from .ingestion.embedder import OllamaEmbeddingClient
from .ingestion.store import ChromaDocumentStore

# ---------------------------------------------------------------------------
# Evaluation queries with known relevant keywords
# ---------------------------------------------------------------------------

_EVAL_QUERIES: list[dict[str, Any]] = [
    {
        "query": "What was the revenue growth rate year-over-year?",
        "keywords": ["revenue", "growth", "year-over-year", "million"],
    },
    {
        "query": "What are the main risk factors for these companies?",
        "keywords": ["risk", "regulatory", "market", "operational"],
    },
    {
        "query": "How did net income change compared to the prior year?",
        "keywords": ["net income", "earnings", "prior", "growth"],
    },
]


def _keyword_precision(chunks: list[dict[str, Any]], keywords: list[str]) -> float:
    """Fraction of retrieved chunks containing at least one keyword."""
    if not chunks:
        return 0.0
    hits = sum(
        1 for c in chunks if any(kw.lower() in str(c.get("text", "")).lower() for kw in keywords)
    )
    return hits / len(chunks)


def run_eval(
    gen_client: OllamaGenerationClient,
    store: ChromaDocumentStore,
    embedder: OllamaEmbeddingClient,
    eval_dir: Path,
    settings: Any,
) -> dict[str, Any]:
    """Run the evaluation suite and return a results dict."""
    eval_dir.mkdir(parents=True, exist_ok=True)

    precisions: list[float] = []
    grounding_rates: list[float] = []
    latencies: list[float] = []
    tool_successes: list[bool] = []

    for item in _EVAL_QUERIES:
        query: str = item["query"]
        keywords: list[str] = item["keywords"]
        logger.info(f"Evaluating: {query}")

        # --- pipeline latency + tool success ---
        t0 = time.monotonic()
        report = None
        try:
            report = run_pipeline(
                query=query,
                gen_client=gen_client,
                store=store,
                embedder=embedder,
                settings=settings,
            )
            latencies.append(time.monotonic() - t0)
            # Tool success: pipeline made at least one LLM call
            tool_successes.append(report.agent_calls > 0)
        except Exception as exc:
            logger.error(f"Pipeline failed for {query!r}: {exc}")
            latencies.append(time.monotonic() - t0)
            tool_successes.append(False)

        # --- retrieval precision (independent of pipeline) ---
        try:
            chunks_for_query = store.mmr_query(
                query_embedding=embedder.embed_one(query),
                top_k=4,
            )
            precision = _keyword_precision(
                [{"text": str(c.get("document", ""))} for c in chunks_for_query],
                keywords,
            )
            precisions.append(precision)
        except Exception as exc:
            logger.error(f"Precision eval failed for {query!r}: {exc}")
            precisions.append(0.0)

        # --- claim grounding rate ---
        if report is not None:
            claims = report.claims
            if claims:
                grounding = sum(1 for c in claims if c.validated) / len(claims)
            else:
                grounding = 1.0  # vacuously true — no ungrounded claims
            grounding_rates.append(grounding)
        else:
            grounding_rates.append(0.0)

    results: dict[str, Any] = {
        "retrieval_precision_at_4": round(sum(precisions) / len(precisions), 3)
        if precisions
        else 0.0,
        "claim_grounding_rate": round(sum(grounding_rates) / len(grounding_rates), 3)
        if grounding_rates
        else 0.0,
        "tool_call_success_rate": round(sum(tool_successes) / len(tool_successes), 3)
        if tool_successes
        else 0.0,
        "avg_latency_seconds": round(sum(latencies) / len(latencies), 1) if latencies else 0.0,
        "per_query": [
            {
                "query": _EVAL_QUERIES[i]["query"],
                "precision": precisions[i] if i < len(precisions) else 0.0,
                "grounding_rate": grounding_rates[i] if i < len(grounding_rates) else 0.0,
                "tool_success": tool_successes[i] if i < len(tool_successes) else False,
                "latency_seconds": latencies[i] if i < len(latencies) else 0.0,
            }
            for i in range(len(_EVAL_QUERIES))
        ],
    }

    output_path = eval_dir / "results.json"
    output_path.write_text(json.dumps(results, indent=2))
    logger.info(f"Evaluation results written to {output_path}")
    return results


def main() -> None:
    """Entry point for ``make eval``."""
    import sys

    settings = get_settings()
    chroma_dir = Path(settings.data.chroma_dir)
    eval_dir = Path(settings.data.eval_dir)

    if not chroma_dir.exists():
        print(f"ChromaDB not found at {chroma_dir}. Run 'make ingest' first.")
        sys.exit(1)

    gen_client = OllamaGenerationClient(
        base_url=settings.ollama.base_url,
        model=settings.ollama.gen_model,
        temperature=settings.ollama.temperature,
        timeout=settings.ollama.timeout_seconds,
    )
    embedder = OllamaEmbeddingClient(
        base_url=settings.ollama.base_url,
        model=settings.ollama.embed_model,
        timeout=settings.ollama.timeout_seconds,
    )
    store = ChromaDocumentStore(persist_dir=str(chroma_dir))

    results = run_eval(
        gen_client=gen_client,
        store=store,
        embedder=embedder,
        eval_dir=eval_dir,
        settings=settings,
    )

    print("\n=== Evaluation Results ===")
    print(f"Retrieval precision@4:  {results['retrieval_precision_at_4']:.3f}  (target >0.70)")
    print(f"Claim grounding rate:   {results['claim_grounding_rate']:.3f}  (target >0.65)")
    print(f"Tool call success rate: {results['tool_call_success_rate']:.3f}  (target >0.80)")
    print(f"Avg latency (seconds):  {results['avg_latency_seconds']:.1f}   (target <180s)")
    print(f"\nFull results: {eval_dir}/results.json")


if __name__ == "__main__":
    main()
