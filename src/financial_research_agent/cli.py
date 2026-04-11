"""CLI entry point for ``make research``."""

from __future__ import annotations

import sys
from pathlib import Path

from rich.console import Console
from rich.panel import Panel

from .agents.base import OllamaGenerationClient
from .config import get_settings
from .graph import run_pipeline
from .ingestion.embedder import OllamaEmbeddingClient
from .ingestion.store import ChromaDocumentStore
from .report import format_report

_DEFAULT_QUERY = (
    "What were the key financial highlights, year-over-year revenue changes, "
    "and main risk factors across the companies in the corpus?"
)


def main() -> None:
    """Run a research query and display the report with Rich."""
    console = Console()
    settings = get_settings()

    # Resolve paths relative to the working directory or project root
    chroma_dir = Path(settings.data.chroma_dir)
    if not chroma_dir.exists():
        console.print(
            f"[red]ChromaDB not found at {chroma_dir}. Run [bold]make ingest[/bold] first.[/red]"
        )
        sys.exit(1)

    query = " ".join(sys.argv[1:]).strip() or _DEFAULT_QUERY
    console.print(Panel(f"[bold cyan]Research Query[/bold cyan]\n{query}"))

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

    if store.count() == 0:
        console.print("[red]No documents indexed. Run [bold]make ingest[/bold] first.[/red]")
        sys.exit(1)

    with console.status("[bold green]Running research pipeline...[/bold green]"):
        report = run_pipeline(
            query=query,
            gen_client=gen_client,
            store=store,
            embedder=embedder,
            settings=settings,
        )

    rich_text = format_report(report)
    console.print(Panel(rich_text, title="Research Report"))


if __name__ == "__main__":
    main()
