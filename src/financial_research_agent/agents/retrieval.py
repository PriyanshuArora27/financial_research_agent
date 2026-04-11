"""RetrievalAgent — retrieves relevant chunks for a subtask."""

from __future__ import annotations

from typing import Any

from loguru import logger

from ..tools.registry import ToolRegistry
from .base import BaseAgent, OllamaGenerationClient


class RetrievalAgent(BaseAgent):
    """Agent that calls the search_documents tool to retrieve relevant chunks."""

    def __init__(
        self,
        gen_client: OllamaGenerationClient,
        tool_registry: ToolRegistry,
        max_tool_calls: int = 3,
        context_window: int = 2048,
    ) -> None:
        super().__init__(
            gen_client=gen_client,
            tool_registry=tool_registry,
            max_tool_calls=max_tool_calls,
            context_window=context_window,
        )

    def run(self, subtask: str) -> tuple[list[dict[str, Any]], int]:
        """Return (retrieved_chunks, n_llm_calls) for the given subtask."""
        system_prompt = (
            "You are a financial document retrieval agent. "
            "Use the search_documents tool to find passages relevant to the given question. "
            "Call the tool with a precise search query derived from the question. "
            "After retrieving documents, you may call the tool again with a refined query "
            "if the results are insufficient."
        )
        _response, n_calls, tool_results = self.run_with_tools(system_prompt, subtask)

        chunks: list[dict[str, Any]] = []
        for tr in tool_results:
            if tr.get("tool") == "search_documents":
                result = tr.get("result")
                if isinstance(result, list):
                    chunks.extend(result)

        # Deduplicate by chunk_id
        seen: set[str] = set()
        unique_chunks: list[dict[str, Any]] = []
        for chunk in chunks:
            cid = str(chunk.get("chunk_id", ""))
            if cid not in seen:
                seen.add(cid)
                unique_chunks.append(chunk)

        logger.debug(f"RetrievalAgent: {len(unique_chunks)} unique chunks for subtask.")
        return unique_chunks, n_calls
