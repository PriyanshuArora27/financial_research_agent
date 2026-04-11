"""QueryDecomposer — breaks a research query into focused subtasks."""

from __future__ import annotations

import json

from loguru import logger

from .base import BaseAgent, OllamaGenerationClient


class QueryDecomposer(BaseAgent):
    """Decompose a high-level research query into up to max_subtasks subtasks."""

    def __init__(
        self,
        gen_client: OllamaGenerationClient,
        max_subtasks: int = 4,
        context_window: int = 2048,
    ) -> None:
        super().__init__(gen_client=gen_client, context_window=context_window)
        self.max_subtasks = max_subtasks

    def decompose(self, query: str) -> tuple[list[str], int]:
        """Return (subtasks, n_llm_calls) for the given research query."""
        system_prompt = (
            f"You are a financial research assistant. "
            f"Break the research query into at most {self.max_subtasks} focused subtasks. "
            "Each subtask must be a specific, searchable question about financial data, "
            "risk factors, or metrics. "
            "Respond ONLY with a JSON array of strings, e.g. "
            '["subtask 1", "subtask 2"]'
        )
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": query},
        ]

        raw = self.gen_client.generate_json(messages, self.context_window)
        n_calls = 1

        subtasks: list[str]
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, list):
                subtasks = [str(s) for s in parsed[: self.max_subtasks] if s]
            elif isinstance(parsed, dict):
                # Handle {"subtasks": [...]} or {"subtask 1": "...", "subtask 2": "..."}
                extracted: list[str] = []
                for v in parsed.values():
                    if isinstance(v, list):
                        extracted.extend(str(s) for s in v if s)
                    elif isinstance(v, str) and v:
                        extracted.append(v)
                subtasks = extracted[: self.max_subtasks] if extracted else [query]
                if extracted:
                    logger.debug(f"Decomposer extracted {len(subtasks)} subtasks from dict JSON.")
                else:
                    logger.warning(f"Decomposer returned non-list JSON: {raw[:80]}")
            else:
                logger.warning(f"Decomposer returned non-list JSON: {raw[:80]}")
                subtasks = [query]
        except json.JSONDecodeError:
            logger.warning(f"Decomposer JSON parse failed: {raw[:80]}")
            subtasks = [query]

        if not subtasks:
            subtasks = [query]

        logger.debug(f"Decomposed into {len(subtasks)} subtasks.")
        return subtasks, n_calls
