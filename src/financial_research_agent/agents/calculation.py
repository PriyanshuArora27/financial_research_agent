"""CalculationAgent — computes derived metrics from extracted data."""

from __future__ import annotations

from typing import Any

from loguru import logger

from ..tools.registry import ToolRegistry
from .base import BaseAgent, OllamaGenerationClient


class CalculationAgent(BaseAgent):
    """Agent that calls calculate_metric to derive percentage changes and ratios."""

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

    def run(
        self,
        metrics: list[dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], int]:
        """Compute derived calculations from extracted metrics.

        Returns
        -------
        (calculations, n_llm_calls)
        """
        if not metrics:
            return [], 0

        metrics_summary = "\n".join(
            f"- {m.get('name', 'unknown')}: {m.get('value', 0)} {m.get('unit', '')} "
            f"({m.get('period', '')})"
            for m in metrics[:12]
        )

        system_prompt = (
            "You are a financial calculation agent. "
            "Given the extracted financial metrics, identify pairs of metrics that can be "
            "compared across periods (e.g. revenue 2024 vs 2023) and compute "
            "year-over-year changes using the calculate_metric tool. "
            "Call calculate_metric for each meaningful comparison you identify."
        )
        user_message = f"Compute period-over-period changes for these metrics:\n\n{metrics_summary}"

        _response, n_calls, tool_results = self.run_with_tools(system_prompt, user_message)

        calculations: list[dict[str, Any]] = [
            tr["result"]
            for tr in tool_results
            if tr.get("tool") == "calculate_metric" and isinstance(tr.get("result"), dict)
        ]

        logger.debug(f"CalculationAgent: {len(calculations)} calculations produced.")
        return calculations, n_calls
