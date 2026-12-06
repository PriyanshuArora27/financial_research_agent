"""CalculationAgent — computes period changes and financial ratios."""

from __future__ import annotations

from typing import Any

from loguru import logger

from ..tools.financial_ratios import analyze_financial_ratios
from ..tools.registry import ToolRegistry
from .base import BaseAgent, OllamaGenerationClient


class CalculationAgent(BaseAgent):
    """Agent for financial calculations and deterministic ratio analysis."""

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
        """Compute period changes and deterministic financial ratios."""
        if not metrics:
            return [], 0

        metrics_summary = "\n".join(
            f"- {m.get('name', 'unknown')}: {m.get('value', 0)} "
            f"{m.get('unit', '')} ({m.get('period', '')})"
            for m in metrics[:12]
        )

        system_prompt = (
            "You are a financial calculation agent. "
            "Identify financial metrics that can be compared across periods "
            "and calculate year-over-year changes using calculate_metric. "
            "Only calculate meaningful comparisons supported by the inputs."
        )

        user_message = (
            f"Compute period-over-period changes for these metrics:\n\n"
            f"{metrics_summary}"
        )

        _response, n_calls, tool_results = self.run_with_tools(
            system_prompt, user_message
        )

        calculations: list[dict[str, Any]] = [
            tr["result"]
            for tr in tool_results
            if tr.get("tool") == "calculate_metric"
            and isinstance(tr.get("result"), dict)
        ]

        ratio_results = analyze_financial_ratios(metrics)

        valid_ratio_results = [
            result
            for result in ratio_results
            if result.get("status") == "calculated"
        ]

        for result in valid_ratio_results:
            result["calculation_type"] = "financial_ratio"

        calculations.extend(valid_ratio_results)

        logger.debug(
            f"CalculationAgent: {len(calculations)} total calculations "
            f"including {len(valid_ratio_results)} calculated financial ratios."
        )

        return calculations, n_calls
