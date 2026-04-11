"""ExtractionAgent — extracts structured financial data from retrieved chunks."""

from __future__ import annotations

import json
from typing import Any

from loguru import logger

from ..tools.registry import ToolRegistry
from .base import BaseAgent, OllamaGenerationClient


class ExtractionAgent(BaseAgent):
    """Agent that calls extract_structured_data to produce typed financial records."""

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
        chunks: list[dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int]:
        """Extract metrics and risk factors from retrieved chunks.

        Returns
        -------
        (metrics, risk_factors, n_llm_calls)
        """
        if not chunks:
            return [], [], 0

        # Build a compact context from the chunks
        context_parts: list[str] = []
        for c in chunks[:3]:  # limit to avoid exceeding context window
            context_parts.append(f"[{c.get('chunk_id', '')}] {str(c.get('text', ''))[:150]}")
        context = "\n---\n".join(context_parts)

        system_prompt = (
            "You are a financial data extraction agent. "
            "Given the document passages below, extract all financial metrics "
            "(revenue, income, margins, growth rates, etc.) and risk factors. "
            "Use the extract_structured_data tool for each item you find. "
            "Call it with schema_name='FinancialMetric' for numeric metrics and "
            "'RiskFactor' for risk factors. Include the chunk_id in each call."
        )
        user_message = f"Extract financial data from these passages:\n\n{context}"

        _response, n_calls, tool_results = self.run_with_tools(system_prompt, user_message)

        metrics: list[dict[str, Any]] = []
        risks: list[dict[str, Any]] = []

        for tr in tool_results:
            if tr.get("tool") != "extract_structured_data":
                continue
            result = tr.get("result")
            if not isinstance(result, dict):
                continue
            schema = str(tr.get("arguments", {}).get("schema_name", ""))
            if schema == "FinancialMetric":
                metrics.append(result)
            elif schema == "RiskFactor":
                risks.append(result)

        # Fallback: try to parse JSON from the last LLM response
        if not metrics and not risks:
            try:
                data = json.loads(_response)
                if isinstance(data, dict):
                    if "metrics" in data:
                        metrics = list(data["metrics"])
                    if "risks" in data or "risk_factors" in data:
                        risks = list(data.get("risks", data.get("risk_factors", [])))
            except (json.JSONDecodeError, TypeError):
                pass

        logger.debug(
            f"ExtractionAgent: {len(metrics)} metrics, {len(risks)} risk factors extracted."
        )
        return metrics, risks, n_calls
