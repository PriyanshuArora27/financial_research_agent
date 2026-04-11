"""SynthesisAgent — consolidates all pipeline outputs into a ResearchReport."""

from __future__ import annotations

import json
from typing import Any

from loguru import logger

from .base import BaseAgent, OllamaGenerationClient


class SynthesisAgent(BaseAgent):
    """Agent that produces a structured ResearchReport from accumulated state."""

    def __init__(
        self,
        gen_client: OllamaGenerationClient,
        confidence_threshold: float = 0.6,
        context_window: int = 2048,
    ) -> None:
        super().__init__(gen_client=gen_client, context_window=context_window)
        self.confidence_threshold = confidence_threshold

    def run(self, state: dict[str, Any]) -> tuple[dict[str, Any], int]:
        """Return (report_dict, n_llm_calls) synthesised from pipeline state."""
        query = str(state.get("query", ""))
        chunks = list(state.get("retrieved_chunks", []))
        metrics = list(state.get("extracted_metrics", []))
        risks = list(state.get("extracted_risks", []))
        calcs = list(state.get("calculations", []))

        # Build compact context for the LLM
        chunks_text = "\n".join(
            f"[{c.get('chunk_id', '')}] {str(c.get('text', ''))[:120]}" for c in chunks[:4]
        )
        metrics_text = json.dumps(metrics[:3], indent=None)
        risks_text = json.dumps(risks[:2], indent=None)
        calcs_text = json.dumps(calcs[:2], indent=None)

        system_prompt = (
            "You are a financial research synthesis agent. "
            "Given the retrieved passages, extracted metrics, risk factors, and calculations, "
            "produce a structured JSON research report. "
            "Respond ONLY with valid JSON matching this schema:\n"
            "{\n"
            '  "summary": "<2-3 sentence overview>",\n'
            '  "claims": [\n'
            '    {"claim": "<statement>", "evidence": ["<chunk_id>", ...], '
            '"confidence": 0.0-1.0}\n'
            "  ],\n"
            '  "sources": ["<doc_name>", ...]\n'
            "}"
        )

        user_message = (
            f"Research query: {query}\n\n"
            f"Retrieved passages:\n{chunks_text}\n\n"
            f"Extracted metrics:\n{metrics_text}\n\n"
            f"Risk factors:\n{risks_text}\n\n"
            f"Calculations:\n{calcs_text}\n\n"
            "Produce the research report JSON."
        )

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ]
        raw = self.gen_client.generate_json(messages, self.context_window)
        n_calls = 1

        report: dict[str, Any] = {}
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                report = parsed
        except json.JSONDecodeError:
            logger.warning(f"SynthesisAgent JSON parse failed: {raw[:100]}")
            report = {
                "summary": raw[:500],
                "claims": [],
                "sources": [],
            }

        # Filter claims below confidence threshold
        raw_claims: list[dict[str, Any]] = list(report.get("claims", []))
        filtered_claims = [
            c
            for c in raw_claims
            if isinstance(c, dict) and float(c.get("confidence", 0.0)) >= self.confidence_threshold
        ]
        report["claims"] = filtered_claims

        # Attach validated=False as placeholder for ValidationAgent
        for claim in report["claims"]:
            claim.setdefault("validated", False)

        # Attach source names from retrieved chunks
        all_sources: set[str] = set()
        for c in chunks:
            src = c.get("source")
            if isinstance(src, str) and src:
                all_sources.add(src)
        if not report.get("sources"):
            report["sources"] = sorted(all_sources)

        logger.debug(
            f"SynthesisAgent: {len(report.get('claims', []))} claims, "
            f"{len(report.get('sources', []))} sources."
        )
        return report, n_calls
