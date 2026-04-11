"""ValidationAgent — verifies each claim is grounded in retrieved source text."""

from __future__ import annotations

import json
from typing import Any

from loguru import logger

from .base import BaseAgent, OllamaGenerationClient


class ValidationAgent(BaseAgent):
    """Re-reads source chunks and marks each claim as validated or not."""

    def __init__(
        self,
        gen_client: OllamaGenerationClient,
        confidence_threshold: float = 0.6,
        context_window: int = 2048,
    ) -> None:
        super().__init__(gen_client=gen_client, context_window=context_window)
        self.confidence_threshold = confidence_threshold

    def run(
        self,
        report: dict[str, Any],
        retrieved_chunks: list[dict[str, Any]],
    ) -> tuple[dict[str, Any], bool, int]:
        """Validate claims in the report against source chunks.

        Returns
        -------
        (updated_report, validation_passed, n_llm_calls)
        """
        claims: list[dict[str, Any]] = list(report.get("claims", []))
        if not claims:
            logger.debug("ValidationAgent: no claims to validate.")
            updated = dict(report)
            updated["validation_passed"] = True
            return updated, True, 0

        # Build chunk lookup
        chunk_map: dict[str, str] = {}
        for c in retrieved_chunks:
            cid = str(c.get("chunk_id", ""))
            text = str(c.get("text", ""))
            if cid:
                chunk_map[cid] = text

        system_prompt = (
            "You are a financial research validation agent. "
            "For each claim, check whether it is supported by the provided source passages. "
            "Respond ONLY with a JSON array where each element has:\n"
            '{"claim_index": <int>, "validated": true/false, "confidence": 0.0-1.0, '
            '"reasoning": "<brief>"}'
        )

        claims_text = json.dumps(
            [
                {"index": i, "claim": c.get("claim", ""), "evidence": c.get("evidence", [])}
                for i, c in enumerate(claims)
            ],
            indent=2,
        )

        # Gather relevant source text
        all_evidence_ids: set[str] = set()
        for c in claims:
            all_evidence_ids.update(c.get("evidence", []))

        sources_text = "\n---\n".join(
            f"[{cid}]: {chunk_map.get(cid, '(chunk not found)')[:300]}"
            for cid in list(all_evidence_ids)[:8]
        )

        user_message = (
            f"Claims to validate:\n{claims_text}\n\n"
            f"Source passages:\n{sources_text}\n\n"
            "Return the validation JSON array."
        )

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ]
        raw = self.gen_client.generate_json(messages, self.context_window)
        n_calls = 1

        validation_results: list[dict[str, Any]] = []
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, list):
                validation_results = parsed
        except json.JSONDecodeError:
            logger.warning(f"ValidationAgent JSON parse failed: {raw[:100]}")

        # Apply validation results to claims
        updated_claims = [dict(c) for c in claims]
        for vr in validation_results:
            if not isinstance(vr, dict):
                continue
            idx = vr.get("claim_index")
            if isinstance(idx, int) and 0 <= idx < len(updated_claims):
                updated_claims[idx]["validated"] = bool(vr.get("validated", False))
                updated_claims[idx]["confidence"] = float(vr.get("confidence", 0.0))

        validated_count = sum(1 for c in updated_claims if c.get("validated", False))
        total = len(updated_claims)
        grounding_rate = validated_count / total if total > 0 else 1.0
        validation_passed = grounding_rate >= self.confidence_threshold

        updated_report = dict(report)
        updated_report["claims"] = updated_claims
        updated_report["validation_passed"] = validation_passed

        logger.debug(
            f"ValidationAgent: {validated_count}/{total} claims validated "
            f"(grounding_rate={grounding_rate:.2f}, passed={validation_passed})."
        )
        return updated_report, validation_passed, n_calls
