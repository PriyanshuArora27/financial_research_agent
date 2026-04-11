"""extract_structured_data tool implementation."""

from __future__ import annotations

from typing import Any

EXTRACT_TOOL_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "passage": {
            "type": "string",
            "description": "Document passage to extract information from.",
        },
        "schema_name": {
            "type": "string",
            "enum": ["FinancialMetric", "RiskFactor", "KeyFinding"],
            "description": "Target schema for the extracted data.",
        },
        "chunk_id": {
            "type": "string",
            "description": "Source chunk identifier for citation.",
        },
    },
    "required": ["passage", "schema_name"],
}

_DEFAULTS: dict[str, dict[str, Any]] = {
    "FinancialMetric": {
        "name": "unknown",
        "value": 0.0,
        "unit": "",
        "period": "",
        "source_chunk_id": "",
    },
    "RiskFactor": {
        "category": "other",
        "description": "",
        "severity": "medium",
        "source_chunk_id": "",
    },
    "KeyFinding": {
        "finding": "",
        "source_chunk_id": "",
    },
}


def extract_structured_data(
    passage: str,
    schema_name: str,
    chunk_id: str = "",
) -> dict[str, Any]:
    """Return a structured data dict extracted from a passage.

    This function is a lightweight fallback.  The LLM-driven extraction
    happens in ExtractionAgent; this is only invoked directly by the tool
    dispatcher when the LLM requests it.
    """
    if schema_name not in _DEFAULTS:
        raise ValueError(f"Unknown schema: {schema_name!r}. Valid options: {list(_DEFAULTS)}")
    result = dict(_DEFAULTS[schema_name])
    result["source_chunk_id"] = chunk_id

    if schema_name == "RiskFactor":
        result["description"] = passage[:300]
    elif schema_name == "KeyFinding":
        result["finding"] = passage[:300]

    return result
