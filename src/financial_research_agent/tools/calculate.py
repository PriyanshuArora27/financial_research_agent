"""calculate_metric tool implementation."""

from __future__ import annotations

from typing import Any

CALCULATE_TOOL_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "metric_name": {"type": "string", "description": "Name of the financial metric."},
        "current_value": {"type": "number", "description": "Current period value."},
        "prior_value": {"type": "number", "description": "Prior period value."},
        "period_current": {"type": "string", "description": "Label for the current period."},
        "period_prior": {"type": "string", "description": "Label for the prior period."},
    },
    "required": [
        "metric_name",
        "current_value",
        "prior_value",
        "period_current",
        "period_prior",
    ],
}


def calculate_metric(
    metric_name: str,
    current_value: float,
    prior_value: float,
    period_current: str,
    period_prior: str,
) -> dict[str, Any]:
    """Compute percentage change and ratio between two financial values."""
    if prior_value == 0.0:
        pct_change: float | None = None
        ratio: float | None = None
        direction = "flat"
    else:
        pct_change = (current_value - prior_value) / abs(prior_value) * 100.0
        ratio = current_value / prior_value
        if pct_change > 0:
            direction = "increase"
        elif pct_change < 0:
            direction = "decrease"
        else:
            direction = "flat"

    return {
        "metric_name": metric_name,
        "current_value": current_value,
        "prior_value": prior_value,
        "period_current": period_current,
        "period_prior": period_prior,
        "pct_change": round(pct_change, 2) if pct_change is not None else None,
        "ratio": round(ratio, 4) if ratio is not None else None,
        "direction": direction,
    }
