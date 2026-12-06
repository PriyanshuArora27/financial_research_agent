
from collections import defaultdict
import math
from typing import Any


ALIASES = {
    "current_assets": ["current assets", "total current assets"],
    "current_liabilities": [
        "current liabilities",
        "total current liabilities",
    ],
    "inventory": ["inventory", "inventories", "stock"],
    "total_debt": ["total debt", "debt", "total borrowings"],
    "total_equity": [
        "total equity",
        "shareholders equity",
        "stockholders equity",
    ],
    "revenue": ["revenue", "total revenue", "sales", "net sales"],
    "net_income": ["net income", "net profit", "profit after tax", "pat"],
    "total_assets": ["total assets"],
}

DEFAULT_THRESHOLDS = {
    "current_ratio": {"high": 1.0, "medium": 1.5},
    "quick_ratio": {"high": 0.8, "medium": 1.0},
    "debt_to_equity": {"high": 2.0, "medium": 1.0},
    "net_profit_margin": {"high": 0.05, "medium": 0.10},
    "return_on_assets": {"high": 0.02, "medium": 0.05},
    "return_on_equity": {"high": 0.05, "medium": 0.10},
}

LOWER_IS_WORSE_RATIOS = {
    "current_ratio",
    "quick_ratio",
    "net_profit_margin",
    "return_on_assets",
    "return_on_equity",
}


def _risk_assessment(
    name: str,
    value: float,
    thresholds: dict[str, dict[str, float]],
) -> tuple[str, str]:
    limits = thresholds.get(name)

    if limits is None:
        return "not_assessed", "No thresholds configured for this ratio."

    high = limits["high"]
    medium = limits["medium"]

    if name in LOWER_IS_WORSE_RATIOS:
        if value < high:
            return "high", "The ratio is below the configured high-risk threshold."
        if value < medium:
            return "medium", "The ratio is below the configured medium-risk threshold."
        return "low", "The ratio meets or exceeds the configured thresholds."

    if value > high:
        return "high", "The ratio exceeds the configured high-risk threshold."
    if value > medium:
        return "medium", "The ratio exceeds the configured medium-risk threshold."

    return "low", "The ratio is within the configured thresholds."


def analyze_financial_ratios(
    metrics: list[dict[str, Any]],
    thresholds: dict[str, dict[str, float]] | None = None,
) -> list[dict[str, Any]]:
    """Calculate financial ratios independently for each reporting period.

    Monetary inputs for a period must use the same currency and scale.
    Missing inputs and zero denominators are reported rather than estimated.
    """

    active_thresholds = (
        thresholds if thresholds is not None else DEFAULT_THRESHOLDS
    )

    validated_thresholds: dict[str, dict[str, float]] = {}

    for name, limits in active_thresholds.items():
        if not isinstance(limits, dict) or set(limits) != {"high", "medium"}:
            raise ValueError(
                f"Thresholds for {name} require high and medium."
            )

        try:
            high = float(limits["high"])
            medium = float(limits["medium"])
        except (TypeError, ValueError):
            raise ValueError(
                f"Thresholds for {name} must be numeric."
            ) from None

        if not math.isfinite(high) or not math.isfinite(medium):
            raise ValueError(
                f"Thresholds for {name} must be finite."
            )

        if name in LOWER_IS_WORSE_RATIOS and high >= medium:
            raise ValueError(
                f"For {name}, high must be lower than medium."
            )

        if name == "debt_to_equity" and high <= medium:
            raise ValueError(
                f"For {name}, high must be higher than medium."
            )

        validated_thresholds[name] = {
            "high": high,
            "medium": medium,
        }

    alias_lookup = {
        alias.lower(): canonical
        for canonical, names in ALIASES.items()
        for alias in names
    }

    periods: dict[str, dict[str, float]] = defaultdict(dict)

    for metric in metrics:
        name = str(metric.get("name", "")).strip().lower()
        canonical = alias_lookup.get(name)

        if canonical is None:
            continue

        try:
            value = float(metric.get("value"))
        except (TypeError, ValueError):
            continue

        if not math.isfinite(value):
            continue

        period = str(metric.get("period") or "unspecified")
        periods[period][canonical] = value

    ratio_definitions = {
        "current_ratio": {
            "numerator": "current_assets",
            "denominator": "current_liabilities",
            "unit": "x",
            "description": "Measures the ability to meet short-term obligations.",
        },
        "quick_ratio": {
            "numerator": None,
            "denominator": "current_liabilities",
            "unit": "x",
            "description": "Measures short-term liquidity excluding inventory.",
        },
        "debt_to_equity": {
            "numerator": "total_debt",
            "denominator": "total_equity",
            "unit": "x",
            "description": "Measures financial leverage relative to equity.",
        },
        "net_profit_margin": {
            "numerator": "net_income",
            "denominator": "revenue",
            "unit": "%",
            "description": "Measures the share of revenue converted into net profit.",
        },
        "return_on_assets": {
            "numerator": "net_income",
            "denominator": "total_assets",
            "unit": "%",
            "description": "Measures profitability relative to total assets.",
        },
        "return_on_equity": {
            "numerator": "net_income",
            "denominator": "total_equity",
            "unit": "%",
            "description": "Measures profitability relative to shareholders' equity.",
        },
        "asset_turnover": {
            "numerator": "revenue",
            "denominator": "total_assets",
            "unit": "x",
            "description": "Measures revenue generated per unit of assets.",
        },
    }

    results: list[dict[str, Any]] = []

    for period, values in periods.items():
        for ratio_name, definition in ratio_definitions.items():

            if ratio_name == "quick_ratio":
                required = [
                    "current_assets",
                    "inventory",
                    "current_liabilities",
                ]

                numerator = (
                    values.get("current_assets", 0)
                    - values.get("inventory", 0)
                )
                denominator = values.get("current_liabilities")

            else:
                numerator_key = definition["numerator"]
                denominator_key = definition["denominator"]

                required = [numerator_key, denominator_key]

                numerator = values.get(numerator_key)
                denominator = values.get(denominator_key)

            missing_inputs = [
                key for key in required if key not in values
            ]

            if missing_inputs:
                results.append({
                    "ratio_name": ratio_name,
                    "period": period,
                    "value": None,
                    "unit": definition["unit"],
                    "status": "insufficient_data",
                    "missing_inputs": missing_inputs,
                    "risk_level": "not_assessed",
                    "risk_explanation": "Insufficient data to assess this ratio.",
                    "description": definition["description"],
                })
                continue

            if denominator == 0:
                results.append({
                    "ratio_name": ratio_name,
                    "period": period,
                    "value": None,
                    "unit": definition["unit"],
                    "status": "undefined",
                    "missing_inputs": [],
                    "risk_level": "not_assessed",
                    "risk_explanation": "The denominator is zero.",
                    "description": definition["description"],
                })
                continue

            if (
                ratio_name in {"debt_to_equity", "return_on_equity"}
                and denominator < 0
            ):
                results.append({
                    "ratio_name": ratio_name,
                    "period": period,
                    "value": None,
                    "unit": definition["unit"],
                    "status": "not_interpretable",
                    "missing_inputs": [],
                    "risk_level": "not_assessed",
                    "risk_explanation": "Negative equity makes this ratio difficult to interpret.",
                    "description": definition["description"],
                })
                continue

            value = numerator / denominator

            if definition["unit"] == "%":
                value *= 100

            risk_level, explanation = _risk_assessment(
                ratio_name,
                value,
                validated_thresholds,
            )

            results.append({
                "ratio_name": ratio_name,
                "period": period,
                "value": value,
                "unit": definition["unit"],
                "status": "calculated",
                "missing_inputs": [],
                "risk_level": risk_level,
                "risk_explanation": explanation,
                "description": definition["description"],
            })

    return results
