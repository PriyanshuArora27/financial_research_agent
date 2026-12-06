"""Tests for deterministic financial ratio analysis."""

import pytest

from financial_research_agent.tools.financial_ratios import (
    analyze_financial_ratios,
)


@pytest.fixture
def financial_metrics():
    return [
        {"name": "Current Assets", "value": 200, "period": "FY2025"},
        {"name": "Current Liabilities", "value": 100, "period": "FY2025"},
        {"name": "Inventory", "value": 40, "period": "FY2025"},
        {"name": "Total Debt", "value": 150, "period": "FY2025"},
        {"name": "Shareholders Equity", "value": 100, "period": "FY2025"},
        {"name": "Net Income", "value": 20, "period": "FY2025"},
        {"name": "Revenue", "value": 200, "period": "FY2025"},
        {"name": "Total Assets", "value": 400, "period": "FY2025"},
    ]


def test_calculates_current_ratio(financial_metrics):
    results = analyze_financial_ratios(financial_metrics)
    current = next(r for r in results if r["ratio_name"] == "current_ratio")

    assert current["value"] == 2.0
    assert current["status"] == "calculated"
    assert current["risk_level"] == "low"


def test_calculates_quick_ratio(financial_metrics):
    results = analyze_financial_ratios(financial_metrics)
    quick = next(r for r in results if r["ratio_name"] == "quick_ratio")

    assert quick["value"] == 1.6


def test_calculates_debt_to_equity(financial_metrics):
    results = analyze_financial_ratios(financial_metrics)
    debt = next(r for r in results if r["ratio_name"] == "debt_to_equity")

    assert debt["value"] == 1.5
    assert debt["risk_level"] == "medium"


def test_calculates_profitability_ratios(financial_metrics):
    results = analyze_financial_ratios(financial_metrics)
    by_name = {r["ratio_name"]: r for r in results}

    assert by_name["net_profit_margin"]["value"] == 10.0
    assert by_name["return_on_assets"]["value"] == 5.0
    assert by_name["return_on_equity"]["value"] == 20.0


def test_calculates_asset_turnover(financial_metrics):
    results = analyze_financial_ratios(financial_metrics)
    turnover = next(r for r in results if r["ratio_name"] == "asset_turnover")

    assert turnover["value"] == 0.5
    assert turnover["risk_level"] == "not_assessed"


def test_missing_inputs_are_not_estimated():
    results = analyze_financial_ratios([
        {"name": "Revenue", "value": 100, "period": "FY2025"}
    ])

    current = next(r for r in results if r["ratio_name"] == "current_ratio")
    assert current["status"] == "insufficient_data"
    assert "current_assets" in current["missing_inputs"]


def test_zero_denominator_is_undefined():
    results = analyze_financial_ratios([
        {"name": "Current Assets", "value": 100, "period": "FY2025"},
        {"name": "Current Liabilities", "value": 0, "period": "FY2025"},
    ])

    current = next(r for r in results if r["ratio_name"] == "current_ratio")
    assert current["status"] == "undefined"
    assert current["value"] is None


def test_negative_equity_is_not_interpreted():
    results = analyze_financial_ratios([
        {"name": "Total Debt", "value": 100, "period": "FY2025"},
        {"name": "Shareholders Equity", "value": -50, "period": "FY2025"},
        {"name": "Net Income", "value": 10, "period": "FY2025"},
    ])

    by_name = {r["ratio_name"]: r for r in results}
    assert by_name["debt_to_equity"]["status"] == "not_interpretable"
    assert by_name["return_on_equity"]["status"] == "not_interpretable"


def test_custom_thresholds():
    results = analyze_financial_ratios(
        [
            {"name": "Current Assets", "value": 120, "period": "FY2025"},
            {"name": "Current Liabilities", "value": 100, "period": "FY2025"},
        ],
        thresholds={
            "current_ratio": {"high": 1.3, "medium": 1.5}
        },
    )

    current = next(r for r in results if r["ratio_name"] == "current_ratio")
    assert current["risk_level"] == "high"


def test_invalid_custom_thresholds_raise():
    with pytest.raises(ValueError, match="require high and medium"):
        analyze_financial_ratios(
            [],
            thresholds={"current_ratio": {"high": 1.0}},
        )


def test_periods_are_calculated_separately():
    results = analyze_financial_ratios([
        {"name": "Current Assets", "value": 200, "period": "FY2024"},
        {"name": "Current Liabilities", "value": 100, "period": "FY2024"},
        {"name": "Current Assets", "value": 300, "period": "FY2025"},
        {"name": "Current Liabilities", "value": 100, "period": "FY2025"},
    ])

    current_ratios = {
        r["period"]: r["value"]
        for r in results
        if r["ratio_name"] == "current_ratio"
    }

    assert current_ratios == {"FY2024": 2.0, "FY2025": 3.0}


def test_non_finite_metric_values_are_ignored():
    results = analyze_financial_ratios([
        {"name": "Current Assets", "value": float("nan"), "period": "FY2025"},
        {"name": "Current Liabilities", "value": 100, "period": "FY2025"},
    ])

    current = next(
        r for r in results if r["ratio_name"] == "current_ratio"
    )

    assert current["status"] == "insufficient_data"
    assert "current_assets" in current["missing_inputs"]


def test_quick_ratio_requires_inventory():
    results = analyze_financial_ratios([
        {"name": "Current Assets", "value": 200, "period": "FY2025"},
        {"name": "Current Liabilities", "value": 100, "period": "FY2025"},
    ])

    quick = next(
        r for r in results if r["ratio_name"] == "quick_ratio"
    )

    assert quick["status"] == "insufficient_data"
    assert "inventory" in quick["missing_inputs"]


def test_invalid_lower_is_worse_threshold_order_raises():
    with pytest.raises(ValueError):
        analyze_financial_ratios(
            [],
            thresholds={
                "current_ratio": {
                    "high": 2.0,
                    "medium": 1.0,
                }
            },
        )


def test_invalid_debt_to_equity_threshold_order_raises():
    with pytest.raises(ValueError):
        analyze_financial_ratios(
            [],
            thresholds={
                "debt_to_equity": {
                    "high": 1.0,
                    "medium": 2.0,
                }
            },
        )
