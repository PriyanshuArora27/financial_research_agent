"""Unit tests for tool implementations."""

import pytest

from financial_research_agent.tools.calculate import calculate_metric
from financial_research_agent.tools.extract import extract_structured_data
from financial_research_agent.tools.registry import ToolRegistry

# ---------------------------------------------------------------------------
# calculate_metric
# ---------------------------------------------------------------------------


def test_calculate_metric_increase() -> None:
    result = calculate_metric(
        metric_name="Revenue",
        current_value=1200.0,
        prior_value=1000.0,
        period_current="FY2024",
        period_prior="FY2023",
    )
    assert result["pct_change"] == pytest.approx(20.0)
    assert result["direction"] == "increase"
    assert result["ratio"] == pytest.approx(1.2)


def test_calculate_metric_decrease() -> None:
    result = calculate_metric(
        metric_name="Net Income",
        current_value=80.0,
        prior_value=100.0,
        period_current="FY2024",
        period_prior="FY2023",
    )
    assert result["pct_change"] == pytest.approx(-20.0)
    assert result["direction"] == "decrease"


def test_calculate_metric_zero_prior() -> None:
    result = calculate_metric(
        metric_name="NewMetric",
        current_value=500.0,
        prior_value=0.0,
        period_current="FY2024",
        period_prior="FY2023",
    )
    assert result["pct_change"] is None
    assert result["ratio"] is None
    assert result["direction"] == "flat"


def test_calculate_metric_flat() -> None:
    result = calculate_metric(
        metric_name="Headcount",
        current_value=1000.0,
        prior_value=1000.0,
        period_current="FY2024",
        period_prior="FY2023",
    )
    assert result["pct_change"] == pytest.approx(0.0)
    assert result["direction"] == "flat"


def test_calculate_metric_returns_required_keys() -> None:
    result = calculate_metric(
        metric_name="EPS",
        current_value=2.5,
        prior_value=2.0,
        period_current="Q4 2024",
        period_prior="Q4 2023",
    )
    for key in ("metric_name", "current_value", "prior_value", "pct_change", "direction"):
        assert key in result


# ---------------------------------------------------------------------------
# extract_structured_data
# ---------------------------------------------------------------------------


def test_extract_financial_metric_schema() -> None:
    result = extract_structured_data(
        passage="Revenue was $1.2B in FY2024.",
        schema_name="FinancialMetric",
        chunk_id="chunk_001",
    )
    assert result["source_chunk_id"] == "chunk_001"
    assert "name" in result
    assert "value" in result


def test_extract_risk_factor_schema() -> None:
    result = extract_structured_data(
        passage="Market volatility poses a high risk to our portfolio.",
        schema_name="RiskFactor",
        chunk_id="chunk_002",
    )
    assert result["source_chunk_id"] == "chunk_002"
    assert "category" in result
    assert "description" in result
    assert "severity" in result


def test_extract_key_finding_schema() -> None:
    result = extract_structured_data(
        passage="Operating margin improved significantly.",
        schema_name="KeyFinding",
        chunk_id="chunk_003",
    )
    assert result["source_chunk_id"] == "chunk_003"
    assert "finding" in result


def test_extract_unknown_schema_raises() -> None:
    with pytest.raises(ValueError, match="Unknown schema"):
        extract_structured_data(
            passage="Some passage.",
            schema_name="InvalidSchema",
        )


# ---------------------------------------------------------------------------
# ToolRegistry
# ---------------------------------------------------------------------------


def test_registry_dispatch() -> None:
    registry = ToolRegistry()
    registry.register_function(
        name="add",
        description="Add two numbers.",
        parameters={},
        func=lambda a, b: a + b,
    )
    assert registry.dispatch("add", {"a": 3, "b": 4}) == 7


def test_registry_unknown_tool_raises() -> None:
    registry = ToolRegistry()
    with pytest.raises(ValueError, match="Unknown tool"):
        registry.dispatch("nonexistent", {})


def test_registry_has_tool() -> None:
    registry = ToolRegistry()
    registry.register_function("noop", "", {}, lambda: None)
    assert registry.has_tool("noop")
    assert not registry.has_tool("missing")


def test_registry_get_schemas() -> None:
    registry = ToolRegistry()
    registry.register_function(
        name="my_tool",
        description="A test tool.",
        parameters={"type": "object", "properties": {}},
        func=lambda: None,
    )
    schemas = registry.get_schemas()
    assert len(schemas) == 1
    assert schemas[0]["name"] == "my_tool"
    assert schemas[0]["description"] == "A test tool."
