"""Unit tests for report models and formatters."""

import pytest

from financial_research_agent.report import (
    FinancialMetric,
    ResearchClaim,
    ResearchReport,
    RiskFactor,
    format_report,
)


def _make_report(**kwargs: object) -> ResearchReport:
    defaults: dict[str, object] = {
        "query": "Test query",
        "summary": "Test summary",
        "key_metrics": [],
        "risk_factors": [],
        "claims": [],
        "sources": [],
        "validation_passed": True,
        "agent_calls": 5,
        "latency_seconds": 12.3,
    }
    defaults.update(kwargs)
    return ResearchReport.model_validate(defaults)


def test_financial_metric_model() -> None:
    m = FinancialMetric(name="Revenue", value=1200.0, unit="$M", period="FY2024")
    assert m.name == "Revenue"
    assert m.value == 1200.0
    assert m.source_chunk_id == ""


def test_risk_factor_model() -> None:
    r = RiskFactor(
        category="market",
        description="Interest rate risk.",
        severity="high",
        source_chunk_id="chunk_01",
    )
    assert r.category == "market"
    assert r.source_chunk_id == "chunk_01"


def test_research_claim_defaults() -> None:
    c = ResearchClaim(claim="Revenue grew 20% YoY.")
    assert c.validated is False
    assert c.confidence == 0.0
    assert c.evidence == []


def test_research_report_from_pipeline_state() -> None:
    report_dict: dict[object, object] = {
        "summary": "Test summary",
        "claims": [
            {
                "claim": "Revenue increased.",
                "evidence": ["c1"],
                "confidence": 0.8,
                "validated": True,
            }
        ],
        "sources": ["doc_a.txt"],
        "validation_passed": True,
    }
    metrics = [{"name": "Revenue", "value": 1000.0, "unit": "$M", "period": "FY2024"}]
    risks = [{"category": "market", "description": "FX risk", "severity": "medium"}]

    report = ResearchReport.from_pipeline_state(
        query="What changed?",
        report_dict=report_dict,
        extracted_metrics=metrics,
        extracted_risks=risks,
        agent_calls=10,
        latency_seconds=5.5,
    )
    assert report.query == "What changed?"
    assert report.summary == "Test summary"
    assert len(report.claims) == 1
    assert report.claims[0].validated is True
    assert len(report.key_metrics) == 1
    assert len(report.risk_factors) == 1
    assert report.agent_calls == 10
    assert report.latency_seconds == pytest.approx(5.5)


def test_from_pipeline_state_handles_invalid_claim() -> None:
    """Claims with missing required fields should be skipped, not crash."""
    report_dict: dict[object, object] = {
        "summary": "ok",
        "claims": [{"not_a_claim_key": True}],
        "sources": [],
    }
    report = ResearchReport.from_pipeline_state(
        query="q",
        report_dict=report_dict,
        extracted_metrics=[],
        extracted_risks=[],
        agent_calls=0,
        latency_seconds=0.0,
    )
    assert report.claims == []


def test_format_report_contains_query() -> None:
    report = _make_report(query="Revenue growth query")
    text = format_report(report)
    assert "Revenue growth query" in text


def test_format_report_shows_claims() -> None:
    claims = [
        ResearchClaim(
            claim="Revenue grew 20%.",
            evidence=["c1"],
            confidence=0.9,
            validated=True,
        )
    ]
    report = _make_report(claims=claims)
    text = format_report(report)
    assert "Revenue grew 20%." in text


def test_format_report_shows_metrics() -> None:
    metrics = [FinancialMetric(name="Revenue", value=1200.0, unit="$M", period="FY2024")]
    report = _make_report(key_metrics=metrics)
    text = format_report(report)
    assert "Revenue" in text
    assert "1200" in text


def test_format_report_shows_risk_factors() -> None:
    risks = [RiskFactor(category="market", description="FX volatility risk.", severity="high")]
    report = _make_report(risk_factors=risks)
    text = format_report(report)
    assert "FX volatility risk." in text


def test_full_report_roundtrip() -> None:
    """Serialise and deserialise a ResearchReport through JSON."""
    report = _make_report(
        summary="A summary",
        key_metrics=[FinancialMetric(name="EPS", value=2.5, unit="$", period="FY2024")],
    )
    json_str = report.model_dump_json()
    restored = ResearchReport.model_validate_json(json_str)
    assert restored.key_metrics[0].name == "EPS"


def test_format_report_shows_financial_ratios() -> None:
    from financial_research_agent.report import ResearchReport, format_report

    report = ResearchReport(
        query="Analyse company financial health",
        financial_ratios=[
            {
                "ratio_name": "current_ratio",
                "period": "FY2024",
                "value": 1.8,
                "unit": "times",
                "risk_level": "low",
                "explanation": "Healthy short-term liquidity.",
                "status": "calculated",
            }
        ],
    )

    output = format_report(report)

    assert "Financial Ratio Analysis" in output
    assert "current_ratio" in output
    assert "1.80" in output
    assert "FY2024" in output
