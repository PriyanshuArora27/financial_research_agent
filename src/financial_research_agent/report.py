
"""Pydantic models for the research pipeline output and Rich formatters."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class FinancialMetric(BaseModel):
    """A single extracted financial metric with period and citation."""

    name: str
    value: float
    unit: str = ""
    period: str = ""
    source_chunk_id: str = ""


class RiskFactor(BaseModel):
    """An identified risk factor from the document corpus."""

    category: str = "other"
    description: str
    severity: str = "medium"
    source_chunk_id: str = ""


class ResearchClaim(BaseModel):
    """A claim with source citations and validation status."""

    claim: str
    evidence: list[str] = Field(default_factory=list)
    confidence: float = 0.0
    validated: bool = False


class ResearchReport(BaseModel):
    """Full output of the multi-agent research pipeline."""

    query: str
    summary: str = ""
    key_metrics: list[FinancialMetric] = Field(default_factory=list)
    financial_ratios: list[dict[str, Any]] = Field(default_factory=list)
    risk_factors: list[RiskFactor] = Field(default_factory=list)
    claims: list[ResearchClaim] = Field(default_factory=list)
    sources: list[str] = Field(default_factory=list)
    validation_passed: bool = False
    agent_calls: int = 0
    latency_seconds: float = 0.0

    @classmethod
    def from_pipeline_state(
        cls,
        query: str,
        report_dict: dict[object, object],
        extracted_metrics: list[dict[object, object]],
        extracted_risks: list[dict[object, object]],
        agent_calls: int,
        latency_seconds: float,
        calculated_ratios: list[dict[object, object]] | None = None,
    ) -> "ResearchReport":
        """Build a ResearchReport from raw pipeline state dictionaries."""

        claims_raw = report_dict.get("claims", [])
        claims: list[ResearchClaim] = []

        if isinstance(claims_raw, list):
            for claim in claims_raw:
                if isinstance(claim, dict):
                    try:
                        claims.append(ResearchClaim.model_validate(claim))
                    except Exception:
                        pass

        metrics: list[FinancialMetric] = []
        for metric in extracted_metrics:
            if isinstance(metric, dict):
                try:
                    metrics.append(FinancialMetric.model_validate(metric))
                except Exception:
                    pass

        risks: list[RiskFactor] = []
        for risk in extracted_risks:
            if isinstance(risk, dict):
                try:
                    risks.append(RiskFactor.model_validate(risk))
                except Exception:
                    pass

        ratios: list[dict[str, Any]] = []
        for ratio in calculated_ratios or []:
            if isinstance(ratio, dict):
                ratios.append(dict(ratio))

        sources_raw = report_dict.get("sources", [])
        sources = (
            [str(source) for source in sources_raw]
            if isinstance(sources_raw, list)
            else []
        )

        return cls(
            query=query,
            summary=str(report_dict.get("summary", "")),
            key_metrics=metrics,
            financial_ratios=ratios,
            risk_factors=risks,
            claims=claims,
            sources=sources,
            validation_passed=bool(
                report_dict.get("validation_passed", False)
            ),
            agent_calls=agent_calls,
            latency_seconds=latency_seconds,
        )


# ---------------------------------------------------------------------------
# Rich CLI formatter
# ---------------------------------------------------------------------------


def format_report(report: ResearchReport) -> str:
    """Return a Rich markup string displaying the report."""

    lines: list[str] = [
        "[bold cyan]Research Report[/bold cyan]",
        f"[bold]Query:[/bold] {report.query}",
        "",
        "[bold green]Summary[/bold green]",
        report.summary or "(no summary)",
        "",
    ]

    if report.key_metrics:
        lines.append("[bold yellow]Key Metrics[/bold yellow]")
        for metric in report.key_metrics:
            lines.append(
                f"  • {metric.name}: {metric.value} "
                f"{metric.unit} ({metric.period})"
            )
        lines.append("")

    if report.financial_ratios:
        lines.append("[bold cyan]Financial Ratio Analysis[/bold cyan]")

        for ratio in report.financial_ratios:
            name = ratio.get("ratio_name", "Unknown ratio")
            period = ratio.get("period", "")
            value = ratio.get("value")
            unit = ratio.get("unit", "")
            risk = ratio.get("risk_level", "not_assessed")
            explanation = ratio.get("explanation", "")

            if value is None:
                displayed_value = "Not calculated"
            elif unit == "percent":
                displayed_value = f"{value:.2f}%"
            else:
                displayed_value = f"{value:.2f} {unit}"

            lines.append(
                f"  • {name}: {displayed_value} ({period})"
            )
            lines.append(f"    Risk assessment: {risk}")

            if explanation:
                lines.append(f"    Explanation: {explanation}")

        lines.append("")

    if report.risk_factors:
        lines.append("[bold red]Risk Factors[/bold red]")
        for risk in report.risk_factors:
            lines.append(
                f"  [{risk.severity.upper()}] "
                f"{risk.category}: {risk.description[:100]}"
            )
        lines.append("")

    if report.claims:
        lines.append("[bold]Research Claims[/bold]")
        for claim in report.claims:
            status = "[green]✓[/green]" if claim.validated else "[red]✗[/red]"
            lines.append(
                f"  {status} {claim.claim[:120]} "
                f"(confidence={claim.confidence:.2f})"
            )
        lines.append("")

    if report.sources:
        lines.append("[bold]Sources[/bold]")
        for source in report.sources:
            lines.append(f"  • {source}")
        lines.append("")

    lines.append(
        f"[dim]validation_passed={report.validation_passed}  "
        f"agent_calls={report.agent_calls}  "
        f"latency={report.latency_seconds:.1f}s[/dim]"
    )

    return "\n".join(lines)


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
