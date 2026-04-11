"""Pydantic models for the research pipeline output and Rich formatters."""

from __future__ import annotations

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

    category: str = "other"  # market | operational | regulatory | other
    description: str
    severity: str = "medium"  # high | medium | low
    source_chunk_id: str = ""


class ResearchClaim(BaseModel):
    """A single claim with source citations and validation status."""

    claim: str
    evidence: list[str] = Field(default_factory=list)  # chunk IDs
    confidence: float = 0.0
    validated: bool = False


class ResearchReport(BaseModel):
    """Full output of the multi-agent research pipeline."""

    query: str
    summary: str = ""
    key_metrics: list[FinancialMetric] = Field(default_factory=list)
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
    ) -> "ResearchReport":
        """Build a ResearchReport from raw pipeline state dictionaries."""
        claims_raw = report_dict.get("claims", [])
        claims: list[ResearchClaim] = []
        if isinstance(claims_raw, list):
            for c in claims_raw:
                if isinstance(c, dict):
                    try:
                        claims.append(ResearchClaim.model_validate(c))
                    except Exception:
                        pass

        metrics: list[FinancialMetric] = []
        for m in extracted_metrics:
            if isinstance(m, dict):
                try:
                    metrics.append(FinancialMetric.model_validate(m))
                except Exception:
                    pass

        risks: list[RiskFactor] = []
        for r in extracted_risks:
            if isinstance(r, dict):
                try:
                    risks.append(RiskFactor.model_validate(r))
                except Exception:
                    pass

        sources_raw = report_dict.get("sources", [])
        sources: list[str] = [str(s) for s in sources_raw] if isinstance(sources_raw, list) else []

        return cls(
            query=query,
            summary=str(report_dict.get("summary", "")),
            key_metrics=metrics,
            risk_factors=risks,
            claims=claims,
            sources=sources,
            validation_passed=bool(report_dict.get("validation_passed", False)),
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
        for m in report.key_metrics:
            lines.append(f"  • {m.name}: {m.value} {m.unit} ({m.period})")
        lines.append("")

    if report.risk_factors:
        lines.append("[bold red]Risk Factors[/bold red]")
        for r in report.risk_factors:
            lines.append(f"  [{r.severity.upper()}] {r.category}: {r.description[:100]}")
        lines.append("")

    if report.claims:
        lines.append("[bold]Research Claims[/bold]")
        for c in report.claims:
            status = "[green]✓[/green]" if c.validated else "[red]✗[/red]"
            lines.append(f"  {status} {c.claim[:120]} (confidence={c.confidence:.2f})")
        lines.append("")

    if report.sources:
        lines.append("[bold]Sources[/bold]")
        for s in report.sources:
            lines.append(f"  • {s}")
        lines.append("")

    lines.append(
        f"[dim]validation_passed={report.validation_passed}  "
        f"agent_calls={report.agent_calls}  "
        f"latency={report.latency_seconds:.1f}s[/dim]"
    )
    return "\n".join(lines)
