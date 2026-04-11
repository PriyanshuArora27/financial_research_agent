"""Generate synthetic annual report text files for offline testing."""

from __future__ import annotations

import random
import textwrap
from pathlib import Path

from loguru import logger

# ---------------------------------------------------------------------------
# Synthetic data templates
# ---------------------------------------------------------------------------

_COMPANIES = [
    {
        "name": "AcmeTech Corp",
        "ticker": "ACMT",
        "industry": "enterprise software",
        "products": "cloud ERP and analytics platforms",
    },
    {
        "name": "BlueRiver Financial",
        "ticker": "BLFN",
        "industry": "financial services",
        "products": "retail banking and wealth management",
    },
    {
        "name": "ClearPath Energy",
        "ticker": "CPEN",
        "industry": "renewable energy",
        "products": "solar and wind power generation",
    },
]

_RISK_TEMPLATES = [
    (
        "market",
        "high",
        "Significant exposure to interest rate fluctuations may adversely affect net interest "
        "margins and the fair value of our fixed-income investment portfolio.",
    ),
    (
        "operational",
        "medium",
        "Our reliance on third-party cloud infrastructure providers introduces concentration "
        "risk; any service disruption could impair our ability to deliver products.",
    ),
    (
        "regulatory",
        "high",
        "Evolving data privacy regulations, including GDPR and emerging state-level frameworks, "
        "require continuous compliance investment and may limit certain data-monetisation activities.",
    ),
    (
        "market",
        "medium",
        "Intensifying competition from well-capitalised peers and new entrants could erode "
        "market share and compress operating margins over the medium term.",
    ),
    (
        "operational",
        "low",
        "Foreign exchange rate volatility, particularly in the euro and British pound, "
        "introduces translational risk to reported revenues and earnings.",
    ),
]


def _generate_company_report(
    company: dict[str, str],
    year: int,
    rng: random.Random,
) -> str:
    """Return a synthetic annual report text for one company and year."""
    name = company["name"]
    industry = company["industry"]
    products = company["products"]

    # Financials
    revenue = rng.uniform(800, 3000)
    revenue_prior = revenue * rng.uniform(0.80, 0.95)
    net_income = revenue * rng.uniform(0.08, 0.20)
    net_income_prior = revenue_prior * rng.uniform(0.07, 0.19)
    gross_margin = rng.uniform(52, 78)
    op_margin = rng.uniform(12, 28)
    eps = net_income / rng.uniform(100, 500)
    cash = revenue * rng.uniform(0.15, 0.40)
    debt = revenue * rng.uniform(0.10, 0.50)

    rev_growth = (revenue - revenue_prior) / revenue_prior * 100
    ni_growth = (net_income - net_income_prior) / net_income_prior * 100

    prior_year = year - 1

    risks = rng.sample(_RISK_TEMPLATES, k=3)

    report = textwrap.dedent(f"""\
        {name.upper()} ANNUAL REPORT {year}
        ================================================

        BUSINESS OVERVIEW

        {name} ({company["ticker"]}) is a leading provider of {products} in the {industry}
        sector. Founded in {rng.randint(1985, 2005)}, the company serves over
        {rng.randint(500, 10000):,} enterprise customers across {rng.randint(20, 80)} countries.
        Our mission is to deliver innovative, high-quality solutions that enable our clients
        to achieve superior business outcomes.

        MANAGEMENT DISCUSSION AND ANALYSIS

        Revenue for fiscal year {year} was ${revenue:.1f} million, compared to
        ${revenue_prior:.1f} million in {prior_year}, representing a
        {rev_growth:.1f}% year-over-year {"increase" if rev_growth >= 0 else "decrease"}.
        Growth was driven by strong adoption of our {products} and continued expansion
        into international markets.

        Net income for {year} was ${net_income:.1f} million, versus
        ${net_income_prior:.1f} million in {prior_year}
        ({ni_growth:+.1f}% year-over-year).
        Gross margin improved to {gross_margin:.1f}% from
        {gross_margin - rng.uniform(0.5, 3.0):.1f}% in the prior year, reflecting
        operating leverage and disciplined cost management.
        Operating margin was {op_margin:.1f}%.

        Earnings per diluted share were ${eps:.2f} for the year ended December 31, {year}.
        Cash and cash equivalents stood at ${cash:.1f} million as of year-end,
        with total debt of ${debt:.1f} million, yielding a net cash position of
        ${cash - debt:.1f} million.

        FINANCIAL HIGHLIGHTS

        Total revenue:          ${revenue:.1f}M  ({year}) vs ${revenue_prior:.1f}M ({prior_year})
        Revenue growth:         {rev_growth:+.1f}%
        Net income:             ${net_income:.1f}M  ({year}) vs ${net_income_prior:.1f}M ({
        prior_year
    })
        Net income growth:      {ni_growth:+.1f}%
        Gross margin:           {gross_margin:.1f}%
        Operating margin:       {op_margin:.1f}%
        Diluted EPS:            ${eps:.2f}
        Cash & equivalents:     ${cash:.1f}M
        Total debt:             ${debt:.1f}M

        RISK FACTORS

        The following risk factors could materially affect our business, financial condition,
        and results of operations. This is not an exhaustive list.

        {
        "".join(
            f'''
        {i + 1}. {r[0].capitalize()} Risk ({r[1].upper()} severity)
           {r[2]}
        '''
            for i, r in enumerate(risks)
        )
    }

        FORWARD-LOOKING STATEMENTS

        This annual report contains forward-looking statements within the meaning of applicable
        securities laws. These statements reflect current expectations and assumptions and are
        subject to risks and uncertainties that could cause actual results to differ materially.
        {name} undertakes no obligation to update these statements except as required by law.

        SIGNATURES

        Prepared by the Finance Department of {name}.
        Fiscal Year Ended December 31, {year}.
    """)
    return report


def generate_corpus(
    output_dir: Path,
    seed: int = 42,
) -> list[Path]:
    """Generate synthetic annual report text files and return the list of created paths."""
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    created: list[Path] = []

    current_year = 2024
    for company in _COMPANIES:
        for year in (current_year - 1, current_year):
            filename = f"{company['ticker'].lower()}_annual_report_{year}.txt"
            path = output_dir / filename
            content = _generate_company_report(company, year, rng)
            path.write_text(content, encoding="utf-8")
            created.append(path)
            logger.info(f"Generated {path}")

    return created


def main() -> None:
    """Entry point for ``make generate``."""
    from ..config import get_settings

    settings = get_settings()
    corpus_dir = Path(settings.data.corpus_dir)
    paths = generate_corpus(corpus_dir)
    print(f"Generated {len(paths)} synthetic annual report files in {corpus_dir}/")


if __name__ == "__main__":
    main()
