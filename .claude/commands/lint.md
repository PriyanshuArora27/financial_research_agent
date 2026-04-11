Run the full offline quality gate and report any failures.

Execute in order:
```
uv run ruff format src/ tests/
uv run ruff check src/ tests/
uv run ty check src/financial_research_agent
uv run bandit -r src/ -ll -q
uv run pytest tests/unit/ -v
```

For each step, report whether it passed or failed. On failure, show the relevant error output and suggest a fix. All five steps must pass before any commit.
