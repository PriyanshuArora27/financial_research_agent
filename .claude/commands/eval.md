Run the evaluation suite and report results against targets.

Execute:
```
uv run python -m financial_research_agent.eval
```

Then read `data/eval/results.json` and summarise each metric against its target:
- Retrieval precision@4 → target > 0.70
- Claim grounding rate  → target > 0.65
- Tool call success rate → target > 0.80
- Avg latency (seconds) → target < 180

Flag any metric that misses its target and suggest which config knobs or code changes are most likely to fix it. If the ChromaDB directory does not exist, tell the user to run `make pipeline` first.
