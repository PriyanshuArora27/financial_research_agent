Run a financial research query through the full multi-agent pipeline.

Ask the user: "What would you like to research?" if no query is provided as an argument.

Then execute:
```
uv run python -m financial_research_agent.cli
```

The CLI will prompt for a query interactively. Alternatively, if the user passed a query as the argument to this command, pass it via stdin or describe how to pipe it.

After the run completes, summarise:
- The research summary produced
- Number of claims and their confidence scores
- Sources cited
- Any validation failures

If ChromaDB is empty or missing, tell the user to run `/pipeline` first.
