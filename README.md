# financial_research_agent

A fully offline multi-agent deep research pipeline for financial documents. Decomposes natural-language queries, retrieves relevant passages via MMR-ranked vector search, extracts structured metrics and risk factors, and produces JSON research reports with per-claim citations.

All LLM inference and embedding runs via **Ollama on localhost**. No data leaves the machine after initial setup.

---

## Quick start

```bash
make setup      # install uv + Ollama, pull models, sync deps  (internet, one-time)
make generate   # generate synthetic annual report corpus
make ingest     # chunk, embed, and store corpus into ChromaDB
make research   # run an interactive research query (Rich CLI output)
```

## All make targets

| Target | Description |
|---|---|
| `make all` | Full setup → pipeline → eval (one-shot demo) |
| `make pipeline` | `generate` + `ingest` |
| `make ci` | `lint` + `audit-network` + `audit-deps` + `test-unit` (mirrors GitHub Actions) |
| `make dev` | `lint` + `test-unit` (fast offline loop) |
| `make setup` | Install uv + Ollama, pull models, sync deps |
| `make generate` | Generate synthetic annual report corpus |
| `make ingest` | Chunk, embed, and store corpus into ChromaDB |
| `make research` | Run a research query via CLI |
| `make serve` | Start FastAPI server at `localhost:8000` |
| `make eval` | Run retrieval + faithfulness evaluation |
| `make smoke` | Quick end-to-end smoke test (1 doc, 20 chunks) |
| `make test-unit` | pytest `tests/unit/` — no Ollama required |
| `make test-integ` | pytest `tests/integration/` — requires Ollama running |
| `make lint` | ruff format + check + ty + bandit |
| `make audit-network` | Assert no non-loopback connections in source |
| `make audit-deps` | Fail if any GPU/CUDA package detected |
| `make clean` | Remove `data/corpus/`, `data/chroma/`, `data/eval/`, `__pycache__` |

---

## Architecture

```
User query → QueryDecomposer → LangGraph StateGraph
  → RetrievalAgent    (search_documents tool)
  → ExtractionAgent   (extract_structured_data tool)
  → CalculationAgent  (calculate_metric tool)
  → SynthesisAgent
  → ValidationAgent
  → ResearchReport (JSON) + Rich CLI display
```

**Key design decisions:**
- LangGraph manages state and node transitions only — every LLM call is a direct `httpx.post` to the Ollama `/api/chat` endpoint.
- Tool dispatch is hand-rolled via `ToolRegistry`. The LLM receives a JSON schema, responds with `{"tool": "<name>", "arguments": {...}}`, and the dispatcher executes the matching Python function.
- Sequential pipeline (no parallel branches) to stay within the 2-CPU Codespaces budget.
- `validate → synthesise` retry loop capped at 1 retry to prevent infinite loops on a small model.

---

## Models

| Model | Purpose | RAM |
|---|---|---|
| `nomic-embed-text` | Chunk and query embeddings | ~300 MB |
| `qwen2.5:1.5b` | All agent LLM calls | ~1.1 GB |

---

## Evaluation targets (2-CPU Codespaces)

| Metric | Target |
|---|---|
| Retrieval precision@4 | > 0.70 |
| Claim grounding rate | > 0.65 |
| Tool call success rate | > 0.80 |
| End-to-end latency | < 180 s |

Run `make eval` to produce `data/eval/results.json`.

---

## REST API

```bash
make serve
# POST http://localhost:8000/research  {"query": "What was revenue growth?"}
# GET  http://localhost:8000/health
# GET  http://localhost:8000/docs_indexed
```

---

## Hard invariants

- **Localhost only** — `NetworkGuard` blocks any non-`localhost`/`127.0.0.1` URL at construction time.
- **No GPU packages** — `torch`, `tensorflow`, `onnxruntime-gpu`, `nvidia-*` are banned; `make audit-deps` enforces this in CI.
- **No LangChain/LlamaIndex/Haystack** — LangGraph is the only orchestration framework.
- **Frozen installs** — always `uv sync --frozen`; never `uv add` without committing the updated `uv.lock`.
