# CLAUDE.md

## Project Overview

`financial_research_agent` is a fully offline multi-agent deep research pipeline for financial documents (SEC filings, earnings transcripts, annual reports). It extends `secure_doc_chat_example` from single-turn RAG into a LangGraph-orchestrated pipeline that decomposes queries, routes to specialised agents, and produces structured JSON research reports with per-claim citations.

All LLM inference and embedding runs via Ollama on localhost. No data leaves the machine after `make setup`.

---

## Common Commands

```bash
make setup          # pull Ollama models + uv sync --frozen (internet, one-time)
make generate       # generate synthetic annual report corpus
make ingest         # chunk + embed + store into ChromaDB
make research       # run single research query via CLI (Rich output)
make serve          # start FastAPI server at localhost:8000
make eval           # retrieval precision + validation faithfulness eval
make smoke          # 1-doc, 20-chunk end-to-end smoke test
make test-unit      # pytest tests/unit/ (no Ollama required)
make test-integ     # pytest tests/integration/ (requires Ollama running)
make lint           # ruff format + ruff check + ty check + bandit
make audit-network  # assert no non-loopback connections
make audit-deps     # fail if any GPU/CUDA package detected
make clean          # remove data/corpus/, data/chroma/, __pycache__
```

**Daily dev loop (no internet):** `make lint && make test-unit`

---

## Architecture

### Pipeline Flow

```
User query → QueryDecomposer → LangGraph StateGraph
  → RetrievalAgent (search_documents tool)
  → ExtractionAgent (extract_structured_data tool)
  → CalculationAgent (calculate_metric tool)
  → SynthesisAgent
  → ValidationAgent
  → ResearchReport (JSON) + Rich CLI display
```

### Key Design Decisions

- **LangGraph for state only.** `StateGraph` manages node transitions and shared `AgentState`. LangGraph does NOT make LLM calls — every LLM call is a direct Ollama HTTP request with an explicit JSON payload.
- **Tool dispatch is hand-rolled.** `ToolRegistry` maps tool names to plain Python functions. The LLM receives a JSON schema, returns a structured tool call, the dispatcher executes it, and the result comes back as the next user turn. No LangChain tool abstractions.
- **Sequential execution.** No parallel branches — 2-CPU Codespaces constraint. LangGraph edges are linear except for the `validate → synthesise` retry loop.
- **2048 token hard cap per agent call.** Multi-hop research decomposes into focused subtasks rather than one large prompt. Chunks are dropped (lowest MMR rank first) when the budget is exceeded.

---

## Hard Invariants — Never Violate These

1. **Localhost only.** All Ollama and ChromaDB calls must target `localhost` / `127.0.0.1`. `NetworkGuard.validate_url()` raises `NetworkPolicyViolationError` at construction if any non-localhost URL is supplied. Never add a URL that bypasses this check.

2. **No GPU packages.** `torch`, `tensorflow`, `onnxruntime-gpu`, `nvidia-*` are banned. `make audit-deps` enforces this in CI. Do not add these to `pyproject.toml` even as optional deps.

3. **No LangChain, LlamaIndex, or Haystack.** LangGraph is the only graph/orchestration framework permitted. All LLM calls go directly to the Ollama HTTP API.

4. **Frozen installs.** Always `uv sync --frozen`. Never `uv add` without also committing the updated `uv.lock`.

5. **ChromaDB with `embedding_function=None`.** Prevents ChromaDB from pulling `onnxruntime` with CUDA libraries. Do not pass an embedding function to `ChromaDocumentStore`.

6. **FastAPI binds to `127.0.0.1` only.** The `serving.host` config must never be set to `0.0.0.0` or a public IP.

---

## Module Map

```
src/financial_research_agent/
├── config.py              # Pydantic Settings from config/settings.yaml
├── network_guard.py       # NetworkGuard + NetworkPolicyViolationError
├── graph.py               # LangGraph StateGraph + AgentState TypedDict
├── report.py              # ResearchReport Pydantic model + formatters
├── serve.py               # FastAPI: POST /research, GET /health, GET /docs_indexed
├── corpus/
│   └── generator.py       # synthetic annual report generator (make generate)
├── ingestion/
│   ├── loaders.py         # PDF loader (pdfplumber)
│   ├── splitter.py        # RecursiveCharacterTextSplitter
│   ├── embedder.py        # OllamaEmbeddingClient
│   └── store.py           # ChromaDocumentStore
├── tools/
│   ├── registry.py        # ToolRegistry + dispatcher
│   ├── search.py          # search_documents
│   ├── extract.py         # extract_structured_data
│   └── calculate.py       # calculate_metric
└── agents/
    ├── base.py            # BaseAgent: Ollama call + tool dispatch loop
    ├── decomposer.py      # QueryDecomposer → list[str] subtasks
    ├── retrieval.py       # RetrievalAgent
    ├── extraction.py      # ExtractionAgent
    ├── calculation.py     # CalculationAgent
    ├── synthesis.py       # SynthesisAgent
    └── validation.py      # ValidationAgent
```

---

## Key Pydantic Schemas

| Model | Where used |
|---|---|
| `FinancialMetric` | ExtractionAgent output, ResearchReport.key_metrics |
| `RiskFactor` | ExtractionAgent output, ResearchReport.risk_factors |
| `ResearchClaim` | SynthesisAgent output, validated by ValidationAgent |
| `ResearchReport` | Final pipeline output, FastAPI response |
| `AgentState` | LangGraph shared state TypedDict (not Pydantic) |

`source_chunk_id` on every leaf model is mandatory — it's the citation anchor for the ValidationAgent pass.

---

## Models & Resource Budget

| Model | Purpose | RAM (active) |
|---|---|---|
| `nomic-embed-text` | Embedding | ~300 MB |
| `qwen2.5:1.5b` | All agent LLM calls | ~1.1 GB |
| ChromaDB (local) | Vector store | negligible |

`qwen2.5:1.5b` has a 32k context window and supports constrained JSON decoding. It is unreliable at complex schemas — always retry up to `max_tool_calls_per_agent` and fall back to plain-text extraction on repeated JSON parse failures. It also prepends prose before JSON; `_parse_tool_call` handles this by scanning for the first valid `{"tool": ..., "arguments": ...}` object anywhere in the response.

---

## Engineering Conventions

- **Package manager:** `uv` with committed `uv.lock`
- **Layout:** `src/` layout
- **Config:** Single `config/settings.yaml`, validated by Pydantic Settings. No hardcoded values in source.
- **Typing:** Fully typed Python. Checked with `ty` (Astral). Every function must have type annotations.
- **Linting:** `ruff format`, `ruff check`, `ty check`, `bandit` — all must pass before committing.
- **Testing:** Unit tests in `tests/unit/` mock Ollama with `pytest`. Integration tests in `tests/integration/` require live Ollama. Never skip unit tests.
- **Logging:** `loguru` throughout. No `print()` in library code.
- **CLI output:** `rich` for all terminal display in `make research`.

---

## Config Reference (`config/settings.yaml`)

```yaml
ollama:
  base_url: "http://localhost:11434"
  embed_model: "nomic-embed-text"
  gen_model: "qwen2.5:1.5b"
  context_window: 2048          # hard cap per agent call
  temperature: 0.1
  timeout_seconds: 300          # per-request HTTP timeout; CPU inference can be slow

retrieval:
  top_k: 4
  mmr_lambda: 0.5
  chunk_size: 400
  chunk_overlap: 60

agents:
  max_tool_calls_per_agent: 1   # 1 tool dispatch + skip final call = 2 LLM calls max per agent
  max_subtasks: 2               # 2 subtasks × 2 calls = 4 retrieval calls total
  confidence_threshold: 0.6

serving:
  host: "127.0.0.1"
  port: 8000

smoke_test:
  enabled: false                # set true on Codespaces for fast iteration
  max_docs: 1
  max_chunks: 20
```

**Latency-critical settings:** `max_tool_calls_per_agent`, `max_subtasks`, and `num_predict` (hardcoded to 150 in `OllamaGenerationClient`) are the primary levers. The `calculation_node` skips entirely when `extracted_metrics` is empty.

---

## Evaluation Targets (2-CPU Codespaces, `qwen2.5:1.5b`)

| Metric | Target |
|---|---|
| Retrieval precision@4 | > 0.70 |
| Claim grounding rate | > 0.65 |
| Tool call success rate | > 0.80 |
| End-to-end latency | < 180 seconds |

Run `make eval` to produce `data/eval/results.json`.

---

## CI

GitHub Actions runs `make ci` (`lint + audit-network + audit-deps + test-unit`) on every push to `main`. Integration tests are not run in CI (require Ollama).
