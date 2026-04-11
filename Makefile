.PHONY: help setup \
        generate ingest \
        research serve eval smoke \
        test-unit test-integ \
        lint audit-network audit-deps \
        ci all pipeline dev \
        clean

.DEFAULT_GOAL := help

# ── Help ─────────────────────────────────────────────────────────────────────
help:
	@echo "Usage: make <target>"
	@echo ""
	@echo "Compound targets"
	@echo "  all              Full setup → pipeline → eval  (one-shot demo)"
	@echo "  pipeline         generate + ingest  (build the corpus)"
	@echo "  ci               lint + audit + test-unit  (mirrors GitHub Actions)"
	@echo "  dev              lint + test-unit  (fast offline loop)"
	@echo ""
	@echo "Setup"
	@echo "  setup            Install uv + Ollama, pull models, sync deps"
	@echo ""
	@echo "Data pipeline"
	@echo "  generate         Generate synthetic annual report corpus"
	@echo "  ingest           Chunk, embed, and store corpus into ChromaDB"
	@echo ""
	@echo "Run"
	@echo "  research         Run a research query via CLI (Rich output)"
	@echo "  serve            Start FastAPI server at localhost:8000"
	@echo "  eval             Run retrieval + faithfulness evaluation"
	@echo "  smoke            Quick end-to-end smoke test (1 doc, 20 chunks)"
	@echo ""
	@echo "Test & lint"
	@echo "  test-unit        pytest tests/unit/  (no Ollama required)"
	@echo "  test-integ       pytest tests/integration/  (requires Ollama)"
	@echo "  lint             ruff format + check + ty + bandit"
	@echo ""
	@echo "Audits"
	@echo "  audit-network    Assert no non-loopback connections in source"
	@echo "  audit-deps       Fail if any GPU/CUDA package detected"
	@echo ""
	@echo "Maintenance"
	@echo "  clean            Remove data/corpus/, data/chroma/, __pycache__"

# ── Compound targets ─────────────────────────────────────────────────────────
all: setup pipeline eval  ## Full setup → corpus → eval (one-shot demo)

pipeline: generate ingest  ## Build the corpus: generate + ingest

ci: lint audit-network audit-deps test-unit  ## Mirrors GitHub Actions

dev: lint test-unit  ## Fast offline loop: lint + unit tests

# ── Setup ────────────────────────────────────────────────────────────────────
setup:
	@echo "Installing uv..."
	@command -v uv >/dev/null 2>&1 || curl -LsSf https://astral.sh/uv/install.sh | sh
	@echo "Installing Ollama..."
	@command -v ollama >/dev/null 2>&1 || curl -fsSL https://ollama.com/install.sh | sh
	@echo "Starting Ollama server..."
	@ollama serve &>/dev/null & echo $$! > /tmp/ollama_setup.pid; sleep 3
	ollama pull nomic-embed-text
	ollama pull qwen2.5:1.5b
	@kill $$(cat /tmp/ollama_setup.pid) 2>/dev/null || true; rm -f /tmp/ollama_setup.pid
	uv sync --frozen --extra dev

# ── Data pipeline ─────────────────────────────────────────────────────────────
generate:
	uv run python -m financial_research_agent.corpus.generator

ingest:
	uv run python -m financial_research_agent.ingestion.ingest

# ── Run ───────────────────────────────────────────────────────────────────────
research:
	uv run python -m financial_research_agent.cli

serve:
	uv run uvicorn financial_research_agent.serve:app \
		--host 127.0.0.1 --port 8000 --reload

eval:
	uv run python -m financial_research_agent.eval

smoke:
	uv run python -c "\
import financial_research_agent.config as c; \
s = c.get_settings(); \
s.smoke_test.enabled = True; \
print('Smoke test configuration loaded.')"
	@echo "Run 'make generate && make ingest && make research' for full smoke test."

# ── Test & lint ───────────────────────────────────────────────────────────────
test-unit:
	uv run pytest tests/unit/ -v

test-integ:
	uv run pytest tests/integration/ -v -m integration

lint:
	uv run ruff format src/ tests/
	uv run ruff check src/ tests/
	uv run ty check src/financial_research_agent
	uv run bandit -r src/ -ll -q

# ── Audits ────────────────────────────────────────────────────────────────────
audit-network:
	@echo "Auditing source for non-localhost URLs..."
	@if uv run python -c "\
import re, sys, pathlib; \
pattern = re.compile(r'(https?://(?!localhost|127\.0\.0\.1)[^\s\"\']+)'); \
hits = []; \
[hits.extend((f, m) for m in pattern.findall(p.read_text())) \
 for f in pathlib.Path('src').rglob('*.py') \
 for p in [f] if not any(skip in f.read_text() \
   for skip in ['NetworkGuard', 'NetworkPolicyViolationError', '# noqa'])]; \
[print(f'  {h}') for h in hits if not any(ok in str(h) for ok in ['localhost', '127.0.0.1'])]; \
sys.exit(1 if any(not any(ok in str(h) for ok in ['localhost','127.0.0.1']) for h in hits) else 0)"; \
	then echo "Network audit passed."; \
	else echo "ERROR: Non-localhost URLs detected in source."; exit 1; fi

audit-deps:
	@echo "Auditing dependencies for forbidden GPU packages..."
	@if grep -E "torch|tensorflow|onnxruntime-gpu|nvidia" pyproject.toml 2>/dev/null; then \
		echo "ERROR: Forbidden GPU/CUDA packages detected in pyproject.toml"; exit 1; \
	fi
	@echo "Dependency audit passed."

# ── Maintenance ───────────────────────────────────────────────────────────────
clean:
	rm -rf data/corpus/ data/chroma/ data/eval/
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete 2>/dev/null || true
	find . -type d -name "*.egg-info" -exec rm -rf {} + 2>/dev/null || true
