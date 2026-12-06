
"""LangGraph StateGraph definition and pipeline runner."""

from __future__ import annotations

import operator
import time
from typing import Annotated, Any, TypedDict, cast

from langgraph.graph import END, StateGraph
from langgraph.typing import StateLike
from loguru import logger

from .agents.base import OllamaGenerationClient
from .agents.calculation import CalculationAgent
from .agents.decomposer import QueryDecomposer
from .agents.extraction import ExtractionAgent
from .agents.retrieval import RetrievalAgent
from .agents.synthesis import SynthesisAgent
from .agents.validation import ValidationAgent
from .config import Settings
from .ingestion.embedder import OllamaEmbeddingClient
from .ingestion.store import ChromaDocumentStore
from .report import ResearchReport
from .tools.calculate import CALCULATE_TOOL_SCHEMA, calculate_metric
from .tools.extract import EXTRACT_TOOL_SCHEMA, extract_structured_data
from .tools.registry import ToolRegistry
from .tools.search import SEARCH_TOOL_SCHEMA, make_search_fn


# ---------------------------------------------------------------------------
# Shared state
# ---------------------------------------------------------------------------


class AgentState(TypedDict):
    """Mutable state shared across all LangGraph nodes."""

    query: str
    subtasks: list[str]
    retrieved_chunks: Annotated[list[dict[str, Any]], operator.add]
    extracted_metrics: Annotated[list[dict[str, Any]], operator.add]
    extracted_risks: Annotated[list[dict[str, Any]], operator.add]
    calculations: Annotated[list[dict[str, Any]], operator.add]
    report: dict[str, Any] | None
    validation_passed: bool
    synthesis_retries: Annotated[int, operator.add]
    agent_calls: Annotated[int, operator.add]


# ---------------------------------------------------------------------------
# Graph builder
# ---------------------------------------------------------------------------


def build_tool_registry(
    store: ChromaDocumentStore,
    embedder: OllamaEmbeddingClient,
    settings: Settings,
) -> ToolRegistry:
    """Create and populate a ToolRegistry from live service clients."""
    registry = ToolRegistry()

    search_fn = make_search_fn(
        store=store,
        embedder=embedder,
        mmr_lambda=settings.retrieval.mmr_lambda,
    )

    registry.register_function(
        name="search_documents",
        description=(
            "Search the financial document corpus for passages relevant to a query. "
            "Returns top-k chunks with document name, page number, and relevance score."
        ),
        parameters=SEARCH_TOOL_SCHEMA,
        func=search_fn,
    )

    registry.register_function(
        name="extract_structured_data",
        description=(
            "Extract a typed financial metric or risk factor from a document passage. "
            "Returns a structured JSON object matching the requested schema."
        ),
        parameters=EXTRACT_TOOL_SCHEMA,
        func=extract_structured_data,
    )

    registry.register_function(
        name="calculate_metric",
        description="Compute a percentage change or ratio between two financial values.",
        parameters=CALCULATE_TOOL_SCHEMA,
        func=calculate_metric,
    )

    return registry


def build_graph(
    gen_client: OllamaGenerationClient,
    store: ChromaDocumentStore,
    embedder: OllamaEmbeddingClient,
    settings: Settings,
) -> Any:
    """Compile and return the LangGraph pipeline."""
    registry = build_tool_registry(store, embedder, settings)
    max_tools = settings.agents.max_tool_calls_per_agent
    ctx = settings.ollama.context_window
    conf_thresh = settings.agents.confidence_threshold

    # ------------------------------------------------------------------
    # Node functions
    # ------------------------------------------------------------------

    def decompose_node(state: AgentState) -> dict[str, Any]:
        agent = QueryDecomposer(
            gen_client=gen_client,
            max_subtasks=settings.agents.max_subtasks,
            context_window=ctx,
        )
        subtasks, n = agent.decompose(state["query"])
        return {"subtasks": subtasks, "agent_calls": n}

    def retrieval_node(state: AgentState) -> dict[str, Any]:
        agent = RetrievalAgent(
            gen_client=gen_client,
            tool_registry=registry,
            max_tool_calls=max_tools,
            context_window=ctx,
        )

        chunks: list[dict[str, Any]] = []
        total_calls = 0

        for subtask in state["subtasks"]:
            result, n = agent.run(subtask)
            chunks.extend(result)
            total_calls += n

        return {"retrieved_chunks": chunks, "agent_calls": total_calls}

    def extraction_node(state: AgentState) -> dict[str, Any]:
        agent = ExtractionAgent(
            gen_client=gen_client,
            tool_registry=registry,
            max_tool_calls=max_tools,
            context_window=ctx,
        )

        metrics, risks, n = agent.run(state["retrieved_chunks"])

        return {
            "extracted_metrics": metrics,
            "extracted_risks": risks,
            "agent_calls": n,
        }

    def calculation_node(state: AgentState) -> dict[str, Any]:
        if not state["extracted_metrics"]:
            logger.debug("CalculationAgent skipped: no extracted metrics.")
            return {"calculations": [], "agent_calls": 0}

        agent = CalculationAgent(
            gen_client=gen_client,
            tool_registry=registry,
            max_tool_calls=max_tools,
            context_window=ctx,
        )

        calcs, n = agent.run(state["extracted_metrics"])

        return {"calculations": calcs, "agent_calls": n}

    def synthesis_node(state: AgentState) -> dict[str, Any]:
        agent = SynthesisAgent(
            gen_client=gen_client,
            confidence_threshold=conf_thresh,
            context_window=ctx,
        )

        report, n = agent.run({k: v for k, v in state.items()})

        return {
            "report": report,
            "agent_calls": n,
            "synthesis_retries": 1,
        }

    def validation_node(state: AgentState) -> dict[str, Any]:
        report = state.get("report") or {}

        agent = ValidationAgent(
            gen_client=gen_client,
            confidence_threshold=conf_thresh,
            context_window=ctx,
        )

        updated_report, passed, n = agent.run(
            report=report,
            retrieved_chunks=state["retrieved_chunks"],
        )

        return {
            "report": updated_report,
            "validation_passed": passed,
            "agent_calls": n,
        }

    # ------------------------------------------------------------------
    # Graph wiring
    # ------------------------------------------------------------------

    graph: Any = StateGraph(cast(type[StateLike], AgentState))

    graph.add_node("decompose", decompose_node)
    graph.add_node("retrieve", retrieval_node)
    graph.add_node("extract", extraction_node)
    graph.add_node("calculate", calculation_node)
    graph.add_node("synthesise", synthesis_node)
    graph.add_node("validate", validation_node)

    graph.set_entry_point("decompose")
    graph.add_edge("decompose", "retrieve")
    graph.add_edge("retrieve", "extract")
    graph.add_edge("extract", "calculate")
    graph.add_edge("calculate", "synthesise")
    graph.add_edge("synthesise", "validate")

    graph.add_conditional_edges(
        "validate",
        lambda state: (
            END
            if state.get("validation_passed", False)
            or state.get("synthesis_retries", 0) >= 2
            else "synthesise"
        ),
    )

    return graph.compile()


# ---------------------------------------------------------------------------
# Pipeline entry point
# ---------------------------------------------------------------------------


def run_pipeline(
    query: str,
    gen_client: OllamaGenerationClient,
    store: ChromaDocumentStore,
    embedder: OllamaEmbeddingClient,
    settings: Settings,
) -> ResearchReport:
    """Execute the full research pipeline and return a ResearchReport."""
    start = time.monotonic()

    compiled = build_graph(
        gen_client=gen_client,
        store=store,
        embedder=embedder,
        settings=settings,
    )

    initial_state: AgentState = {
        "query": query,
        "subtasks": [],
        "retrieved_chunks": [],
        "extracted_metrics": [],
        "extracted_risks": [],
        "calculations": [],
        "report": None,
        "validation_passed": False,
        "synthesis_retries": 0,
        "agent_calls": 0,
    }

    final_state: AgentState = compiled.invoke(initial_state)

    elapsed = time.monotonic() - start

    logger.info(
        f"Pipeline complete: {final_state['agent_calls']} LLM calls, "
        f"{elapsed:.1f}s elapsed."
    )

    report_dict = final_state.get("report") or {}

    calculated_ratios = [
        calculation
        for calculation in final_state.get("calculations", [])
        if calculation.get("calculation_type") == "financial_ratio"
    ]

    return ResearchReport.from_pipeline_state(
        query=query,
        report_dict=report_dict,
        extracted_metrics=final_state.get("extracted_metrics", []),
        extracted_risks=final_state.get("extracted_risks", []),
        agent_calls=final_state.get("agent_calls", 0),
        latency_seconds=elapsed,
        calculated_ratios=calculated_ratios,
    )
