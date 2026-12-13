"""Two-step LangGraph pipeline: extract findings, then apply the rules."""

from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from triage import extraction, rules
from triage.schemas import SymptomExtraction, TriageDecision, TriageResult


class TriageState(TypedDict, total=False):
    text: str
    findings: SymptomExtraction
    decision: TriageDecision


def _extract(state: TriageState) -> TriageState:
    return {"findings": extraction.extract_symptoms(state["text"])}


def _assess(state: TriageState) -> TriageState:
    return {"decision": rules.assess(state["findings"])}


def _build_graph():
    graph = StateGraph(TriageState)
    graph.add_node("extract", _extract)
    graph.add_node("assess", _assess)
    graph.add_edge(START, "extract")
    graph.add_edge("extract", "assess")
    graph.add_edge("assess", END)
    return graph.compile()


_GRAPH = _build_graph()


def run_triage(text: str) -> TriageResult:
    """Raises `extraction.ExtractionError` if the findings cannot be obtained."""
    state = _GRAPH.invoke({"text": text})
    return TriageResult(
        **state["findings"].model_dump(), **state["decision"].model_dump()
    )
