"""Two-step LangGraph pipeline: extract findings, then apply the rules.

Each step adds to a trace that the dashboard shows. Server logs record counts and
timings only, never patient text.
"""

import logging
import operator
import os
import time
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph

from triage import extraction, rules
from triage.schemas import SymptomExtraction, TriageDecision, TriageResult

logger = logging.getLogger(__name__)


class TriageState(TypedDict, total=False):
    text: str
    findings: SymptomExtraction
    decision: TriageDecision
    trace: Annotated[list[str], operator.add]


def _extract(state: TriageState) -> TriageState:
    model = os.environ.get("GEMINI_MODEL", extraction.DEFAULT_MODEL)
    start = time.perf_counter()
    findings = extraction.extract_symptoms(state["text"])
    summary = (
        f"Extraction: {model} returned {len(findings.active_symptoms)} current, "
        f"{len(findings.negated_symptoms)} denied, "
        f"{len(findings.past_symptoms)} past, "
        f"{len(findings.red_flags)} red flags "
        f"in {time.perf_counter() - start:.2f} s"
    )
    logger.info(summary)
    return {
        "findings": findings,
        "trace": [f"Input: {len(state['text'])} characters", summary],
    }


def _assess(state: TriageState) -> TriageState:
    decision = rules.assess(state["findings"])
    outcome = f"Result: level {decision.level}, {decision.label}"
    logger.info(outcome)
    return {"decision": decision, "trace": [*decision.trace, outcome]}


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
    decision = state["decision"].model_dump() | {"trace": state["trace"]}
    return TriageResult(**state["findings"].model_dump(), **decision)
