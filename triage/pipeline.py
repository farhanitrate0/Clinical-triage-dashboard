"""LangGraph state machine for one triage.

    extract -> verify -> assess -> emergency | standard | review
       ^          |
       +- retry --+   (the problems found are sent back to the model)

Each step adds to a trace that the dashboard shows. Server logs record counts and
timings only, never patient text.
"""

import logging
import operator
import os
import time
from collections.abc import Iterator
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph

from triage import extraction, rules, verify
from triage.schemas import SymptomExtraction, TriageDecision, TriageResult

logger = logging.getLogger(__name__)

MAX_RETRIES = 2


class TriageState(TypedDict, total=False):
    text: str
    findings: SymptomExtraction
    issues: list[str]
    attempts: int
    decision: TriageDecision
    disposition: str
    trace: Annotated[list[str], operator.add]


def _extract(state: TriageState) -> TriageState:
    attempt = state.get("attempts", 0) + 1
    model = os.environ.get("GEMINI_MODEL", extraction.DEFAULT_MODEL)
    start = time.perf_counter()
    findings = extraction.extract_symptoms(state["text"], state.get("issues", []))
    summary = (
        f"Extraction attempt {attempt}: {model} returned "
        f"{len(findings.active_symptoms)} current, "
        f"{len(findings.negated_symptoms)} denied, "
        f"{len(findings.past_symptoms)} past, "
        f"{len(findings.red_flags)} red flags "
        f"in {time.perf_counter() - start:.2f} s"
    )
    logger.info(summary)
    received = [f"Input: {len(state['text'])} characters"] if attempt == 1 else []
    return {"findings": findings, "attempts": attempt, "trace": [*received, summary]}


def _verify(state: TriageState) -> TriageState:
    issues = verify.find_issues(state["text"], state["findings"])
    summary = f"Verification: {'; '.join(issues) if issues else 'passed'}"
    logger.info(summary)
    return {"issues": issues, "trace": [summary]}


def _after_verify(state: TriageState) -> str:
    retry = state["issues"] and state["attempts"] <= MAX_RETRIES
    return "extract" if retry else "assess"


def _assess(state: TriageState) -> TriageState:
    decision = rules.assess(state["findings"])
    trace = list(decision.trace)
    # Unverified findings must not produce a reassuring level.
    if state["issues"] and decision.level not in (1, 2):
        trace.append("Findings still unverified: level withheld")
        decision = TriageDecision(
            level=None,
            label=rules.LABELS[None],
            rationale="The findings do not match the text. A clinician should assess.",
        )
    outcome = f"Result: level {decision.level}, {decision.label}"
    logger.info(outcome)
    return {"decision": decision, "trace": [*trace, outcome]}


def _route(state: TriageState) -> str:
    level = state["decision"].level
    if level is None:
        return "review"
    return "emergency" if level <= 2 else "standard"


def _disposition(name: str, description: str):
    def node(state: TriageState) -> TriageState:
        return {"disposition": name, "trace": [f"Routed to: {description}"]}

    return node


def _build_graph():
    graph = StateGraph(TriageState)
    graph.add_node("extract", _extract)
    graph.add_node("verify", _verify)
    graph.add_node("assess", _assess)
    graph.add_node("emergency", _disposition("emergency", "emergency care"))
    graph.add_node("standard", _disposition("standard", "standard queue"))
    graph.add_node("review", _disposition("clinician_review", "clinician review"))

    graph.add_edge(START, "extract")
    graph.add_edge("extract", "verify")
    graph.add_conditional_edges("verify", _after_verify, ["extract", "assess"])
    graph.add_conditional_edges("assess", _route, ["emergency", "standard", "review"])
    for name in ("emergency", "standard", "review"):
        graph.add_edge(name, END)
    return graph.compile()


_GRAPH = _build_graph()


def stream_triage(text: str) -> Iterator[dict]:
    """Yield one event per finished step, then `{"result": TriageResult}`.

    Raises `extraction.ExtractionError` if the findings cannot be obtained.
    """
    state: TriageState = {}
    for mode, chunk in _GRAPH.stream({"text": text}, stream_mode=["updates", "values"]):
        if mode == "values":
            state = chunk
            continue
        for step, update in chunk.items():
            yield {
                "step": step,
                "log": update.get("trace", []),
                "issues": update.get("issues", []),
            }

    decision = state["decision"].model_dump() | {"trace": state["trace"]}
    yield {
        "result": TriageResult(
            **state["findings"].model_dump(),
            **decision,
            disposition=state["disposition"],
            attempts=state["attempts"],
            unresolved_issues=state["issues"],
        )
    }


def run_triage(text: str) -> TriageResult:
    *_, last = stream_triage(text)
    return last["result"]
