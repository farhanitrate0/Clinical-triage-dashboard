"""The verification loop, routing, streaming and simulator, with a fake model."""

import json

import pytest
from fastapi.testclient import TestClient
from langchain_core.runnables import RunnableLambda

from triage import extraction, simulator
from triage.api import app
from triage.pipeline import run_triage
from triage.schemas import SymptomExtraction
from triage.verify import find_issues

client = TestClient(app)


def findings(active=(), negated=(), past=(), red_flags=()):
    return SymptomExtraction(
        active_symptoms=list(active),
        negated_symptoms=list(negated),
        past_symptoms=list(past),
        red_flags=list(red_flags),
    )


def fake_model(monkeypatch, *answers):
    """Return the answers in turn (repeating the last) and record the feedback."""
    calls = []

    def extract(text, issues=None):
        calls.append(list(issues or []))
        return answers[min(len(calls), len(answers)) - 1]

    monkeypatch.setattr(extraction, "extract_symptoms", extract)
    return calls


def test_missed_symptom_is_retried_with_feedback(monkeypatch):
    calls = fake_model(monkeypatch, findings(), findings(active=["chest pain"]))

    result = run_triage("seene mein dard hai")

    assert (result.attempts, result.level, result.disposition) == (2, 2, "emergency")
    assert calls == [[], ["the text mentions chest but no finding covers it"]]
    assert result.unresolved_issues == []


def test_loop_stops_and_withholds_a_low_level(monkeypatch):
    calls = fake_model(monkeypatch, findings(active=["cough"]))

    result = run_triage("cough and chest pain")

    assert len(calls) == 3
    assert result.level is None
    assert result.disposition == "clinician_review"
    assert result.unresolved_issues


def test_unverified_emergency_stays_an_emergency(monkeypatch):
    fake_model(monkeypatch, findings(active=["seizure"]))

    result = run_triage("seizure and chest pain")

    assert (result.level, result.disposition) == (1, "emergency")
    assert result.unresolved_issues


def test_minor_complaint_goes_to_the_standard_queue(monkeypatch):
    fake_model(monkeypatch, findings(active=["cough"]))

    result = run_triage("I have a cough")

    assert (result.attempts, result.level, result.disposition) == (1, 4, "standard")


@pytest.mark.parametrize(
    "text",
    [
        "My speech is slurred.",
        "One side of his mouth is sagging.",
        "Papa ka munh ek taraf latak gaya hai.",
        "Mon père a la bouche de travers.",
    ],
)
def test_missed_stroke_signs_are_caught(text):
    assert find_issues(text, findings()) == [
        "the text mentions stroke signs but no finding covers it"
    ]
    assert (
        find_issues(text, findings(["slurred speech"], red_flags=["stroke_signs"]))
        == []
    )


def test_contradictory_findings_are_flagged():
    case = findings(active=["fever"], negated=["fever"])
    assert find_issues("fever", case) == [
        "a symptom is listed as both current and denied"
    ]


def test_stream_reports_each_step_then_the_result(monkeypatch):
    fake_model(monkeypatch, findings(), findings(active=["chest pain"]))

    response = client.post("/triage-stream", json={"text": "chest pain"})
    events = [json.loads(line) for line in response.text.splitlines()]

    assert [e["step"] for e in events[:-1]] == [
        "extract",
        "verify",
        "extract",
        "verify",
        "assess",
        "emergency",
    ]
    assert events[-1]["result"]["level"] == 2


def test_stream_failure_ends_with_an_error(monkeypatch):
    def fail(text, issues=None):
        raise extraction.ExtractionError("down")

    monkeypatch.setattr(extraction, "extract_symptoms", fail)

    response = client.post("/triage-stream", json={"text": "chest pain"})
    events = [json.loads(line) for line in response.text.splitlines()]

    assert list(events[-1]) == ["error"]


def test_feedback_reaches_the_prompt(monkeypatch):
    prompts = []

    class FakeChat:
        def __init__(self, **kwargs):
            pass

        def with_structured_output(self, schema, method):
            def answer(prompt):
                prompts.append(prompt.to_messages()[0].content)
                return findings()

            return RunnableLambda(answer)

    monkeypatch.setenv("GOOGLE_API_KEY", "not-a-real-key")
    monkeypatch.setattr(extraction, "ChatOpenAI", FakeChat)

    extraction.extract_symptoms("text")
    extraction.extract_symptoms("text", ["a finding is missing"])

    assert "previous answer" not in prompts[0]
    assert "a finding is missing" in prompts[1]


def test_simulator_never_repeats_the_previous_patient():
    assert len({p.id for p in simulator.PATIENTS}) == len(simulator.PATIENTS)
    for _ in range(50):
        assert simulator.random_patient("SIM-001").id != "SIM-001"
