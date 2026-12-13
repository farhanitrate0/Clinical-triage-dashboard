import pytest

from triage.rules import assess
from triage.schemas import SymptomExtraction


def findings(active=(), negated=(), past=(), red_flags=()):
    return SymptomExtraction(
        active_symptoms=list(active),
        negated_symptoms=list(negated),
        past_symptoms=list(past),
        red_flags=list(red_flags),
    )


@pytest.mark.parametrize(
    ("symptom", "level"),
    [
        ("seizure", 1),
        ("unresponsive", 1),
        ("crushing chest pain", 2),
        ("dyspnea", 2),
        ("diaphoresis", 2),
        ("left arm numbness", 2),
        ("facial drooping", 2),
        ("slurred speech", 2),
        ("medication overdose", 2),
        ("heavy bleeding", 2),
        ("suicidal ideation", 2),
        ("fever", 3),
        ("coughing blood", 3),
        ("something the rules do not know", 3),
        ("cough", 4),
        ("Mild rash", 4),
    ],
)
def test_level_from_symptom(symptom, level):
    assert assess(findings(active=[symptom])).level == level


@pytest.mark.parametrize(
    ("flag", "level"),
    [
        ("unresponsive_or_not_breathing", 1),
        ("anaphylaxis", 1),
        ("stroke_signs", 2),
        ("poisoning_or_overdose", 2),
    ],
)
def test_level_from_red_flag(flag, level):
    assert assess(findings(red_flags=[flag])).level == level


def test_trace_records_each_check_in_order():
    result = assess(findings(active=["chest pain"]))
    assert result.trace == [
        "Level 1 check: no red flag or keyword match",
        "Level 2 check: matched symptom (chest pain)",
    ]


def test_most_urgent_finding_wins():
    result = assess(findings(active=["cough", "chest pain", "seizure"]))
    assert result.level == 1


def test_minor_complaint_does_not_lower_another_symptom():
    assert assess(findings(active=["cough", "fever"])).level == 3


@pytest.mark.parametrize(
    "case",
    [
        findings(),
        findings(negated=["chest pain"]),
        findings(past=["seizure"]),
    ],
)
def test_no_current_symptoms_gets_no_level(case):
    assert assess(case).level is None
