"""Data models shared by the extractor, the rules and the API."""

from typing import Literal

from pydantic import BaseModel, Field

RedFlag = Literal[
    "unresponsive_or_not_breathing",
    "active_seizure",
    "anaphylaxis",
    "stroke_signs",
    "severe_bleeding",
    "poisoning_or_overdose",
    "self_harm_risk",
]


class SymptomExtraction(BaseModel):
    """Structured output requested from the language model."""

    active_symptoms: list[str] = Field(
        description="Symptoms the patient has right now, as English medical terms."
    )
    negated_symptoms: list[str] = Field(
        description="Symptoms the patient explicitly denies, in English."
    )
    past_symptoms: list[str] = Field(
        description="Symptoms that have resolved or are no longer active, in English."
    )
    red_flags: list[RedFlag] = Field(
        description="Emergencies present right now. Empty if none apply."
    )


class TriageDecision(BaseModel):
    """Outcome of the rules. `level` is None when there is nothing to triage."""

    level: Literal[1, 2, 3, 4] | None
    label: str
    rationale: str
    trace: list[str] = Field(default_factory=list)


class TriageRequest(BaseModel):
    text: str = Field(min_length=1, max_length=2000)


class TriageResult(SymptomExtraction, TriageDecision):
    """API response: the decision plus the findings it was based on."""

    disposition: Literal["emergency", "standard", "clinician_review"]
    attempts: int
    unresolved_issues: list[str]
