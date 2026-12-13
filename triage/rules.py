"""Deterministic CTAS rules.

The language model only reports findings; the level is decided here. These rules
are illustrative and have not been validated by clinicians.

Each emergency can be caught two ways: by a red flag from the model, or by a
keyword match on the extracted symptoms, so one miss does not hide it.
"""

import re

from triage.schemas import SymptomExtraction, TriageDecision

LABELS = {
    1: "Resuscitation",
    2: "Emergent",
    3: "Urgent",
    4: "Less urgent",
    None: "Not assessed",
}

LEVEL_1_FLAGS = {"unresponsive_or_not_breathing", "active_seizure", "anaphylaxis"}
LEVEL_2_FLAGS = {
    "stroke_signs",
    "severe_bleeding",
    "poisoning_or_overdose",
    "self_harm_risk",
}

LEVEL_1_PATTERNS = [
    r"unconscious",
    r"unresponsive",
    r"not breathing",
    r"cardiac arrest",
    r"seizure",
    r"convulsion",
    r"anaphyla",
]

LEVEL_2_PATTERNS = [
    # Cardiac and respiratory
    r"chest (pain|pressure|tightness)",
    r"angina",
    r"shortness of breath",
    r"breathlessness",
    r"(difficulty|trouble) breathing",
    r"dyspn",
    r"diaphoresis",
    r"sweating",
    # Stroke
    r"fac(e|ial).{0,10}droop",
    r"slurred speech",
    r"aphasia",
    r"hemipar",
    r"one.sided (weakness|numbness)",
    r"(arm|leg) (weakness|numbness)",
    r"numb.{0,10}(arm|leg)",
    # Bleeding, poisoning, self-harm, collapse
    r"h(a)?emorrhag",
    r"(severe|heavy|uncontrolled) bleeding",
    r"overdose",
    r"poison",
    r"suicid",
    r"self.harm",
    r"throat swelling",
    r"syncope",
    r"loss of consciousness",
    r"faint",
    # Severity
    r"abdominal pain",
    r"severe",
    r"crushing",
]

# Exact matches only, so that e.g. "coughing blood" is not treated as a cough.
MINOR_COMPLAINTS = {
    "cough",
    "sore throat",
    "runny nose",
    "rhinorrhea",
    "nasal congestion",
    "sneezing",
    "rash",
    "itching",
    "pruritus",
}


def _first_match(symptoms: list[str], patterns: list[str]) -> str | None:
    for symptom in symptoms:
        if any(re.search(rf"\b{pattern}", symptom) for pattern in patterns):
            return symptom
    return None


def _decision(level: int | None, rationale: str, trace: list[str]) -> TriageDecision:
    return TriageDecision(
        level=level, label=LABELS[level], rationale=rationale, trace=trace
    )


def assess(findings: SymptomExtraction) -> TriageDecision:
    """Return the most urgent level that any finding supports.

    The decision carries a trace of every check made, in order.
    """
    active = [s.strip().lower() for s in findings.active_symptoms if s.strip()]
    flags = set(findings.red_flags)
    trace: list[str] = []

    for level, level_flags, patterns in (
        (1, LEVEL_1_FLAGS, LEVEL_1_PATTERNS),
        (2, LEVEL_2_FLAGS, LEVEL_2_PATTERNS),
    ):
        matched_flags = sorted(flags & level_flags)
        if matched_flags:
            names = ", ".join(flag.replace("_", " ") for flag in matched_flags)
            trace.append(f"Level {level} check: matched red flag ({names})")
            return _decision(level, f"Red flag: {names}.", trace)
        matched_symptom = _first_match(active, patterns)
        if matched_symptom:
            trace.append(f"Level {level} check: matched symptom ({matched_symptom})")
            return _decision(level, f"Matched symptom: {matched_symptom}.", trace)
        trace.append(f"Level {level} check: no red flag or keyword match")

    if not active:
        trace.append("No current symptoms: no level assigned")
        return _decision(
            None,
            "No current symptoms were identified. A clinician should assess.",
            trace,
        )

    if all(symptom.removeprefix("mild ") in MINOR_COMPLAINTS for symptom in active):
        trace.append("Level 4 check: every current symptom is a minor complaint")
        return _decision(4, "Only minor complaints were identified.", trace)

    trace.append("Default: a current symptom is not on the minor list, so Level 3")
    return _decision(3, "Symptoms present that need prompt clinical review.", trace)
