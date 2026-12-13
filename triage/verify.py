"""Deterministic checks on the model's findings, against the patient's own words.

A failed check sends the pipeline back to extraction with the problem described.
The checks are keyword based and cover a few emergency topics only.
"""

import re

from triage.schemas import SymptomExtraction

# topic -> (words in the patient's text, words expected somewhere in the findings)
TOPICS = {
    # Expected findings are only terms that the rules rate as Level 2.
    "stroke signs": (
        r"\b(droop|slurr|ladkhada"
        r"|(face|mouth|smile)\b.{0,20}\b(droop|sagg|crooked)"
        r"|(munh|chehra)\b.{0,25}\b(tedha|latak|jhuk)"
        r"|bouche.{0,20}(de travers|tordue)|visage qui tombe)",
        r"stroke|slurred speech|aphasia|hemipar|fac(e|ial).{0,10}droop",
    ),
    "chest": (r"\b(chest|seene|chhati|poitrine)", r"chest|angina"),
    "breathing": (
        r"\b(breath|saans|respirer|essouffl)",
        r"breath|dyspn|respirat|apn|suffocat|chok|airway",
    ),
    "bleeding": (r"\b(bleed|khoon|saigne)", r"bleed|blood|h(a)?emorr"),
    "seizure": (r"\b(seizure|convuls|mirgi)", r"seizure|convuls|epilep|fit"),
    "loss of consciousness": (
        r"\b(unconscious|behosh|inconscient|not waking)",
        r"conscious|unrespons|syncope|faint|collapse",
    ),
    "poisoning": (r"\b(poison|overdose|zeher|zehar)", r"poison|overdose|ingest|toxic"),
    "self-harm": (
        r"\b(suicid|kill myself|end my life|khudkushi|mettre fin)",
        r"suicid|self.harm",
    ),
}


def find_issues(text: str, findings: SymptomExtraction) -> list[str]:
    """Return a description of each problem. An empty list means the checks passed."""
    words = text.lower()
    reported = " ".join(
        findings.active_symptoms
        + findings.negated_symptoms
        + findings.past_symptoms
        + [flag.replace("_", " ") for flag in findings.red_flags]
    ).lower()

    issues = [
        f"the text mentions {topic} but no finding covers it"
        for topic, (in_text, in_findings) in TOPICS.items()
        if re.search(in_text, words) and not re.search(in_findings, reported)
    ]

    active = {s.strip().lower() for s in findings.active_symptoms}
    denied = {s.strip().lower() for s in findings.negated_symptoms}
    if active & denied:
        issues.append("a symptom is listed as both current and denied")
    if findings.red_flags and not active:
        issues.append("a red flag was raised with no current symptom")
    return issues
